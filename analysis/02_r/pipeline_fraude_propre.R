# =====================================================================
# Healthcare Provider Fraud Detection : pipeline R 
# Cible : PotentialFraud (1 = fraudeur) 
# grain : 1 ligne = 1 prestataire
# Étapes : audit -> split -> EDA -> corrélation/VIF -> GLM -> CV -> LASSO/EN
#          -> seuil (coûts + capacité) -> évaluation unique sur le test
# =====================================================================

library(tidyverse)
library(caret)
library(pROC)
library(PRROC)
library(glmnet)
library(corrplot)
library(car)
library(patchwork)

set.seed(2026)

# ---------------------------------------------------------------------
# 1. Contrôles de base : audit des données, grain, doublons, déséquilibre
# ---------------------------------------------------------------------
dim(df)   # 5410 prestataires, 11 colonnes
str(df)

df$PotentialFraud <- ifelse(df$PotentialFraud == "Yes", 1, 0)
df$PotentialFraud <- factor(df$PotentialFraud, levels = c(0, 1))

# contrôle de la cible 
table(df$PotentialFraud)              # 4904 non-fraudeurs, 506 fraudeurs
prop.table(table(df$PotentialFraud))  # 90,65 % et 9,35 %

# Déséquilibre des classes : fraude = classe minoritaire (506 / 5410 = 9,35 %).
# L'accuracy est trompeuse : prédire "non fraude" partout donnerait déjà ~90 %.
# Repère de référence pour la PR-AUC : prévalence = 0,0935 

# Doublons : fan-out évité en SQL (agrégation avant jointure)
nrow(df)                  # 5410
n_distinct(df$Provider)   # 5410 : 1 ligne par prestataire
anyDuplicated(df)         # 0

# Valeurs impossibles et règles de logique
summary(df)
sum(df[, 3:11] < 0)                                         # 0 : aucun montant ou compte négatif
sum(df$max_reimbursed_out < df$avg_reimbursed_out)          # 0 : max >= moyenne
sum(df$max_reimbursed_inp < df$avg_reimbursed_inp)          # 0
sum(df$total_claims != df$nb_hospit + df$nb_outpatient)     # 0 : total = hospit + ambulatoire
sum(df$nb_hospit == 0 & df$avg_reimbursed_inp != 0)         # 0 : cohérent avec le COALESCE SQL


# ---------------------------------------------------------------------
# 2. Train / Test stratifié (le test n'est plus touché avant la fin)
# ---------------------------------------------------------------------
set.seed(2026)
train_index <- createDataPartition(df$PotentialFraud, p = 0.80, list = FALSE)

train_df <- df[train_index, ]
test_df  <- df[-train_index, ]

nrow(train_df)   # 4329
nrow(test_df)    # 1081
prop.table(table(train_df$PotentialFraud))   # 9,35 % de fraudeurs
prop.table(table(test_df$PotentialFraud))    # 9,34 % : stratification respectée

colSums(is.na(train_df))   # 0 NA


# ---------------------------------------------------------------------
# 3. Distributions : skewness, queues lourdes, transformation log1p
# ---------------------------------------------------------------------
summary(train_df)

# Prestataire au montant moyen ambulatoire extrême (95 580 €)
i <- which.max(train_df$avg_reimbursed_out)
train_df[i, ]    # PRV51119 (fraudeur)

# Prestataire au maximum ambulatoire extrême
i <- which.max(train_df$max_reimbursed_out)
train_df[i, ]    # PRV55172 (fraudeur)

# Variables numériques (défini ici : utilisé par skewness, histogrammes, Spearman)
vars <- train_df %>% select(-Provider, -PotentialFraud)

# Skewness (moment d'ordre 3 standardisé) : brut contre log1p
# 0 = symétrique ; > 0 = queue à droite ; repère empirique : > 1 = forte asymétrie
skew <- function(x) mean((x - mean(x))^3) / mean((x - mean(x))^2)^(3/2)

data.frame(
  variable = names(vars),
  brut     = sapply(vars, skew),
  log1p    = sapply(vars, function(x) skew(log1p(x)))
) %>% mutate(across(where(is.numeric), ~ round(.x, 2)))

# QQ-plot d'une variable, brut puis log1p (une variable pour illustrer)
par(mfrow = c(1, 2))
qqnorm(train_df$total_claims, main = "total_claims : brut");         qqline(train_df$total_claims)
qqnorm(log1p(train_df$total_claims), main = "total_claims : log1p"); qqline(log1p(train_df$total_claims))
par(mfrow = c(1, 1))

# Shapiro-Wilk : H0 = gaussienne. Limite R : n entre 3 et 5000 (ici 4329, ok).
shapiro.test(train_df$total_claims)

# Visuels : histogrammes brut vs log1p
p_brut <- vars %>%
  pivot_longer(everything(), names_to = "variable", values_to = "valeur") %>%
  ggplot(aes(x = valeur)) +
  geom_histogram(bins = 40) +
  facet_wrap(~ variable, scales = "free") +
  labs(title = "Brut")

p_log <- vars %>%
  mutate(across(everything(), log1p)) %>%
  pivot_longer(everything(), names_to = "variable", values_to = "valeur") %>%
  ggplot(aes(x = valeur)) +
  geom_histogram(bins = 40) +
  facet_wrap(~ variable, scales = "free") +
  labs(title = "log1p")

p_brut | p_log

# CONCLUSION (distributions)
# Skewness brut : de 2,0 à 63,4 -> queue droite forte pour les 9 variables.
# log1p ramène |skewness| < 1 pour 6 variables sur 9.
# Exceptions : nb_hospit (1,32 : pic de zéros), avg_out (-2,38) et max_out (-2,01)
#   -> log1p sur-corrige : queue gauche (petites valeurs, zéros).
# QQ-plot total_claims : brut très au-dessus de la droite (queue droite) :
#   log1p ~ droite (paliers = comptages entiers).
# Shapiro total_claims brut : W = 0,39, p < 2,2e-16 -> non gaussienne
#   (rejet attendu avec n = 4329 : on s'appuie surtout sur QQ-plot et skewness).
# => variables non gaussiennes + outliers : Spearman pour la matrice.



# ---------------------------------------------------------------------
# 4. Outliers (illustration sur total_claims)
# ---------------------------------------------------------------------
# Clôture de Tukey : Q3 + 1,5 x IQR = 88 + 1,5 x 78 = 205
sum(train_df$total_claims > 205)    # 503 prestataires
mean(train_df$total_claims > 205)   # 11,6 %

# parmi ces 503, quelle part est fraudeuse, comparée à 9,35 % global ?
mean(train_df$PotentialFraud[train_df$total_claims > 205]  == "1")   # 0,342
mean(train_df$PotentialFraud[train_df$total_claims <= 205] == "1")   # 0,061

# CONCLUSION (outliers)
# Les outliers ne sont pas des erreurs, cohérents avec les règles de logique,
# plausibles pour de gros prestataires, et informatifs (34 % de fraude contre 6 %).
# Mais un seuil seul n'attrape que 42 % des fraudeurs, d'où le besoin d'un modèle.
# -> outliers conservés.


# ---------------------------------------------------------------------
# 5. Analyse bivariée : fraudeurs contre non-fraudeurs
# ---------------------------------------------------------------------
# Visuelle : boxplots des 9 variables en log1p
train_df %>%
  mutate(across(-c(Provider, PotentialFraud), log1p)) %>%
  pivot_longer(-c(Provider, PotentialFraud),
               names_to = "variable", values_to = "valeur") %>%
  ggplot(aes(x = PotentialFraud, y = valeur, fill = PotentialFraud)) +
  geom_boxplot() +
  facet_wrap(~ variable, scales = "free_y") +
  labs(title = "Fraudeurs (1) contre non-fraudeurs (0), échelle log1p")

# Chiffrée : médiane de chaque variable, par groupe
train_df %>%
  select(-Provider) %>%
  group_by(PotentialFraud) %>%
  summarise(across(everything(), median)) %>%
  as.data.frame()

# Part de prestataires avec au moins 1 hospitalisation, par groupe
train_df %>%
  group_by(PotentialFraud) %>%
  summarise(part_hospit = mean(nb_hospit > 0))   # 0,337 (non-fraudeurs) vs 0,891 (fraudeurs)

# CONCLUSION (bivariée)
# Réclamations : 156 / 27 = 5,8, soit environ 6 fois plus (médiane fraudeurs / non-fraudeurs).
# Montants remboursés : 383 140 / 15 185 = 25,2, soit environ 25 fois plus.
# Montant moyen par réclamation ambulatoire : 274,55 / 251,26 = 1,09, soit + 9 %.
# L'écart vient surtout de l'hospitalisation (89 % des fraudeurs en ont au moins une,
# contre 34 %), car le montant moyen remboursé par réclamation ambulatoire est
# presque identique.


# ---------------------------------------------------------------------
# 6. Corrélation et multicolinéarité
# ---------------------------------------------------------------------
# Mesure : Spearman. Choix fait d'après l'EDA : queues lourdes, outliers
# Pearson serait dominé par quelques prestataires. Invariant à log1p
# Un seul coefficient pour toute la matrice (comparabilité)

sp <- cor(vars, method = "spearman")
round(sp, 2)
corrplot(sp, method = "color", type = "upper",
         addCoef.col = "black", number.cex = 0.7, tl.cex = 0.8)

# Seuil de repérage 0,85 sur |rho| (~72 % de variance partagée des rangs).
# Sert uniquement à lister les paires fortement liées ; chaque paire est
# ensuite jugée sur son sens métier.
seuil_rho <- 0.85
idx <- which(abs(sp) > seuil_rho & upper.tri(sp), arr.ind = TRUE)
data.frame(var1 = rownames(sp)[idx[, 1]],
           var2 = colnames(sp)[idx[, 2]],
           rho  = round(sp[idx], 3)) %>%
  arrange(desc(abs(rho)))

# CONCLUSION (matrice de Spearman, repère |rho| > 0,85)
# 7 paires fortement liées, qui forment 3 blocs :
#  - Hospitalisation : nb_hospit, avg_reimbursed_inp, max_reimbursed_inp
#    (rho de 0,94 à 0,98) : elles décrivent la même chose (hospitalisation ou non, et son ampleur).
#  - Volume : total_claims et nb_outpatient (0,96).
#  - Variable mixte : total_deductible (0,85 à 0,90 avec nb_hospit, total_reimbursed,
#    max_reimbursed_inp) : elle recoupe plusieurs blocs, car elle somme hospitalisation et ambulatoire.
# Les autres variables (ex. avg_reimbursed_out) ne sont proches d'aucune autre.
# La matrice ne compare que des paires : elle ne voit pas une redondance à 3 variables.

# Redondance exacte (la matrice, qui compare 2 à 2, ne la voit pas)
mod <- lm(as.numeric(as.character(PotentialFraud)) ~ .,
          data = train_df %>% select(-Provider))
alias(mod)

summary(lm(nb_outpatient ~ total_claims + nb_hospit, data = train_df))$r.squared   # R2 = 1

# CONCLUSION (alias)
# nb_outpatient = total_claims - nb_hospit : redondance exacte (R2 = 1).
# Une des trois variables est entièrement déduite des deux autres, elle n'apporte
# aucune information. On retire total_claims (somme des deux autres) avant le VIF.
# alias ne détecte que l'exact, la redondance partielle est traitée par le VIF.


# ---------------------------------------------------------------------
# 7. VIF (retrait itératif, une variable à la fois)
# ---------------------------------------------------------------------
vif_table <- function(data) {
  m <- glm(PotentialFraud ~ ., data = data, family = binomial)
  v <- vif(m)
  data.frame(variable = names(v), VIF = round(v, 1),
             part_expliquee = round(100 * (1 - 1 / v), 1)) %>%   # % expliqué par les autres
    arrange(desc(VIF))
}

# Raisonnement en 3 règles :
#  1. un retrait à la fois 
#  2. garder au moins un représentant par bloc 
#  3. juger au sens métier

train_vif <- train_df %>%
  select(-Provider, -total_claims) %>%
  mutate(across(-PotentialFraud, log1p))
vif_table(train_vif)                                        # itération 0 : toutes > 5

train_vif2 <- train_vif  %>% select(-max_reimbursed_inp)    # itération 1 (VIF 205)
vif_table(train_vif2)

train_vif3 <- train_vif2 %>% select(-max_reimbursed_out)    # itération 2 (VIF 56)
vif_table(train_vif3)

# Remarque : total_deductible est une variable mixte (hospitalisation + ambulatoire),
# dominée par l'hospitalisation (Spearman 0,87 avec nb_hospit, 0,38 avec nb_outpatient).

train_vif4 <- train_vif3 %>% select(-total_deductible)      # itération 3 (VIF 14)
vif_table(train_vif4)

# CONCLUSION (VIF, calculé sur log1p de toutes les variables)
#  1. max_reimbursed_inp retiré (VIF 205) : pic, redondant avec nb_hospit et avg_inp.
#  2. max_reimbursed_out retiré (VIF 56) : pic ambulatoire.
#  3. total_deductible retiré (VIF 14) : variable mixte, dominée par l'hospitalisation
#     (rho = 0,87 avec nb_hospit), qui recoupe les autres blocs.
# Résultat : 5 variables retenues, VIF max = 7,8 (nb_hospit) :
#   nb_hospit, nb_outpatient, total_reimbursed, avg_reimbursed_inp, avg_reimbursed_out.
# Critère : VIF < 10 (conventions 5 et 10). nb_hospit à 7,8 reste sous 10 : à surveiller.


# ---------------------------------------------------------------------
# 8. GLM baseline (binomial, lien logit)
# ---------------------------------------------------------------------
vars_modele <- c("nb_hospit", "nb_outpatient", "total_reimbursed",
                 "avg_reimbursed_inp", "avg_reimbursed_out")

# log1p : fonction fixe, sans paramètre appris -> pas de fuite de données
train_model <- train_df %>%
  select(PotentialFraud, all_of(vars_modele)) %>%
  mutate(across(all_of(vars_modele), log1p))

test_model <- test_df %>%
  select(PotentialFraud, all_of(vars_modele)) %>%
  mutate(across(all_of(vars_modele), log1p))

dim(train_model)   # 4329 x 6
dim(test_model)    # 1081 x 6

glm_base <- glm(PotentialFraud ~ ., data = train_model, family = binomial)
summary(glm_base)

# Odds ratios (exp(coef) et IC 95 %, variables en log1p :
# OR = effet d'une hausse de 1 sur log1p(x), soit x multiplié par ~2,72.
round(exp(cbind(OR = coef(glm_base), confint.default(glm_base))), 2)
# 2^coef = effet d'un doublement de la variable (plus parlant)
round(2^coef(glm_base), 2)

# CONCLUSION (GLM baseline)
# McFadden ~ 0,49 (1 − (déviance du modèle ÷ déviance du modèle vide) soit 1 - 1376,6 / 2689,9) 
# AIC 1388,6 (n'a de sens que pour comparer des modèles).
# total_reimbursed : le plus fort (OR 6,63 par x2,72 ; 3,71 par doublement), p < 2e-16.
# avg_reimbursed_inp : positif (OR 1,13 ; 1,09 par doublement), p = 0,002.
# nb_outpatient et avg_reimbursed_out : IC contient 1 -> effet non démontré à profil égal.
# nb_hospit : coefficient NÉGATIF (OR 0,71) : effet "toutes choses égales par ailleurs"
# de la colinéarité résiduelle avec avg_inp et total_reimbursed, ne pas lire de façon isolée.
# Association, pas causalité.


# ---------------------------------------------------------------------
# 9. Validation croisée stratifiée (5 parts) : performance du GLM
# ---------------------------------------------------------------------
# Objectif : mesurer la performance sur des prestataires jamais vus à l'entraînement,
# sans toucher au test. Métrique principale : PR-AUC (classe rare, repère = prévalence 0,0935).
set.seed(2026)
folds <- createFolds(train_model$PotentialFraud, k = 5)   # indices de chaque part (stratifiés)

oof_glm    <- rep(NA_real_, nrow(train_model))   # prédictions out-of-fold (jamais vues)
pr_auc_glm <- numeric(5)

for (i in seq_along(folds)) {
  idx_val <- folds[[i]]                                    # la part qui sert de contrôle
  
  fit <- glm(PotentialFraud ~ ., data = train_model[-idx_val, ], family = binomial)
  p   <- predict(fit, newdata = train_model[idx_val, ], type = "response")
  
  oof_glm[idx_val] <- p
  y <- as.numeric(as.character(train_model$PotentialFraud[idx_val]))
  pr_auc_glm[i] <- pr.curve(scores.class0 = p[y == 1],     # scores des fraudeurs
                            scores.class1 = p[y == 0])$auc.integral
}

round(pr_auc_glm, 3)                        # 0,680 0,748 0,802 0,571 0,689
mean(pr_auc_glm)                            # 0,698
sd(pr_auc_glm)                              # 0,086
mean(train_model$PotentialFraud == "1")     # repère : prévalence 0,0935

# CONCLUSION (CV du GLM)
# PR-AUC moyenne 0,698 (sd 0,086) contre 0,0935 pour un modèle au hasard (prévalence) :
# le GLM classe très au-dessus du hasard sur chacune des 5 parts (de 0,57 à 0,80).
# Les 5 modèles de la CV servent uniquement à mesurer le modèle final est réajusté
# sur tout le train.


# ---------------------------------------------------------------------
# 10. LASSO et Elastic Net : comparaison sur les mêmes parts
# ---------------------------------------------------------------------
# glmnet n'accepte pas de formule matrice x et vecteur y

x_all <- model.matrix(PotentialFraud ~ ., data = train_model)[, -1]
y_all <- as.numeric(as.character(train_model$PotentialFraud))

run_cv_glmnet <- function(alpha) {
  pr <- numeric(length(folds))
  for (i in seq_along(folds)) {
    idx_val <- folds[[i]]   # part de contrôle, jamais utilisée pour régler le modèle
    
    # lambda réglé par validation croisée interne, sur les 4 parts d'entraînement seulement
    cv_fit <- cv.glmnet(x_all[-idx_val, ], y_all[-idx_val],
                        family = "binomial", alpha = alpha)
    
    p <- as.numeric(predict(cv_fit, newx = x_all[idx_val, ],
                            s = "lambda.min", type = "response"))
    pr[i] <- pr.curve(scores.class0 = p[y_all[idx_val] == 1],
                      scores.class1 = p[y_all[idx_val] == 0])$auc.integral
  }
  pr
}

set.seed(2026)
pr_lasso <- run_cv_glmnet(alpha = 1)     # LASSO
pr_enet  <- run_cv_glmnet(alpha = 0.5)   # Elastic Net

comparaison <- data.frame(part = 1:5, GLM = pr_auc_glm, LASSO = pr_lasso, EN = pr_enet)
round(comparaison, 3)
round(colMeans(comparaison[, -1]), 3)    # GLM 0,698 : LASSO 0,694 : EN 0,696
round(pr_lasso - pr_auc_glm, 3)          # LASSO - GLM par part : de -0,008 à +0,001

# Variables gardées par le LASSO (ajusté sur tout le train, pour lire les coefficients)
set.seed(2026)
cv_full <- cv.glmnet(x_all, y_all, family = "binomial", alpha = 1)
coef(cv_full, s = "lambda.min")   # avg_reimbursed_out ~ 0 (0,0009), les autres conservées

# CONCLUSION (modèles pénalisés)
# GLM, LASSO et Elastic Net sont équivalents (écarts <= 0,004 en moyenne, de signe variable
# part par part). Avec 5 variables déjà nettoyées par le VIF et 4329 observations, la
# pénalité n'a presque rien à corriger.
# -> GLM conservé : le plus simple et le plus explicable (odds ratios, IC).
# XGBoost (Python) sera comparé avec les mêmes parts, le même seuil et le même test.


# ---------------------------------------------------------------------
# 11. Choix du seuil de décision (sur out-of-fold, jamais sur le test)
# ---------------------------------------------------------------------
# Le modèle donne un score (probabilité), l'action est binaire (contrôler ou non).
# Le seuil n'est pas 0,5 par défaut : il dépend des coûts et de la capacité.
head(oof_glm)
summary(oof_glm)   # moyenne 0,0937 ~ prévalence , médiane 0,0047 : presque tous les scores sont bas

# Deux seuils illustratifs
sum(oof_glm >= 0.5)   # 278 contrôlés
sum(oof_glm >= 0.1)   # 990 contrôlés
table(Controle = oof_glm >= 0.5, Fraude = train_model$PotentialFraud)
#   seuil 0,5 : 201 trouvés / 278 -> précision 72 %, rappel 50 % (204 fraudeurs ratés)
table(Controle = oof_glm >= 0.1, Fraude = train_model$PotentialFraud)
#   seuil 0,1 : 363 trouvés / 990 -> précision 37 %, rappel 90 % (42 fraudeurs ratés)
# Baisser le seuil : plus de contrôlés, plus de rappel, moins de précision.


######## ---- Hypothèses métier (à remplacer par les vraies valeurs en entreprise, IRL) ----
cout_controle     <- 400    # € par contrôle
gain_fraude       <- 3000   # € par fraude trouvée
capacite_centrale <- 0.10   # 10 % du portefeuille (ordre de grandeur de la prévalence 9,35 %)
# Précision minimale rentable = cout_controle / gain_fraude = 13,3 %

# ---- Grille de seuils sur les prédictions out-of-fold ----
y      <- as.numeric(as.character(train_model$PotentialFraud))
seuils <- seq(0.01, 0.90, by = 0.01)

res <- data.frame(seuil = seuils) %>%
  rowwise() %>%
  mutate(controles = sum(oof_glm >= seuil),
         trouves   = sum(oof_glm >= seuil & y == 1),
         precision = trouves / controles,
         rappel    = trouves / sum(y == 1),
         gain      = trouves * gain_fraude - controles * cout_controle) %>%
  ungroup()

# Meilleur seuil sous contrainte de capacité (pct = part du portefeuille contrôlable)
meilleur_seuil <- function(pct) {
  res %>%
    filter(controles <= pct * nrow(train_model)) %>%
    slice_max(gain, n = 1)
}

sans_contrainte <- res %>% slice_max(gain, n = 1) %>% mutate(capacite = "aucune")

avec_contrainte <- lapply(c(0.05, 0.10, 0.15), function(pct) {
  meilleur_seuil(pct) %>% mutate(capacite = paste0(pct * 100, " %"))
}) %>% bind_rows()

bind_rows(sans_contrainte, avec_contrainte) %>%
  select(capacite, seuil, controles, trouves, precision, rappel, gain) %>%
  mutate(across(c(precision, rappel), ~ round(.x, 3)))
# capacite seuil controles trouves precision rappel   gain
# aucune    0.16       750     337     0.449  0.832 711000
# 5 %       0.58       213     168     0.789  0.415 418800
# 10 %      0.35       404     259     0.641  0.640 615400
# 15 %      0.21       634     317     0.500  0.783 697400

# Seuil retenu : celui de la capacité centrale (fixé ici, JAMAIS réajusté sur le test)
seuil_final <- meilleur_seuil(capacite_centrale)$seuil   # 0,35

# CONCLUSION (seuil de décision)
# Hypothèses métier : coût d'un contrôle 400 €, gain d'une fraude trouvée 3 000 €
#   -> précision minimale rentable = 400 / 3000 = 13,3 %.
# Capacité de contrôle : 10 % du portefeuille (hypothèse), testée aussi à 5 % et 15 %.
# Seuil choisi sur les prédictions out-of-fold : 0,35.
# Sur le train (OOF) : 404 contrôlés, 259 fraudeurs trouvés,
# précision 64 %, rappel 64 %, gain estimé 615 400 €.
# Robustesse : précision > 13,3 % à 5 %, 10 % et 15 % (seuils 0,58 / 0,35 / 0,21).
# Gains décroissants : +196 600 € de 5 % à 10 %, +82 000 € de 10 % à 15 %,
# +13 600 € au-delà (contrôles ajoutés à ~17 % de précision, près de la limite de rentabilité).
# Ce n'est pas un optimum absolu : le seuil change avec les hypothèses (coûts, capacité).
# Limite : gain estimé sur les données ayant servi à choisir le seuil (optimiste).
# Le test donne le chiffre honnête.


# ---------------------------------------------------------------------
# 12. Évaluation finale sur le test , une seule fois
# ---------------------------------------------------------------------
# Modèle final : ajusté sur tout le train
glm_final <- glm(PotentialFraud ~ ., data = train_model, family = binomial)

# Scores sur le test (jamais vu), seuil fixé sur OOF et appliqué tel quel
p_test   <- predict(glm_final, newdata = test_model, type = "response")
y_test   <- as.numeric(as.character(test_model$PotentialFraud))
decision <- p_test >= seuil_final

table(Controle = decision, Fraude = y_test)

controles <- sum(decision)
trouves   <- sum(decision & y_test == 1)

data.frame(
  controles     = controles,
  part_controle = round(controles / nrow(test_model), 3),   # à comparer aux 10 % visés
  trouves       = trouves,
  precision     = round(trouves / controles, 3),
  rappel        = round(trouves / sum(y_test == 1), 3),
  gain          = trouves * gain_fraude - controles * cout_controle
)

# PR-AUC sur le test (repère : prévalence du test = 0,0934)
pr.curve(scores.class0 = p_test[y_test == 1],
         scores.class1 = p_test[y_test == 0])$auc.integral

# CONCLUSION (test)
# Seuil 0,35 : 99 prestataires contrôlés (9,2 % du portefeuille test), 59 fraudeurs trouvés
# sur 101 : précision 59,6 %, rappel 58,4 %, gain 137 400 € (127 € par prestataire,
# contre 142 € en OOF). PR-AUC test 0,648 (contre 0,698 en CV et 0,093 au hasard).
# Résultat un peu inférieur à l'OOF, comme attendu (seuil choisi sur l'OOF), sans signe de
# surapprentissage : PR-AUC test dans la fourchette des 5 parts (0,57 à 0,80), et
# précision très au-dessus du minimum de rentabilité de 13,3 %.
# Le test ne compte que 101 fraudeurs : précision et rappel ont une marge d'environ +/- 10 points.
#
# 0,35 est le seuil qui maximise le gain estimé sous mes hypothèses (400 € par contrôle,
# 3 000 € par fraude, 10 % de capacité). Ce n'est pas un optimum absolu : il changerait
# avec d'autres hypothèses. Sur le test, il donne 60 % de précision et 58 % de rappel,
# un peu en dessous de la validation croisée, mais bien au-dessus du minimum de rentabilité
# de 13,3 %.




# export pour Python (XGBOOST)
# Numéro de part de chaque prestataire du train

fold_id <- rep(NA_integer_, nrow(train_df))
for (i in seq_along(folds)) fold_id[folds[[i]]] <- i

export <- bind_rows(
  train_df %>% mutate(ensemble = "train", fold = fold_id),
  test_df  %>% mutate(ensemble = "test",  fold = NA_integer_)
)

write.csv(export, "df_split_R.csv", row.names = FALSE)

# Contrôles
table(export$ensemble, export$fold, useNA = "ifany")
dim(export)   # 5410 lignes, 13 colonnes


# ------------ Partie II temporalité 

act <- read.csv("derniere_activite.csv")
act$derniere_activite <- as.Date(act$derniere_activite)

sum(is.na(act$derniere_activite))     
range(act$derniere_activite)          

df_t <- df %>% left_join(act, by = "Provider")
nrow(df_t)                            
sum(is.na(df_t$derniere_activite))    

# coupure dans le temps 

# coupure = 80e percentile des dates (une vraie date du jeu de données)
coupure <- as.Date(unname(quantile(as.numeric(df_t$derniere_activite), 0.80, type = 1)),
                   origin = "1970-01-01")
coupure                               

train_t <- df_t %>% filter(derniere_activite <= coupure)
test_t  <- df_t %>% filter(derniere_activite >  coupure)

nrow(train_t); nrow(test_t)           
mean(train_t$PotentialFraud == "1")   
mean(test_t$PotentialFraud == "1")    


# GLM sur le train temporel, prédiction sur le test temporel

prep <- function(d) d %>%
  select(PotentialFraud, all_of(vars_modele)) %>%
  mutate(across(all_of(vars_modele), log1p))

train_tm <- prep(train_t)
test_tm  <- prep(test_t)

glm_temp <- glm(PotentialFraud ~ ., data = train_tm, family = binomial)
p_t <- predict(glm_temp, newdata = test_tm, type = "response")
y_t <- as.numeric(as.character(test_tm$PotentialFraud))

# resultats 
auc_t <- as.numeric(pROC::auc(pROC::roc(y_t, p_t, levels = c(0, 1),
                                        direction = "<", quiet = TRUE)))
pr_t  <- pr.curve(scores.class0 = p_t[y_t == 1],
                  scores.class1 = p_t[y_t == 0])$auc.integral

decision_t <- p_t >= seuil_final      
trouves_t  <- sum(decision_t & y_t == 1)

data.frame(
  roc_auc         = round(auc_t, 3),
  pr_auc          = round(pr_t, 3),
  prevalence_test = round(mean(y_t), 3),
  controles       = sum(decision_t),
  part_controle   = round(mean(decision_t), 3),
  trouves         = trouves_t,
  precision       = round(trouves_t / sum(decision_t), 3),
  rappel          = round(trouves_t / sum(y_t == 1), 3)
)

# Pour comparer : ROC-AUC du GLM final sur le test aléatoire 
pROC::auc(pROC::roc(y_test, p_test, levels = c(0, 1), direction = "<", quiet = TRUE))


# verification
median(train_t$total_claims); median(test_t$total_claims)

df_t %>%
  mutate(periode = ifelse(derniere_activite <= coupure, "train", "test"),
         gros = total_claims > 100) %>%
  group_by(periode, gros) %>%
  summarise(n = n(), taux_fraude = mean(PotentialFraud == "1"), .groups = "drop")

# Saut de prévalence 7 % -> 23 % : en partie un effet de sélection. Le test réunit surtout
# de gros prestataires (68 % ont plus de 100 claims, contre 16 % dans le train :
# médiane de total_claims 198 contre 24), et les gros sont bien plus souvent fraudeurs.
# Avec les taux du train appliqués à la composition du test, la prévalence serait
# d'environ 16 %, soit un peu plus de la moitié du saut.
# Le reste (gros prestataires : 32,6 % de fraude dans le test contre 22,2 % dans le train)
# n'est pas expliqué : effet de taille résiduel ou vraie évolution, non tranchable ici.


# ---------------------------------------------------------------------
# Export pour Python : mêmes prestataires, mêmes parts de CV
# ---------------------------------------------------------------------
fold_id <- rep(NA_integer_, nrow(train_df))
for (i in seq_along(folds)) fold_id[folds[[i]]] <- i

export <- bind_rows(
  train_df %>% mutate(ensemble = "train", fold = fold_id),
  test_df  %>% mutate(ensemble = "test",  fold = NA_integer_)
)
write.csv(export, "df_split_R.csv", row.names = FALSE)


# ---------------------------------------------------------------------
# Export des coefficients du GLM final pour l'application Streamlit
# ---------------------------------------------------------------------
coefs <- coef(glm_final)
write.csv(data.frame(terme = names(coefs), coef = as.numeric(coefs)),
          "glm_coefficients.csv", row.names = FALSE)







  
