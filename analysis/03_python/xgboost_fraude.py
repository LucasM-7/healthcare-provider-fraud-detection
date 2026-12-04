# =====================================================================
# Healthcare Provider Fraud Detection : XGBoost contre GLM, puis SHAP (Python)
# Entrée : df_split_R.csv, exporté par le pipeline R (colonnes "ensemble" = train/test
#          et "fold" = numéro de part de validation croisée, 1 à 5, pour le train).
# Principe : mêmes prestataires, mêmes 5 parts et mêmes 5 variables que le GLM en R,
#            pour que la comparaison vienne du modèle et pas du découpage.
# Étapes : lecture -> variables -> CV XGBoost -> GLM Python de contrôle
#          -> gain à 10 % de capacité -> SHAP
# Dépendances : voir requirements.txt
# =====================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
from xgboost import XGBClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------------
# 1. Lecture du fichier exporté par R et contrôles
# ---------------------------------------------------------------------
df = pd.read_csv("df_split_R.csv")

print(df.shape)                                         # attendu : (5410, 13)
print(df["ensemble"].value_counts())                    # train 4329, test 1081
print(df.groupby("ensemble")["PotentialFraud"].mean())  # ~0,0936 (train) et ~0,0934 (test)
print(df.loc[df["ensemble"] == "train", "fold"].value_counts().sort_index())  # 866 866 865 866 866


# ---------------------------------------------------------------------
# 2. Variables : les 5 retenues après alias et VIF, en log1p
# ---------------------------------------------------------------------
vars_modele = ["nb_hospit", "nb_outpatient", "total_reimbursed",
               "avg_reimbursed_inp", "avg_reimbursed_out"]

# Séparer train et test grâce à la colonne "ensemble"
train = df[df["ensemble"] == "train"].reset_index(drop=True)
test = df[df["ensemble"] == "test"].reset_index(drop=True)

# X = les 5 variables (en log1p), y = la cible
X_train = np.log1p(train[vars_modele])
y_train = train["PotentialFraud"]
X_test = np.log1p(test[vars_modele])
y_test = test["PotentialFraud"]

# Numéro de part de chaque prestataire du train (1 à 5), lu dans le fichier R
fold_train = train["fold"].astype(int)

print(X_train.shape, X_test.shape)          # (4329, 5) (1081, 5)
print(y_train.mean(), y_test.mean())
print(fold_train.value_counts().sort_index())


# ---------------------------------------------------------------------
# 3. Validation croisée : fonction commune à tous les modèles
# ---------------------------------------------------------------------
def cv_pr_auc(make_model, X, y, folds):
    """Apprend sur 4 parts, prédit la 5e, et note la PR-AUC de chaque part."""
    oof = np.zeros(len(y))                       # prédictions out-of-fold
    scores = []
    for k in sorted(folds.unique()):
        val = (folds == k).to_numpy()            # la part de contrôle
        model = make_model()
        model.fit(X[~val], y[~val])              # apprend sur les 4 autres parts
        p = model.predict_proba(X[val])[:, 1]    # score de fraude sur la part de contrôle
        oof[val] = p
        scores.append(average_precision_score(y[val], p))
    return np.array(scores), oof


# XGBoost : réglages fixés d'avance, sans réglage fin
def make_xgb():
    return XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=3,
                         subsample=0.8, colsample_bytree=0.8,
                         random_state=2026, eval_metric="aucpr")


scores_xgb, oof_xgb = cv_pr_auc(make_xgb, X_train, y_train, fold_train)

print(np.round(scores_xgb, 3))                       # 0,646 0,712 0,768 0,616 0,715
print(scores_xgb.mean(), scores_xgb.std(ddof=1))     # 0,691 et 0,060


# ---------------------------------------------------------------------
# 4. GLM en Python (contrôle) : même fonction, mêmes parts
# ---------------------------------------------------------------------
# Les PR-AUC de R (pr.curve) et de Python (average_precision_score) ne sont pas calculées
# avec exactement la même formule. Pour comparer proprement XGBoost au GLM, on recalcule
# donc le GLM en Python. Régression logistique sans pénalité = glm(family = binomial) ;
# StandardScaler ne change pas les prédictions mais aide la convergence.
def make_glm():
    return make_pipeline(StandardScaler(),
                         LogisticRegression(penalty=None, max_iter=1000))


scores_glm, oof_glm_py = cv_pr_auc(make_glm, X_train, y_train, fold_train)

print(np.round(scores_glm, 3))                       # 0,682 0,748 0,803 0,574 0,690
print(scores_glm.mean(), scores_glm.std(ddof=1))     # 0,700 et 0,085 (R : 0,698)
print(np.round(scores_xgb - scores_glm, 3))          # XGBoost - GLM : -0,036 -0,036 -0,035 +0,041 +0,024

# CONCLUSION (PR-AUC en validation croisée)
# Le GLM Python reproduit le GLM R (écart <= 0,003 par part) : la chaîne est fiable.
# XGBoost (0,691) et GLM (0,700) sont équivalents : écarts de signe variable d'une part à l'autre.


# ---------------------------------------------------------------------
# 5. Comparaison au niveau métier : gain à 10 % de capacité
# ---------------------------------------------------------------------
# La PR-AUC compare des classements. On compare aussi ce qui compte pour l'assureur :
# le gain avec 400 € par contrôle, 3 000 € par fraude trouvée et 10 % de capacité
# (hypothèses métier, comme dans le pipeline R).
def gain_sous_capacite(oof, y, capacite=0.10, cout=400, gain_fraude=3000):
    y = np.asarray(y)
    best = None
    for s in np.arange(0.01, 0.91, 0.01):
        dec = oof >= s
        n = int(dec.sum())
        if n == 0 or n > capacite * len(y):
            continue
        vp = int((dec & (y == 1)).sum())
        g = vp * gain_fraude - n * cout
        if best is None or g > best["gain"]:
            best = dict(seuil=round(float(s), 2), controles=n, trouves=vp,
                        precision=round(vp / n, 3), rappel=round(vp / y.sum(), 3),
                        gain=g)
    return best


print("GLM    ", gain_sous_capacite(oof_glm_py, y_train))
# seuil 0,33 ; 432 contrôlés ; 263 trouvés ; précision 0,609 ; rappel 0,649 ; gain 616 200 €
print("XGBoost", gain_sous_capacite(oof_xgb, y_train))
# seuil 0,32 ; 415 contrôlés ; 254 trouvés ; précision 0,612 ; rappel 0,627 ; gain 596 000 €

# CONCLUSION (gain métier)
# XGBoost n'apporte rien de plus que le GLM, ni en classement ni en euros (596 000 € contre
# 616 200 €). On garde le GLM : plus simple et explicable (odds ratios, intervalles de confiance).


# ---------------------------------------------------------------------
# 6. SHAP : que regarde XGBoost ?
# ---------------------------------------------------------------------
# SHAP décompose la prédiction en la contribution de chaque variable (en log-odds).
# On l'applique sur le train : on explique le modèle, on n'en mesure pas la performance.

# 1. XGBoost final, ajusté sur tout le train (comme glm_final en R)
xgb_final = make_xgb()
xgb_final.fit(X_train, y_train)

# 2. Valeurs SHAP
explainer = shap.TreeExplainer(xgb_final)
shap_values = explainer.shap_values(X_train)

# 3. Importance globale : moyenne de |SHAP| par variable
importance = pd.Series(np.abs(shap_values).mean(axis=0),
                       index=X_train.columns).sort_values(ascending=False)
print(importance.round(3))
# total_reimbursed 2,280 ; nb_hospit 0,494 ; nb_outpatient 0,241 ;
# avg_reimbursed_out 0,222 ; avg_reimbursed_inp 0,204

# 4. Graphiques
shap.summary_plot(shap_values, X_train, plot_type="bar")   # importance par variable
shap.summary_plot(shap_values, X_train)                    # effet détaillé

# CONCLUSION (SHAP)
# total_reimbursed domine, avec un effet monotone : plus le total remboursé est élevé, plus la
# probabilité de fraude monte. Les autres variables pèsent peu. C'est cohérent avec le GLM :
# peu de non-linéarité à exploiter, ce qui explique pourquoi XGBoost ne fait pas mieux.
# nb_hospit a un effet positif ici, alors que son coefficient est négatif dans le GLM : ce signe
# négatif vient de la colinéarité avec les autres variables hospitalières.
# SHAP décrit le raisonnement du modèle, pas une causalité ; avec des variables corrélées,
# il répartit le poids entre elles.
