# Healthcare Provider Fraud Detection

**Pipeline complet SQL → R → Python pour prioriser les contrôles de prestataires de santé suspects de fraude. Avec une capacité de contrôle de 10 %, le modèle retrouve 59 fraudeurs sur 101 sur le test, soit environ 6 fois mieux qu'un contrôle au hasard. Protocole rigoureux : validation croisée, seuil fondé sur les coûts et la capacité, test utilisé une seule fois.**

Projet construit sur le dataset *Healthcare Provider Fraud Detection* 

**Application interactive :** [fraude-sante.streamlit.app](https://fraude-sante.streamlit.app) (Streamlit) : saisie du profil d'un prestataire, probabilité de fraude estimée par le GLM et décision de contrôle au seuil de 0,35.

---

## Contexte et objectif

Un assureur santé ne peut pas auditer tous ses prestataires : auditer coûte cher, et laisser passer une fraude coûte plus cher encore. L'objectif de ce projet est double :

1. **Détecter** les prestataires au comportement de facturation atypique, à partir de leur activité agrégée (volume de claims, montants remboursés, part hospitalisation/ambulatoire).
2. **Décider** quand déclencher un contrôle, en tenant compte du coût d'un contrôle, du gain d'une fraude trouvée et de la **capacité réelle** de l'équipe, pas seulement de la performance statistique du modèle.

## Stack et rôle de chaque outil

| Étape | Outil | Rôle |
|---|---|---|
| Exploration & jointures | **SQL** (DBeaver + SQLite) | Jointure des 3 tables sources (`Train`, `Train_Inpatientdata`, `Train_Outpatientdata`), agrégation au niveau prestataire (9 variables) et date de dernière activité |
| Modélisation statistique | **R** (glm, glmnet, caret, car, pROC, PRROC) | Audit des données, EDA, multicolinéarité, GLM, validation croisée, LASSO / Elastic Net, seuil de décision, test final, validation temporelle |
| Comparaison ML | **Python** (scikit-learn, XGBoost, SHAP) | Comparaison XGBoost sur les mêmes parts que R, GLM Python de contrôle, explication SHAP |
| Application | **Streamlit** | Interface de démonstration : probabilité de fraude du GLM et décision de contrôle selon le seuil, le coût et le gain |

## Méthodologie

- **Split stratifié 80/20** (graine 2026) effectué *avant* tout preprocessing, pour éviter toute fuite de données : 4329 prestataires en train, 1081 en test, fraude à 9,36 % et 9,34 %.
- **Audit des données** : aucun doublon, aucun NA, aucun montant négatif, règles de cohérence vérifiées (`total_claims` = `nb_hospit` + `nb_outpatient`, `max` ≥ moyenne, zéros structurels cohérents avec le `COALESCE` SQL).
- **Distributions et outliers** : asymétrie forte pour les 9 variables (skewness de 2,0 à 63,4), ramenée sous 1 en valeur absolue pour 6 d'entre elles par `log1p` (fonction fixe, sans paramètre appris, donc sans fuite). Outliers conservés : ce ne sont pas des erreurs, et ils sont très informatifs (34 % de fraude au-dessus de la clôture de Tukey, contre 6 %).
- **Multicolinéarité** (matrice de Spearman, `alias`, VIF itératif) pour passer de 9 à 5 variables, voir plus bas.
- **Évaluation** : validation croisée stratifiée en 5 parts sur le train, **PR-AUC** en métrique principale (repère du hasard : la prévalence, 0,0935), **mêmes parts pour tous les modèles** et comparaison part par part. Le test n'est ouvert qu'**une seule fois**, à la fin, sur le modèle et le seuil déjà fixés.
- **Seuil de décision calibré sur des prédictions out-of-fold** du train uniquement, à partir d'hypothèses métier explicites (400 € par contrôle, 3 000 € par fraude trouvée, soit une précision minimale rentable de 13,3 %) et d'une **contrainte de capacité** (10 % du portefeuille, testée aussi à 5 % et 15 %).

### Choix des variables : de 9 à 5

Une identité exacte (`nb_outpatient` = `total_claims` − `nb_hospit`, R² = 1) est repérée par `alias()`, puis le VIF est calculé sur `log1p` de toutes les variables et réduit **une variable à la fois**, en gardant un représentant par bloc et en jugeant le sens métier.

| Étape | Variable retirée | VIF au moment du retrait | Raison |
|---|---|---|---|
| 0 | `total_claims` | exact (alias) | Somme de `nb_hospit` et `nb_outpatient` |
| 1 | `max_reimbursed_inp` | 205 | Pic hospitalier, redondant avec `nb_hospit` et `avg_reimbursed_inp` |
| 2 | `max_reimbursed_out` | 56 | Pic ambulatoire |
| 3 | `total_deductible` | 14 | Variable mixte, dominée par l'hospitalisation (ρ = 0,87 avec `nb_hospit`) |

**Résultat : 5 variables** (`nb_hospit`, `nb_outpatient`, `total_reimbursed`, `avg_reimbursed_inp`, `avg_reimbursed_out`), VIF maximal 7,8 (`nb_hospit`).

## Résultats

### Validation croisée (5 parts, train de 4329 prestataires), PR-AUC

| Modèle | Part 1 | Part 2 | Part 3 | Part 4 | Part 5 | **Moyenne** |
|---|---|---|---|---|---|---|
| GLM (R) | 0,680 | 0,748 | 0,802 | 0,571 | 0,689 | **0,698** (sd 0,086) |
| LASSO (R) | 0,681 | 0,746 | 0,795 | 0,568 | 0,681 | **0,694** |
| Elastic Net (R, α = 0,5) | 0,681 | 0,746 | 0,801 | 0,568 | 0,686 | **0,696** |
| GLM (Python) | 0,682 | 0,748 | 0,803 | 0,574 | 0,690 | **0,700** (sd 0,085) |
| XGBoost (Python) | 0,646 | 0,712 | 0,768 | 0,616 | 0,715 | **0,691** (sd 0,060) |

Repère du hasard : 0,0935. Le GLM Python reproduit le GLM R (écart ≤ 0,003 par part), ce qui valide la chaîne. R utilise `pr.curve`, Python `average_precision_score` : le XGBoost se compare donc au GLM Python.

**Modèle final retenu : GLM (régression logistique).** Les quatre modèles sont équivalents : les écarts sont d'au plus 0,01 en moyenne et de signe variable d'une part à l'autre. À performance égale, on garde le plus simple et le plus explicable (odds ratios et intervalles de confiance), un critère important en assurance santé, où la décision de contrôler un prestataire doit pouvoir se justifier. Le LASSO n'élimine presque rien (seul le coefficient de `avg_reimbursed_out` est quasi nul) : avec 5 variables déjà nettoyées, la pénalité n'a presque rien à corriger.

### Lecture du GLM

Les variables sont en `log1p` : l'odds ratio (OR) est l'effet d'une hausse de 1 sur `log1p(x)`, soit x multiplié par environ 2,7. La dernière colonne est plus parlante : l'effet d'un **doublement** de la variable.

| Variable | OR | IC 95 % | Effet d'un doublement |
|---|---|---|---|
| `total_reimbursed` | 6,63 | 4,84 – 9,06 | × 3,71 |
| `avg_reimbursed_inp` | 1,13 | 1,05 – 1,23 | × 1,09 |
| `nb_hospit` | 0,71 | 0,54 – 0,94 | × 0,79 |
| `nb_outpatient` | 0,94 | 0,82 – 1,08 | × 0,96 (non démontré) |
| `avg_reimbursed_out` | 1,01 | 0,90 – 1,15 | × 1,01 (non démontré) |

`total_reimbursed` porte l'essentiel du signal. Le signe négatif de `nb_hospit` est un effet « toutes choses égales par ailleurs » de la colinéarité résiduelle avec les autres variables hospitalières : il ne se lit pas isolément (SHAP montre un effet positif). Association, pas causalité.

### Comparaison avec XGBoost et lecture SHAP

À 10 % de capacité (400 € / 3 000 €), sur les prédictions out-of-fold :

| Modèle | Seuil | Contrôlés | Trouvés | Précision | Rappel | Gain |
|---|---|---|---|---|---|---|
| GLM (Python) | 0,33 | 432 | 263 | 61 % | 65 % | **616 200 €** |
| XGBoost | 0,32 | 415 | 254 | 61 % | 63 % | **596 000 €** |

XGBoost n'apporte aucun gain démontré. SHAP explique pourquoi :

| Variable | Importance SHAP (moyenne de \|SHAP\|) |
|---|---|
| `total_reimbursed` | 2,28 |
| `nb_hospit` | 0,49 |
| `nb_outpatient` | 0,24 |
| `avg_reimbursed_out` | 0,22 |
| `avg_reimbursed_inp` | 0,20 |

Un signal domine (`total_reimbursed`), avec un effet quasi monotone : peu de non-linéarité ou d'interaction à exploiter, ce qui est cohérent avec un modèle linéaire suffisant. SHAP décrit le raisonnement du *modèle*, pas une causalité ; avec des variables corrélées, il répartit le poids entre elles.

### Choix du seuil (out-of-fold, GLM)

| Capacité de contrôle | Seuil | Contrôlés | Trouvés | Précision | Rappel | Gain estimé |
|---|---|---|---|---|---|---|
| 5 % | 0,58 | 213 | 168 | 79 % | 42 % | 418 800 € |
| **10 % (retenu)** | **0,35** | **404** | **259** | **64 %** | **64 %** | **615 400 €** |
| 15 % | 0,21 | 634 | 317 | 50 % | 78 % | 697 400 € |
| Aucune | 0,16 | 750 | 337 | 45 % | 83 % | 711 000 € |

Les 400 €, 3 000 € et la capacité sont des **hypothèses** (en entreprise, elles viendraient du métier). La précision reste au-dessus du minimum rentable (13,3 %) à toutes les capacités. Les gains sont décroissants : de 15 % à « aucune limite », les 116 contrôles supplémentaires ne trouvent que 20 fraudeurs, soit 17 % de précision sur ces contrôles ajoutés (contre 50 % pour l'ensemble à 15 %) 

### Évaluation finale sur le test (1081 prestataires, 101 fraudeurs), utilisé une seule fois

| Indicateur | Out-of-fold (train) | **Test** |
|---|---|---|
| Part du portefeuille contrôlée | 9,3 % | **9,2 %** (99 prestataires) |
| Fraudeurs trouvés | 259 | **59 sur 101** |
| Précision | 64 % | **59,6 %** |
| Rappel | 64 % | **58,4 %** |
| Gain par prestataire | 142 € | **127 €** |
| PR-AUC (hasard = 0,093) | 0,698 (CV) | **0,648** |

Le résultat est un peu inférieur à l'out-of-fold, comme attendu (le seuil y a été choisi), sans signe de surapprentissage. Le test ne compte que 101 fraudeurs : précision et rappel ont une marge d'environ ± 10 points.

## Partie II — Validation temporelle (out-of-time)

Le split aléatoire évalue le modèle dans des conditions idéales. La question avant tout déploiement est autre : le modèle tient-il quand on l'entraîne sur le passé et qu'on le teste sur des prestataires plus récents, le scénario réel de mise en production ?

Une date de dernière activité par prestataire a été extraite en SQL : la plus récente de ses dates de claim, hospitalier et/ou ambulatoire (`MAX(ClaimStartDt)` sur les tables Inpatient et Outpatient). La plupart des prestataires ont les deux types d'activité, mais une minorité n'en a qu'un seul ; un `LEFT JOIN` + `CASE WHEN` gère ce cas pour que l'absence de l'un des deux types (NULL) ne fausse pas le calcul. La logique est écrite une seule fois dans une vue (`v_derniere_activite`), avec des contrôles (5410 lignes, 0 NULL). Les claims couvrent environ 13 mois (2008-11-27 à 2009-12-31). Une coupure au 80ᵉ percentile de cette date (2009-12-30) définit le split : train = prestataires actifs jusqu'à la coupure (4699), test = actifs après (711).

Le GLM (5 variables) est ajusté sur le train temporel et testé sur le test temporel, avec le seuil de 0,35 **fixé en amont et non modifié**.

| Split | ROC-AUC | PR-AUC | Taux de fraude Train / Test |
|---|---|---|---|
| Aléatoire (GLM, test) | 0,922 | 0,648 | 9,36 % / 9,34 % |
| Temporel (validation pré-déploiement) | 0,926 | 0,821 | 7,21 % / 23,49 % |

**Le ROC-AUC reste stable (0,922 → 0,926)** malgré un split plus exigeant : le modèle n'a pas appris un motif qui s'effondre sur des prestataires plus récents. C'est le résultat qui compte ici.

Le PR-AUC, lui, **n'est pas comparable entre les deux lignes** : il est mécaniquement tiré vers le haut par le taux de fraude plus élevé du test temporel (23,5 % contre 9,3 % ; le hasard y vaut 0,235). Le ROC-AUC, insensible au déséquilibre de classes, est le seul critère fiable pour juger la stabilité.

**Au seuil 0,35**, le test temporel donne 167 prestataires contrôlés (23,5 % du portefeuille), 124 fraudeurs trouvés, précision 74 % et rappel 74 % (égaux par coïncidence : 167 contrôlés et 167 fraudeurs). Point concret : un seuil fixe contrôle **plus de 2 fois plus** de prestataires que les 10 % visés quand la prévalence monte. Il faudrait relever le seuil pour respecter la capacité, ce qui justifie un **suivi du modèle dans le temps**.

### D'où vient le saut de fraude (7 % → 23 %) ?

| Période | Prestataires ≤ 100 claims : taux de fraude | Prestataires > 100 claims : taux de fraude | Part de prestataires > 100 claims |
|---|---|---|---|
| Train | 4,4 % | 22,2 % | 16 % |
| Test | 4,4 % | 32,6 % | 68 % |

Le test réunit surtout de gros prestataires (médiane de `total_claims` : 198 contre 24), et les gros sont bien plus souvent fraudeurs. Avec les taux du train appliqués à la composition du test, la prévalence serait d'environ 16 % : **la sélection explique un peu plus de la moitié du saut**. Le reste (32,6 % de fraude chez les gros prestataires du test contre 22,2 % dans le train) n'est pas expliqué : effet de taille résiduel ou vraie évolution, non tranchable ici.

À prendre avec précaution : un seul point de coupure, 711 prestataires dans le test, et les variables sont calculées sur l'intégralité de l'historique du prestataire. Un prestataire actif des deux côtés de la coupure voit donc ses variables intégrer un peu d'information postérieure, une fuite partielle assumée par simplicité. Une version plus rigoureuse recalculerait les variables avec les seuls claims antérieurs à la coupure.

## Évolution du projet

Ce projet est la seconde version d'un premier pipeline (LASSO et XGBoost). Voici ce qui a changé, et pourquoi.

| Sujet | Première version | Version actuelle | Pourquoi |
|---|---|---|---|
| **Évaluation** | ROC-AUC et PR-AUC sur le test, un seul découpage | CV stratifiée en 5 parts, PR-AUC, test ouvert une seule fois | Choisir le modèle sur le test, c'est le laisser influencer le choix. La PR-AUC convient mieux à une classe rare (9 %). |
| **Comparaison des modèles** | Chaque modèle sur le test | Mêmes 5 parts pour tous, comparaison part par part | Pour qu'un écart vienne du modèle, pas du hasard du découpage. |
| **Variables** | 9 variables conservées ; redondances diagnostiquées mais non traitées, le LASSO choisissait (3 en R, 6 en Python, instable) | 5 variables choisies via `alias`, VIF et sens métier | Les variables redondantes rendaient les coefficients instables. |
| **Modèle retenu** | LASSO (le GLM n'était qu'une baseline à 2 variables) | GLM à 5 variables | Modèles équivalents (PR-AUC de 0,69 à 0,70) : on garde le plus simple et explicable. |
| **Seuil de décision** | Seuil de coût (0,019) et seuil de Youden | Seuil sur coûts **et capacité de contrôle** (0,35) | La capacité des enquêteurs est une contrainte réelle. |

**Lecture honnête :** le modèle n'est pas devenu meilleur, c'est la **méthode** qui est devenue plus rigoureuse. La PR-AUC sur le test passe de 0,705 (première version) à 0,648 (version actuelle), mais les deux ne se comparent pas : les variables diffèrent (9 contre 5), le modèle de la première version avait été choisi en regardant le test, et le test ne compte que 101 fraudeurs (PR-AUC bruitée : de 0,57 à 0,80 selon les parts en CV).

## Rigueur méthodologique : erreurs identifiées et corrigées

Un projet de data science n'est pas linéaire, voici les erreurs rencontrées en cours de route et comment elles ont été corrigées, par souci de transparence :

1. **Fuite de données sur le seuil de décision** (première version). La première version calibrait et évaluait le seuil sur l'ensemble du dataset. → Split stratifié strict et seuil calibré uniquement sur des prédictions out-of-fold du train.
2. **Test utilisé pour comparer les modèles** (première version). Choisir le modèle d'après ses scores sur le test est une fuite subtile. → Dans la version actuelle, la comparaison se fait en validation croisée, sur les mêmes parts, et le test n'est ouvert qu'une fois.
3. **Non-reproductibilité malgré un `set.seed()` fixé** (première version) : une mise à jour de package avait changé les résultats. → `requirements.txt` en Python, et parts de validation croisée exportées de R vers Python pour que les deux comparent exactement les mêmes prestataires.
4. **`vif()` plantait sur le modèle complet** (`there are aliased coefficients in the model`) : le modèle à 9 variables contient une identité exacte. → Diagnostic avec `alias()` d'abord, puis VIF itératif.
5. **Commentaire SQL inexact sur le fan-out** : joindre deux tables à granularité fine gonfle les `SUM` (et les `COUNT` sans `DISTINCT`) ; le contre-exemple utilisait `COUNT(DISTINCT ...)`, qui masque le problème pour les comptages. → Commentaire corrigé, agrégation avant jointure conservée.

## Dashboard interactif

L'application [fraude-sante.streamlit.app](https://fraude-sante.streamlit.app) applique le GLM final : elle lit ses coefficients (exportés depuis R, dossier `streamlit_artifacts`), applique la formule à un profil saisi (5 variables, en `log1p`) et compare la probabilité au seuil de 0,35. Des curseurs permettent de modifier le seuil, le coût d'un contrôle et le gain d'une fraude, un encadré détaille la contribution de chaque variable. Outil de démonstration : les montants sont des hypothèses.

## Données

Dataset source : [Healthcare Provider Fraud Detection](https://www.kaggle.com/datasets/rohitrox/healthcare-provider-fraud-detection-analysis) (Kaggle). Les fichiers de données ne sont pas inclus dans ce repo, à télécharger séparément sur Kaggle pour ré-exécuter les scripts.

## Structure du repo

```
healthcare-provider-fraud-detection/
├── README.md
├── requirements.txt
├── app.py                             # Application Streamlit (GLM, seuil de 0,35)
├── streamlit_artifacts/
│   └── glm_coefficients.csv           # Coefficients du GLM final, exportés depuis R
└── analysis/
    ├── 01_sql/
    │   └── socle_fraude_propre.sql    # Jointures, agrégation (9 variables), date de dernière activité
    ├── 02_r/
    │   └── pipeline_fraude_propre.R   # Audit, EDA, VIF, GLM, CV, LASSO/EN, seuil, test, validation temporelle
    └── 03_python/
        └── xgboost_fraude.py          # XGBoost et GLM sur les mêmes parts, SHAP
```

## Pistes d'amélioration

- Recalculer les variables de la validation temporelle avec les seuls claims antérieurs à la coupure, et tester plusieurs points de coupure.
- Régler finement XGBoost à l'intérieur des parts d'entraînement, pour vérifier qu'un modèle réglé ne dépasse pas le GLM.
- Mettre en place un suivi de la performance et un ajustement du seuil dans le temps (la prévalence peut changer).
- Remplacer les hypothèses de coût, de gain et de capacité par les vraies valeurs métier.
- Exploiter la table des bénéficiaires (patients distincts, maladies chroniques…) pour enrichir les variables.
- Vérifier la calibration des probabilités (courbe de calibration, score de Brier), puisque l'application affiche une probabilité.
- Estimer des intervalles de confiance par bootstrap pour la précision et le rappel sur le test.

---

*Projet réalisé par Lucas Manns, data scientist / statisticien junior*
