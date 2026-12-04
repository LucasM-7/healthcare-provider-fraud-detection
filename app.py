# =====================================================================
# Healthcare Provider Fraud Detection : application Streamlit
# Le modèle final est un GLM (régression logistique) : l'application lit ses 6 coefficients
# (exportés depuis R) et applique la formule. Aucun fichier de modèle, aucune dépendance à R.
#   probabilité = 1 / (1 + exp(-(intercept + somme(coef * log1p(variable)))))
# =====================================================================

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Détection de fraude santé", page_icon="🩺", layout="centered")

# ---------------------------------------------------------------------
# Coefficients du GLM final (exportés depuis R : glm_coefficients.csv)
# ---------------------------------------------------------------------
CHEMIN = Path(__file__).parent / "streamlit_artifacts" / "glm_coefficients.csv"


@st.cache_data
def charger_coefficients():
    c = pd.read_csv(CHEMIN)
    return dict(zip(c["terme"], c["coef"]))


coefs = charger_coefficients()

# Seuil retenu dans le pipeline R (capacité de contrôle de 10 %, hypothèses 400 € / 3 000 €)
SEUIL_RETENU = 0.35


def probabilite_fraude(profil):
    """Probabilité de fraude du GLM pour un profil (dictionnaire de 5 variables brutes)."""
    z = coefs["(Intercept)"]
    for nom, valeur in profil.items():
        z += coefs[nom] * np.log1p(valeur)      # les variables du GLM sont en log1p
    return 1 / (1 + np.exp(-z))


# ---------------------------------------------------------------------
# Titre
# ---------------------------------------------------------------------
st.title("Détection de fraude chez les prestataires de santé")
st.write(
    "Saisis l'activité agrégée d'un prestataire : le modèle (GLM, régression logistique) estime "
    "sa probabilité d'être frauduleux, puis la compare au seuil de contrôle."
)

# ---------------------------------------------------------------------
# Barre latérale : paramètres de décision
# ---------------------------------------------------------------------
st.sidebar.header("Paramètres de décision")
seuil = st.sidebar.slider(
    "Seuil de contrôle", 0.05, 0.95, SEUIL_RETENU, 0.01,
    help="Seuil retenu dans l'analyse : 0,35 (capacité de 10 % du portefeuille). "
         "Un prestataire dont la probabilité dépasse ce seuil est à contrôler.")
cout = st.sidebar.number_input("Coût d'un contrôle (€)", min_value=1, value=400, step=50)
gain = st.sidebar.number_input("Gain d'une fraude trouvée (€)", min_value=1, value=3000, step=100)
st.sidebar.caption(
    f"Précision minimale rentable : {cout / gain:.1%} (coût ÷ gain). "
    "Ces montants sont des hypothèses, pas des données."
)
if abs(seuil - SEUIL_RETENU) > 1e-9:
    st.sidebar.warning(
        "Le seuil de 0,35 vient d'une analyse sur 10 % de capacité. "
        "Un autre seuil change le nombre de prestataires contrôlés.")

# ---------------------------------------------------------------------
# Saisie du profil
# ---------------------------------------------------------------------
st.subheader("Profil du prestataire")

col1, col2 = st.columns(2)
with col1:
    nb_hospit = st.number_input("Nombre de claims hospitaliers", min_value=0, value=5, step=1)
    nb_outpatient = st.number_input("Nombre de claims ambulatoires", min_value=0, value=20, step=1)
    total_reimbursed = st.number_input(
        "Total remboursé (hospitalier + ambulatoire)", min_value=0.0, value=100000.0, step=1000.0,
        help="Somme des montants remboursés, dans les unités du jeu de données.")
with col2:
    avg_inp = st.number_input(
        "Remboursement moyen par claim hospitalier", min_value=0.0, value=5000.0, step=100.0,
        help="Mettre 0 si le prestataire n'a aucune activité hospitalière.")
    avg_out = st.number_input(
        "Remboursement moyen par claim ambulatoire", min_value=0.0, value=300.0, step=10.0,
        help="Mettre 0 si le prestataire n'a aucune activité ambulatoire.")

# Contrôles de cohérence (les mêmes règles que dans l'audit des données)
if nb_hospit == 0 and avg_inp > 0:
    st.warning("Aucun claim hospitalier : le remboursement moyen hospitalier devrait être 0.")
if nb_outpatient == 0 and avg_out > 0:
    st.warning("Aucun claim ambulatoire : le remboursement moyen ambulatoire devrait être 0.")
if total_reimbursed < avg_inp * nb_hospit + avg_out * nb_outpatient - 1:
    st.warning("Le total remboursé semble inférieur à la somme des remboursements moyens "
               "× nombre de claims : vérifie la saisie.")

# ---------------------------------------------------------------------
# Résultat
# ---------------------------------------------------------------------
profil = {
    "nb_hospit": nb_hospit,
    "nb_outpatient": nb_outpatient,
    "total_reimbursed": total_reimbursed,
    "avg_reimbursed_inp": avg_inp,
    "avg_reimbursed_out": avg_out,
}
p = probabilite_fraude(profil)

st.subheader("Résultat")
m1, m2 = st.columns(2)
m1.metric("Probabilité de fraude estimée", f"{p:.1%}")
m2.metric("Seuil de contrôle", f"{seuil:.0%}")

if p >= seuil:
    st.error("**Contrôle recommandé** : la probabilité dépasse le seuil.")
else:
    st.success("**Pas de contrôle recommandé** : la probabilité est sous le seuil.")

# Gain espéré d'un contrôle sur ce profil : p x gain - coût
gain_espere = p * gain - cout
st.write(
    f"Gain espéré d'un contrôle pour ce profil : **{gain_espere:,.0f} €** "
    f"(p × {gain:,} € − {cout:,} €).".replace(",", " ")
)
st.caption(
    "Le contrôle est rentable en espérance quand la probabilité dépasse coût ÷ gain "
    f"({cout / gain:.1%}). Le seuil de 0,35 est plus élevé car il tient aussi compte "
    "de la capacité de contrôle de l'équipe (10 % du portefeuille)."
)

# ---------------------------------------------------------------------
# Lecture du modèle : contribution de chaque variable
# ---------------------------------------------------------------------
with st.expander("Comment la probabilité est calculée"):
    lignes = [{"Terme": "Constante (intercept)", "Valeur": "", "Contribution (log-odds)": coefs["(Intercept)"]}]
    for nom, valeur in profil.items():
        lignes.append({"Terme": nom, "Valeur": f"{valeur:,.0f}".replace(",", " "),
                       "Contribution (log-odds)": coefs[nom] * np.log1p(valeur)})
    detail = pd.DataFrame(lignes)
    z = detail["Contribution (log-odds)"].sum()
    detail["Contribution (log-odds)"] = detail["Contribution (log-odds)"].round(2)
    st.dataframe(detail, hide_index=True)
    st.write(f"Somme = **{z:.2f}** (log-odds), soit une probabilité de 1 / (1 + e^(−{z:.2f})) = **{p:.1%}**.")
    st.caption(
        "Les variables sont transformées par log1p avant d'entrer dans la formule. "
        "Association statistique, pas causalité : le signe négatif de `nb_hospit` est un effet "
        "« toutes choses égales par ailleurs » lié à la colinéarité avec les autres variables hospitalières."
    )

st.divider()
st.caption(
    "Projet de portfolio : GLM à 5 variables entraîné sur 4 329 prestataires (dataset Kaggle "
    "Healthcare Provider Fraud Detection). Outil de démonstration, pas un outil de décision réelle."
)
