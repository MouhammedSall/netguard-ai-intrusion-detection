"""NetGuard AI - Interface Streamlit de detection d'intrusions reseau."""
import pandas as pd
import streamlit as st

from src.predict import CHEMIN_DEMO, charger_modele, predire

st.set_page_config(page_title="NetGuard AI", page_icon="🛡️", layout="wide")
st.title("🛡️ NetGuard AI")
st.caption("Détection d'intrusions réseau par Machine Learning (Random Forest, UNSW-NB15)")


@st.cache_resource
def obtenir_modele():
    return charger_modele()


try:
    artefacts = obtenir_modele()
except FileNotFoundError as erreur:
    st.error(str(erreur))
    st.stop()

source = st.radio(
    "Source des données",
    ["Échantillon de démonstration", "Importer un fichier CSV"],
    horizontal=True,
)

if source == "Échantillon de démonstration":
    donnees = pd.read_csv(CHEMIN_DEMO)
else:
    fichier = st.file_uploader("Fichier CSV de connexions réseau", type="csv")
    if fichier is None:
        st.info("Importez un fichier CSV pour lancer l'analyse.")
        st.stop()
    donnees = pd.read_csv(fichier)

try:
    resultat = predire(donnees, artefacts)
except ValueError as erreur:
    st.error(str(erreur))
    st.stop()

total = len(resultat)
alertes = int(resultat["prediction"].sum())
col1, col2, col3 = st.columns(3)
col1.metric("Connexions analysées", total)
col2.metric("Alertes", alertes)
col3.metric("Part d'alertes", f"{alertes / total:.1%}")

st.subheader("Résultats")
resultat["verdict"] = resultat["prediction"].map({0: "Normal", 1: "ATTAQUE"})
colonnes = ["verdict", "proba_attaque"] + [
    c for c in ["proto", "service", "state", "dur", "sbytes", "dbytes"] if c in resultat.columns
]
st.dataframe(resultat[colonnes].sort_values("proba_attaque", ascending=False))