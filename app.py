"""NetGuard AI - Interface Streamlit de detection d'intrusions reseau."""
import pandas as pd
import streamlit as st

from src.predict import CHEMIN_DEMO, RACINE, charger_modele, predire

DOSSIER_FIGURES = RACINE / "results"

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

seuil = st.slider(
    "Seuil de décision : une connexion est classée « attaque » si sa probabilité d'attaque dépasse ce seuil",
    min_value=0.1, max_value=0.9, value=0.5, step=0.05,
)
st.caption("Un seuil plus élevé réduit les fausses alarmes, mais laisse passer davantage d'attaques.")

try:
    resultat = predire(donnees, artefacts)
except ValueError as erreur:
    st.error(str(erreur))
    st.stop()

resultat["prediction"] = (resultat["proba_attaque"] > seuil).astype(int)
resultat["verdict"] = resultat["prediction"].map({0: "Normal", 1: "ATTAQUE"})

total = len(resultat)
alertes = int(resultat["prediction"].sum())
haute_confiance = int((resultat["proba_attaque"] > 0.9).sum())

col1, col2, col3, col4 = st.columns(4)
col1.metric("Connexions analysées", total)
col2.metric("Alertes", alertes)
col3.metric("Part d'alertes", f"{alertes / total:.1%}")
col4.metric("Alertes à haute confiance (> 0,9)", haute_confiance)

onglets = st.tabs(["Résultats", "Graphiques", "Performances du modèle"])

with onglets[0]:
    colonnes = ["verdict", "proba_attaque"] + [
        c for c in ["proto", "service", "state", "dur", "sbytes", "dbytes"]
        if c in resultat.columns
    ]
    st.dataframe(resultat[colonnes].sort_values("proba_attaque", ascending=False))

with onglets[1]:
    gauche, droite = st.columns(2)
    with gauche:
        st.markdown("**Répartition des verdicts**")
        st.bar_chart(resultat["verdict"].value_counts())
    with droite:
        st.markdown("**Distribution des probabilités d'attaque**")
        bornes = [i / 10 for i in range(11)]
        noms = [f"{i / 10:.1f}-{(i + 1) / 10:.1f}" for i in range(10)]
        tranches = pd.cut(resultat["proba_attaque"], bins=bornes, labels=noms, include_lowest=True)
        st.bar_chart(tranches.value_counts().sort_index())

    if "label" in resultat.columns:
        st.markdown("### Comparaison avec la réalité")
        reel = resultat["label"]
        pred = resultat["prediction"]
        vp = int(((pred == 1) & (reel == 1)).sum())
        fp = int(((pred == 1) & (reel == 0)).sum())
        fn = int(((pred == 0) & (reel == 1)).sum())
        rappel = vp / (vp + fn) if (vp + fn) else 0
        precision = vp / (vp + fp) if (vp + fp) else 0
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Attaques détectées (rappel)", f"{rappel:.1%}")
        c2.metric("Précision des alertes", f"{precision:.1%}")
        c3.metric("Fausses alarmes", fp)
        c4.metric("Attaques manquées", fn)
        if "attack_cat" in resultat.columns:
            st.markdown("**Catégorie réelle des connexions signalées** (« Normal » = fausses alarmes)")
            st.bar_chart(resultat.loc[resultat["prediction"] == 1, "attack_cat"].value_counts())

with onglets[2]:
    st.markdown(
        "Mesures sur le jeu de test nettoyé (52 644 connexions, seuil 0,5) : "
        "accuracy 0,826 · précision 0,681 · rappel 0,971 · F1-score 0,801."
    )
    st.caption(
        "Limites : UNSW-NB15 date de 2015 et a été généré en laboratoire ; "
        "ces résultats ne garantissent pas les mêmes performances sur un réseau réel."
    )
    for nom, legende in [
        ("matrice_confusion.png", "Matrice de confusion"),
        ("rappel_par_categorie.png", "Rappel par catégorie d'attaque"),
        ("importance_caracteristiques.png", "Caractéristiques les plus importantes"),
    ]:
        chemin = DOSSIER_FIGURES / nom
        if chemin.exists():
            st.image(str(chemin), caption=legende, width=600)