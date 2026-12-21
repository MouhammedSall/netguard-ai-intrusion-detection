"""NetGuard AI - Chargement du modele et prediction sur de nouvelles donnees."""
from pathlib import Path

import joblib
import pandas as pd

RACINE = Path(__file__).resolve().parent.parent
CHEMIN_MODELE = RACINE / "models" / "netguard_rf.joblib"
CHEMIN_DEMO = RACINE / "data" / "echantillon_demo.csv"

# Meme liste que dans train.py (on evite d'importer train.py ici : il charge
# des bibliotheques de graphiques inutiles pour la prediction).
COLONNES_CATEGORIELLES = ["proto", "service", "state"]


def charger_modele(chemin=CHEMIN_MODELE):
    """Charge le modele, l'encodeur et la liste des colonnes sauvegardes."""
    if not chemin.exists():
        raise FileNotFoundError(
            "Modele introuvable. Lancez d'abord : python src/train.py"
        )
    return joblib.load(chemin)


def preparer(df, artefacts):
    """Garde les bonnes colonnes, dans le bon ordre, et encode le texte."""
    features = artefacts["features"]
    manquantes = [c for c in features if c not in df.columns]
    if manquantes:
        raise ValueError("Colonnes manquantes : " + ", ".join(manquantes))
    X = df[features].copy()
    X[COLONNES_CATEGORIELLES] = artefacts["encodeur"].transform(
        X[COLONNES_CATEGORIELLES]
    )
    return X


def predire(df, artefacts):
    """Ajoute 'prediction' (0 normal, 1 attaque) et 'proba_attaque' au tableau."""
    X = preparer(df, artefacts)
    modele = artefacts["modele"]
    resultat = df.copy()
    resultat["prediction"] = modele.predict(X)
    resultat["proba_attaque"] = modele.predict_proba(X)[:, 1]
    return resultat


if __name__ == "__main__":
    artefacts = charger_modele()
    donnees = pd.read_csv(CHEMIN_DEMO)
    resultat = predire(donnees, artefacts)
    print(resultat[["prediction", "proba_attaque"]].head())
    print("Alertes :", int(resultat["prediction"].sum()), "sur", len(resultat))
    if "label" in resultat.columns:
        print("Accord avec la realite :", round((resultat["prediction"] == resultat["label"]).mean(), 3))