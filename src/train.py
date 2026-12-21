"""NetGuard AI - Preparation des donnees et entrainement du modele."""
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# ATTENTION : les noms des fichiers UNSW-NB15 sont inverses par rapport a la
# publication d'origine. Le fichier "testing-set" contient 175 341 lignes
# (entrainement officiel) et "training-set" en contient 82 332 (test officiel).
FICHIER_ENTRAINEMENT = DATA_DIR / "UNSW_NB15_testing-set.csv"
FICHIER_TEST = DATA_DIR / "UNSW_NB15_training-set.csv"

COLONNES_EXCLUES = ["id", "label", "attack_cat"]
COLONNES_CATEGORIELLES = ["proto", "service", "state"]


def charger_et_nettoyer():
    """Charge les deux fichiers et applique le nettoyage decide :
    - suppression des doublons (entrainement et test) ;
    - suppression des conflits d'etiquettes (entrainement) ;
    - retrait du test des lignes deja vues a l'entrainement (fuite de donnees).
    """
    train = pd.read_csv(FICHIER_ENTRAINEMENT)
    test = pd.read_csv(FICHIER_TEST)
    features = [c for c in train.columns if c not in COLONNES_EXCLUES]

    # Connexions deja vues a l'entrainement (avant nettoyage)
    vues = train[features].drop_duplicates()

    # Entrainement : retirer les conflits puis les doublons
    conflit = train.groupby(features, sort=False)["label"].transform("nunique") > 1
    train = train[~conflit].drop_duplicates(subset=features)

    # Test : retirer les doublons puis les lignes deja vues
    test = test.drop_duplicates(subset=features)
    test = test.merge(vues, on=features, how="left", indicator=True)
    test = test[test["_merge"] == "left_only"].drop(columns="_merge")

    return train.reset_index(drop=True), test.reset_index(drop=True), features


if __name__ == "__main__":
    train, test, features = charger_et_nettoyer()
    print("Entrainement :", train.shape, train["label"].value_counts().to_dict())
    print("Test         :", test.shape, test["label"].value_counts().to_dict())
    print("Nombre de caracteristiques :", len(features))
    