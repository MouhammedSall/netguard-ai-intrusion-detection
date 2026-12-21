"""NetGuard AI - Preparation des donnees et entrainement du modele."""
from pathlib import Path

import pandas as pd
from sklearn.preprocessing import OrdinalEncoder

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


def encoder_donnees(train, test, features):
    """Transforme proto, service et state en nombres (encodage ordinal).

    L'encodeur apprend ses correspondances sur l'entrainement uniquement ;
    les valeurs jamais vues a l'entrainement recoivent -1 dans le test.
    """
    encodeur = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    X_train = train[features].copy()
    X_test = test[features].copy()
    X_train[COLONNES_CATEGORIELLES] = encodeur.fit_transform(X_train[COLONNES_CATEGORIELLES])
    X_test[COLONNES_CATEGORIELLES] = encodeur.transform(X_test[COLONNES_CATEGORIELLES])
    return X_train, X_test, train["label"], test["label"], encodeur


if __name__ == "__main__":
    train, test, features = charger_et_nettoyer()
    X_train, X_test, y_train, y_test, encodeur = encoder_donnees(train, test, features)
    print("X_train :", X_train.shape, "| X_test :", X_test.shape)
    print("Colonnes non numeriques restantes :",
          list(X_train.select_dtypes(exclude="number").columns))
    print("Valeurs inconnues (-1) dans le test :",
          (X_test[COLONNES_CATEGORIELLES] == -1).sum().to_dict())