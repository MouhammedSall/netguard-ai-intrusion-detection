"""NetGuard AI - Preparation des donnees et entrainement du modele."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import pandas as pd
from sklearn.preprocessing import OrdinalEncoder

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
MODELS_DIR = DATA_DIR.parent / "models"
RESULTS_DIR = DATA_DIR.parent / "results"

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

def entrainer_modele(X_train, y_train):
    """Entraine un Random Forest : 200 arbres de decision qui votent."""
    modele = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    modele.fit(X_train, y_train)
    return modele


def evaluer_modele(modele, X_test, y_test):
    """Affiche les metriques de classification sur le jeu de test."""
    y_pred = modele.predict(X_test)
    print("Accuracy  :", round(accuracy_score(y_test, y_pred), 4))
    print("Precision :", round(precision_score(y_test, y_pred), 4))
    print("Recall    :", round(recall_score(y_test, y_pred), 4))
    print("F1-score  :", round(f1_score(y_test, y_pred), 4))
    print("Matrice de confusion [[VN, FP], [FN, VP]] :")
    print(confusion_matrix(y_test, y_pred))
    return y_pred

def rappel_par_categorie(test, y_pred):
    """Part des attaques de chaque categorie detectees par le modele."""
    df = test[["attack_cat", "label"]].copy()
    df["prediction"] = y_pred
    attaques = df[df["label"] == 1]
    resultat = attaques.groupby("attack_cat")["prediction"].agg(["mean", "sum", "count"])
    resultat.columns = ["rappel", "detectees", "total"]
    print("Rappel par categorie d'attaque :")
    print(resultat.sort_values("rappel").round(3))
    return resultat


def sauvegarder_modele(modele, encodeur, features):
    """Sauvegarde le modele, l'encodeur et la liste des colonnes avec Joblib."""
    MODELS_DIR.mkdir(exist_ok=True)
    chemin = MODELS_DIR / "netguard_rf.joblib"
    joblib.dump({"modele": modele, "encodeur": encodeur, "features": features},
                chemin, compress=3)
    print("Modele sauvegarde :", chemin, "-", round(chemin.stat().st_size / 1e6, 1), "Mo")

def generer_figures(modele, X_train, y_test, y_pred, rappel):
    """Enregistre trois figures dans results/ pour la presentation."""
    RESULTS_DIR.mkdir(exist_ok=True)

    # 1. Matrice de confusion
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Normal", "Attaque"], yticklabels=["Normal", "Attaque"])
    plt.xlabel("Prediction")
    plt.ylabel("Realite")
    plt.title("Matrice de confusion - Random Forest")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "matrice_confusion.png", dpi=150)
    plt.close()

    # 2. Rappel par categorie d'attaque
    r = rappel.sort_values("rappel")
    plt.figure(figsize=(8, 5))
    plt.barh(r.index, r["rappel"], color="steelblue")
    for i, v in enumerate(r["rappel"]):
        plt.text(v + 0.002, i, f"{v:.3f}", va="center")
    plt.xlim(0.8, 1.02)
    plt.xlabel("Rappel (attention : l'axe commence a 0,8)")
    plt.title("Rappel par categorie d'attaque")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "rappel_par_categorie.png", dpi=150)
    plt.close()

    # 3. Caracteristiques les plus importantes
    imp = pd.Series(modele.feature_importances_, index=X_train.columns).sort_values().tail(15)
    plt.figure(figsize=(8, 6))
    plt.barh(imp.index, imp.values, color="darkorange")
    plt.xlabel("Importance")
    plt.title("15 caracteristiques les plus importantes")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "importance_caracteristiques.png", dpi=150)
    plt.close()
    print("Figures enregistrees dans", RESULTS_DIR)

if __name__ == "__main__":
    train, test, features = charger_et_nettoyer()
    X_train, X_test, y_train, y_test, encodeur = encoder_donnees(train, test, features)
    modele = entrainer_modele(X_train, y_train)
    y_pred = evaluer_modele(modele, X_test, y_test)
    rappel = rappel_par_categorie(test, y_pred)
    sauvegarder_modele(modele, encodeur, features)
    generer_figures(modele, X_train, y_test, y_pred, rappel)