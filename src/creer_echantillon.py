"""Cree un petit echantillon de demonstration a partir du jeu de test nettoye."""
from train import DATA_DIR, charger_et_nettoyer


def creer_echantillon(n=500):
    _, test, _ = charger_et_nettoyer()
    echantillon = test.sample(n=n, random_state=42)
    chemin = DATA_DIR / "echantillon_demo.csv"
    echantillon.to_csv(chemin, index=False)
    print("Echantillon cree :", chemin)
    print(echantillon.shape, echantillon["label"].value_counts().to_dict())


if __name__ == "__main__":
    creer_echantillon()