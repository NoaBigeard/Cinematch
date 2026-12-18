import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from donnees import charger_notes, separer, construire_matrice
from svd import ModeleSVD
from baselines import moyenne_globale, moyenne_users, moyenne_films
from outils import rmse

DOSSIER = os.path.join(os.path.dirname(__file__), "resultats")
RANGS = [2, 5, 10, 20, 50]
PARTS = [0.2, 0.5, 0.8]

os.makedirs(DOSSIER, exist_ok=True)

notes = charger_notes()
n_users = notes["user"].max() + 1
n_films = notes["film"].max() + 1
entrainement, test = separer(notes, 0.2)


def evaluer_rangs(train):
    A = construire_matrice(train, n_users, n_films)
    modele = ModeleSVD().entrainer(A)
    lignes = []
    for k in RANGS:
        prediction = modele.predire(k)
        lignes.append({"k": k, "rmse_train": rmse(prediction, train), "rmse_test": rmse(prediction, test)})
    return pd.DataFrame(lignes), modele


def experience_rang():
    tableau, modele = evaluer_rangs(entrainement)
    tableau.to_csv(os.path.join(DOSSIER, "exp1_rang.csv"), index=False)
    plt.figure()
    plt.plot(tableau["k"], tableau["rmse_train"], marker="o", label="entraînement")
    plt.plot(tableau["k"], tableau["rmse_test"], marker="o", label="test")
    plt.xlabel("rang k")
    plt.ylabel("RMSE")
    plt.legend()
    plt.title("Influence du rang")
    plt.savefig(os.path.join(DOSSIER, "exp1_rang.png"))
    plt.close()
    return tableau, modele


def experience_energie(modele):
    energie = modele.energie()
    lignes = [{"k": k, "energie": energie[k - 1]} for k in RANGS]
    tableau = pd.DataFrame(lignes)
    tableau.to_csv(os.path.join(DOSSIER, "exp3_energie.csv"), index=False)
    plt.figure()
    plt.plot(range(1, len(energie) + 1), energie)
    plt.xlabel("nombre de valeurs singulières conservées")
    plt.ylabel("énergie conservée")
    plt.title("Énergie cumulée")
    plt.savefig(os.path.join(DOSSIER, "exp3_energie.png"))
    plt.close()
    return tableau


def experience_quantite():
    lignes = []
    for part in PARTS:
        sous_ensemble = entrainement.sample(frac=part / 0.8, random_state=0)
        tableau, _ = evaluer_rangs(sous_ensemble)
        tableau["part_entrainement"] = part
        lignes.append(tableau)
    resultat = pd.concat(lignes)
    resultat.to_csv(os.path.join(DOSSIER, "exp4_quantite.csv"), index=False)
    plt.figure()
    for part in PARTS:
        sel = resultat[resultat["part_entrainement"] == part]
        plt.plot(sel["k"], sel["rmse_test"], marker="o", label=f"{int(part * 100)} %")
    plt.xlabel("rang k")
    plt.ylabel("RMSE test")
    plt.legend()
    plt.title("Quantité de données d'entraînement")
    plt.savefig(os.path.join(DOSSIER, "exp4_quantite.png"))
    plt.close()
    return resultat


def experience_reference(tableau_rang):
    A = construire_matrice(entrainement, n_users, n_films)
    lignes = [
        {"methode": "moyenne globale", "rmse_test": rmse(moyenne_globale(A), test)},
        {"methode": "moyenne par utilisateur", "rmse_test": rmse(moyenne_users(A), test)},
        {"methode": "moyenne par film", "rmse_test": rmse(moyenne_films(A), test)},
    ]
    meilleur = tableau_rang.loc[tableau_rang["rmse_test"].idxmin()]
    lignes.append({"methode": f"SVD (k={int(meilleur['k'])})", "rmse_test": meilleur["rmse_test"]})
    tableau = pd.DataFrame(lignes)
    tableau.to_csv(os.path.join(DOSSIER, "exp5_reference.csv"), index=False)
    return tableau


if __name__ == "__main__":
    tableau_rang, modele = experience_rang()
    print("Expérience 1 et 2 : rang et RMSE")
    print(tableau_rang.to_string(index=False))
    print("\nExpérience 3 : énergie conservée")
    print(experience_energie(modele).to_string(index=False))
    print("\nExpérience 4 : quantité de données")
    print(experience_quantite().to_string(index=False))
    print("\nExpérience 5 : méthodes de référence")
    print(experience_reference(tableau_rang).to_string(index=False))
