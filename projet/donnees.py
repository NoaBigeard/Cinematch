import os
import numpy as np
import pandas as pd

DOSSIER = os.path.join(os.path.dirname(__file__), "data", "ml-100k")


def charger_notes():
    chemin = os.path.join(DOSSIER, "u.data")
    notes = pd.read_csv(chemin, sep="\t", names=["user", "film", "note", "date"])
    notes["user"] = notes["user"] - 1
    notes["film"] = notes["film"] - 1
    return notes[["user", "film", "note"]]


def charger_titres():
    chemin = os.path.join(DOSSIER, "u.item")
    films = pd.read_csv(chemin, sep="|", encoding="latin-1", header=None, usecols=[1])
    return films[1].tolist()


def separer(notes, part_test=0.2, graine=0):
    melange = notes.sample(frac=1, random_state=graine)
    n_test = int(len(melange) * part_test)
    test = melange.iloc[:n_test]
    entrainement = melange.iloc[n_test:]
    return entrainement, test


def construire_matrice(notes, n_users, n_films):
    A = np.full((n_users, n_films), np.nan)
    A[notes["user"].values, notes["film"].values] = notes["note"].values
    return A
