import numpy as np


def moyennes(A, axe, defaut):
    somme = np.nansum(A, axis=axe)
    nombre = (~np.isnan(A)).sum(axis=axe)
    return np.where(nombre > 0, somme / np.maximum(nombre, 1), defaut)


def rmse(prediction, notes):
    estimees = prediction[notes["user"].values, notes["film"].values]
    return np.sqrt(np.mean((estimees - notes["note"].values) ** 2))
