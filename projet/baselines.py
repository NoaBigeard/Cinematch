import numpy as np
from outils import moyennes


def moyenne_globale(A):
    return np.full(A.shape, np.nanmean(A))


def moyenne_users(A):
    m = moyennes(A, 1, np.nanmean(A))
    return np.repeat(m[:, None], A.shape[1], axis=1)


def moyenne_films(A):
    m = moyennes(A, 0, np.nanmean(A))
    return np.repeat(m[None, :], A.shape[0], axis=0)
