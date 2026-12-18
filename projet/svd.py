import numpy as np
from outils import moyennes


class ModeleSVD:
    def entrainer(self, A):
        self.moyenne_globale = np.nanmean(A)
        self.moyenne_users = moyennes(A, 1, self.moyenne_globale)
        centree = A - self.moyenne_users[:, None]
        centree = np.where(np.isnan(centree), 0, centree)
        self.U, self.s, self.Vt = np.linalg.svd(centree, full_matrices=False)
        return self

    def predire(self, k):
        reconstruction = (self.U[:, :k] * self.s[:k]) @ self.Vt[:k]
        prediction = reconstruction + self.moyenne_users[:, None]
        return np.clip(prediction, 1, 5)

    def energie(self):
        carres = self.s ** 2
        return np.cumsum(carres) / np.sum(carres)
