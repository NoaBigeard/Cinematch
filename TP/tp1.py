import time
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cbook as cbook
from PIL import Image

with cbook.get_sample_data("grace_hopper.jpg") as fichier_image:
    photo = Image.open(fichier_image).convert("L")

image = np.asarray(photo, dtype=float)
hauteur, largeur = image.shape
print("dimensions :", image.shape)
print("intensité min et max :", image.min(), image.max())
print("nombre de pixels :", image.size)
plt.imshow(image, cmap="gray")
plt.title("Image originale, une matrice " + str(hauteur) + " x " + str(largeur))
plt.axis("off")
plt.show()

print("rang de l'image :", np.linalg.matrix_rank(image))
print("rang maximal :", min(hauteur, largeur))

U, valeurs, Vt = np.linalg.svd(image, full_matrices=False)
print("formes de U, valeurs, Vt :", U.shape, valeurs.shape, Vt.shape)
print("les 5 plus grandes :", valeurs[:5].round(1))
print("les 5 plus petites :", valeurs[-5:].round(2))

plt.semilogy(valeurs)
plt.xlabel("indice")
plt.ylabel("valeur singulière (log)")
plt.title("Spectre de l'image")
plt.show()

energie_totale = np.sum(valeurs ** 2)

def part_energie(k):
    return np.sum(valeurs[:k] ** 2) / energie_totale

for k in [1, 10, 50]:
    print(f"énergie portée par les {k} premières : {part_energie(k):.4f}")

def approximation(k):
    return U[:, :k] @ np.diag(valeurs[:k]) @ Vt[:k, :]

valeurs_de_k = [1, 5, 20, 100]
fig, cases = plt.subplots(1, 5, figsize=(15, 3.5))
cases[0].imshow(image, cmap="gray")
cases[0].set_title("original")
for case, k in zip(cases[1:], valeurs_de_k):
    case.imshow(approximation(k), cmap="gray")
    case.set_title(f"rang {k}")
for case in cases:
    case.axis("off")
plt.show()

norme_image = np.linalg.norm(image, "fro")

def erreur_reelle(k):
    difference = image - approximation(k)
    return np.linalg.norm(difference, "fro") / norme_image

def erreur_formule(k):
    return np.sqrt(np.sum(valeurs[k:] ** 2)) / norme_image

print("Vérification d'Eckart-Young")
for k in [1, 5, 10, 20, 50, 100, 200]:
    print(f"k = {k:3d} | reelle = {erreur_reelle(k):.4f} | formule = {erreur_formule(k):.4f}")

def nombres_stockes(k):
    return k * (hauteur + largeur + 1)

print("pixels de l'image :", image.size)
for k in [10, 50, 100, 200, 300]:
    rapport = nombres_stockes(k) / image.size
    print(f"k = {k:3d} | nombres stockés = {nombres_stockes(k):6d} | rapport = {rapport:.2f}")

k_limite = image.size / (hauteur + largeur + 1)
print(f"au-delà de k = {k_limite:.1f}, on stocke plus que l'image")

for objectif in [0.10, 0.05, 0.01]:
    for k in range(len(valeurs)):
        if erreur_formule(k) < objectif:
            rapport = nombres_stockes(k) / image.size
            print(f"erreur sous {objectif:.0%} à partir de k = {k} (rapport de stockage {rapport:.2f})")
            break

k_faux = 20
version_fausse = U[:, :k_faux] @ np.diag(valeurs[:k_faux]) @ Vt.T[:k_faux, :]
erreur_fausse = np.linalg.norm(image - version_fausse, "fro") / norme_image
print(f"erreur avec Vt.T (faux) : {erreur_fausse:.4f}")
print(f"erreur avec Vt (juste)  : {erreur_reelle(k_faux):.4f}")

graine = 1
hasard = np.random.default_rng(graine)
rang_vrai = 4
structure = hasard.normal(size=(300, rang_vrai)) @ hasard.normal(size=(rang_vrai, 200))
perturbation = hasard.normal(scale=0.3, size=(300, 200))
matrice_bruitee = structure + perturbation

for nom, matrice in [("propre", structure), ("bruitée", matrice_bruitee)]:
    spectre = np.linalg.svd(matrice, compute_uv=False)
    print(f"{nom} : rang numpy = {np.linalg.matrix_rank(matrice)}, début du spectre = {spectre[:7].round(2)}")

spectre_bruite = np.linalg.svd(matrice_bruitee, compute_uv=False)
rapports = spectre_bruite[:7] / spectre_bruite[1:8]
print("rapports entre valeurs consécutives :", rapports.round(2))

aleatoire = hasard.normal(size=(300, 200))
spectre_aleatoire = np.linalg.svd(aleatoire, compute_uv=False)
print("matrice de bruit pur, rapport plus grande / plus petite :",
      round(spectre_aleatoire[0] / spectre_aleatoire[-1], 2))

x = np.linspace(0, 1, 300)
y = np.linspace(0, 1, 200)
lisse = np.sin(3 * np.outer(x, y)) + np.outer(x, y)
spectre_lisse = np.linalg.svd(lisse, compute_uv=False)
print("matrice lisse, énergie portée par les 3 premières :",
      round(np.sum(spectre_lisse[:3] ** 2) / np.sum(spectre_lisse ** 2), 6))

def plus_grande_valeur_singuliere(M, nb_iterations=100):
    hasard = np.random.default_rng(0)
    v = hasard.normal(size=M.shape[1])
    v = v / np.linalg.norm(v)
    for _ in range(nb_iterations):
        v = M.T @ (M @ v)
        v = v / np.linalg.norm(v)
    return np.linalg.norm(M @ v)

t0 = time.perf_counter()
np.linalg.svd(image, full_matrices=False)
duree_svd = time.perf_counter() - t0

t0 = time.perf_counter()
sigma_puissance = plus_grande_valeur_singuliere(image)
duree_puissance = time.perf_counter() - t0

print(f"temps SVD complète : {duree_svd * 1000:.0f} ms")
print(f"temps puissance itérée : {duree_puissance * 1000:.0f} ms")
print(f"sigma1 exact = {valeurs[0]:.4f}, sigma1 estimé = {sigma_puissance:.4f}")

for nb in [1, 2, 5, 10, 50]:
    estimation = plus_grande_valeur_singuliere(image, nb)
    ecart = abs(estimation - valeurs[0]) / valeurs[0]
    print(f"{nb:2d} itérations -> écart relatif {ecart:.1e}")

def parametres_pleins(entree, sortie):
    return entree * sortie

def parametres_rang_faible(entree, sortie, rang):
    return rang * (entree + sortie)

for rang in [1, 4, 8, 32, 128]:
    ratio = parametres_rang_faible(768, 768, rang) / parametres_pleins(768, 768)
    print(f"couche 768x768 en rang {rang:3d} : {parametres_rang_faible(768, 768, rang)} paramètres, ratio {ratio:.4f}")