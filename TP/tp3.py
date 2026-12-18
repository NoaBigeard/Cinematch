import math
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize


def fonction(x):
    return math.exp(math.sin(x))


def derivee_vraie(x):
    return math.cos(x) * math.exp(math.sin(x))


point_x = 1.5
vraie_valeur = derivee_vraie(point_x)
print("dérivée exacte :", vraie_valeur)


def diff_avant(h):
    return (fonction(point_x + h) - fonction(point_x)) / h


def diff_centree(h):
    return (fonction(point_x + h) - fonction(point_x - h)) / (2 * h)


def erreur_relative(approximation):
    return abs(approximation - vraie_valeur) / abs(vraie_valeur)


for k in range(1, 17):
    h = 10.0 ** (-k)
    print(f"h=1e-{k:02d} : avant {erreur_relative(diff_avant(h)):.3e}"
          f"   centrée {erreur_relative(diff_centree(h)):.3e}")

epsilon = np.finfo(float).eps


def meilleur_pas(formule, exposant_min, exposant_max):
    meilleur_h = None
    meilleure_erreur = float("inf")
    for exposant in np.arange(exposant_min, exposant_max, 0.05):
        h = 10.0 ** (-exposant)
        erreur = erreur_relative(formule(h))
        if erreur < meilleure_erreur:
            meilleure_erreur = erreur
            meilleur_h = h
    return meilleur_h, meilleure_erreur


h_avant, erreur_avant = meilleur_pas(diff_avant, 6.0, 11.0)
h_centree, erreur_centree = meilleur_pas(diff_centree, 3.0, 9.0)
print(f"avant   : h = {h_avant:.3e}, erreur {erreur_avant:.3e}, sqrt(eps) = {math.sqrt(epsilon):.3e}")
print(f"centrée : h = {h_centree:.3e}, erreur {erreur_centree:.3e}, eps^(1/3) = {epsilon ** (1 / 3):.3e}")


class NombreDual:
    def __init__(self, valeur, derivee=0.0):
        self.valeur = valeur
        self.derivee = derivee

    def en_dual(autre):
        if isinstance(autre, NombreDual):
            return autre
        return NombreDual(autre)

    def __add__(self, autre):
        autre = NombreDual.en_dual(autre)
        return NombreDual(self.valeur + autre.valeur, self.derivee + autre.derivee)

    __radd__ = __add__

    def __sub__(self, autre):
        autre = NombreDual.en_dual(autre)
        return NombreDual(self.valeur - autre.valeur, self.derivee - autre.derivee)

    def __rsub__(self, autre):
        return NombreDual.en_dual(autre) - self

    def __mul__(self, autre):
        autre = NombreDual.en_dual(autre)
        return NombreDual(self.valeur * autre.valeur,
                          self.derivee * autre.valeur + self.valeur * autre.derivee)

    __rmul__ = __mul__

    def __truediv__(self, autre):
        autre = NombreDual.en_dual(autre)
        nouvelle_valeur = self.valeur / autre.valeur
        nouvelle_derivee = (self.derivee * autre.valeur - self.valeur * autre.derivee) / autre.valeur ** 2
        return NombreDual(nouvelle_valeur, nouvelle_derivee)

    def __rtruediv__(self, autre):
        return NombreDual.en_dual(autre) / self

    def __pow__(self, n):
        return NombreDual(self.valeur ** n, n * self.valeur ** (n - 1) * self.derivee)

    def __repr__(self):
        return f"{self.valeur} + {self.derivee}·ε"


def sin_dual(u):
    return NombreDual(math.sin(u.valeur), math.cos(u.valeur) * u.derivee)


def exp_dual(u):
    return NombreDual(math.exp(u.valeur), math.exp(u.valeur) * u.derivee)


print(NombreDual(3.0, 1.0) * NombreDual(5.0, 1.0))


def fonction_duale(x):
    return exp_dual(sin_dual(x))


sortie = fonction_duale(NombreDual(point_x, 1.0))
print("valeur  :", sortie.valeur)
print("dérivée :", sortie.derivee)
print("exacte  :", vraie_valeur)
print("écart absolu :", abs(sortie.derivee - vraie_valeur))
print("identiques bit à bit :", sortie.derivee == vraie_valeur)
print(f"meilleure différence centrée : {erreur_centree:.3e}")

quotient = sin_dual(NombreDual(2.0, 1.0)) / NombreDual(2.0, 1.0)
derivee_quotient = math.cos(2.0) / 2.0 - math.sin(2.0) / 2.0 ** 2
print("dual      :", quotient.valeur, quotient.derivee)
print("analytique:", math.sin(2.0) / 2.0, derivee_quotient)
print("écart sur la dérivée :", abs(quotient.derivee - derivee_quotient))

cube = NombreDual(2.0, 1.0) ** 3
print("dérivée de x^3 en 2 (attendu 12) :", cube.derivee)
inverse = 1 / NombreDual(4.0, 1.0)
print("dérivée de 1/x en 4 (attendu -0.0625) :", inverse.derivee)


def gradient(fct, point):
    point = np.asarray(point, dtype=float)
    resultat = np.zeros_like(point)
    for i in range(point.size):
        variables = []
        for j in range(point.size):
            if i == j:
                variables.append(NombreDual(point[j], 1.0))
            else:
                variables.append(NombreDual(point[j], 0.0))
        resultat[i] = fct(variables).derivee
    return resultat


def rosenbrock(v):
    x, y = v[0], v[1]
    return (1 - x) ** 2 + 100 * (y - x * x) ** 2


def gradient_main(v):
    x, y = v
    return np.array([-2 * (1 - x) - 400 * x * (y - x * x), 200 * (y - x * x)])


depart_ros = np.array([-1.2, 1.0])
print("automatique :", gradient(rosenbrock, depart_ros))
print("à la main   :", gradient_main(depart_ros))
print("écart       :", np.abs(gradient(rosenbrock, depart_ros) - gradient_main(depart_ros)))


def somme_carres_trois(v):
    return v[0] ** 2 + 2 * v[1] ** 2 + 3 * v[2] ** 2


print("gradient en (1, 1, 1), attendu [2, 4, 6] :", gradient(somme_carres_trois, [1.0, 1.0, 1.0]))


def descente(fct, depart, pas, nb_iterations):
    point = np.array(depart, dtype=float)
    chemin = [point.copy()]
    for _ in range(nb_iterations):
        point = point - pas * gradient(fct, point)
        chemin.append(point.copy())
    return np.array(chemin)


for pas in [1e-4, 1e-3, 2e-3, 3e-3]:
    arrivee = descente(rosenbrock, depart_ros, pas, 5000)[-1]
    print(f"pas = {pas:g} : f = {rosenbrock(arrivee):.6f}, point {arrivee.round(4)}")

bfgs = minimize(rosenbrock, depart_ros, jac=lambda v: gradient(rosenbrock, v), method="BFGS")
print(f"BFGS : {bfgs.nit} itérations, {bfgs.nfev} évaluations")
print(f"point final {bfgs.x}, f = {bfgs.fun:.3e}")

with np.errstate(over="ignore", invalid="ignore"):
    point = np.array([-1.2, 1.0])
    for numero in range(1, 7):
        point = point - 0.01 * gradient_main(point)
        print(f"itération {numero} : f = {rosenbrock(point):.3e}")

point = np.array([1.0, 1.0])
for _ in range(2000):
    point = point - 0.01 * point
print("sur (x²+y²)/2, le même pas donne ||x|| =", f"{np.linalg.norm(point):.1e}")


def descente_quadratique(c, pas, nb_iterations=200):
    point = np.array([1.0, 1.0])
    for _ in range(nb_iterations):
        point = point - pas * np.array([point[0], c * point[1]])
    return np.linalg.norm(point)


for c in [1.0, 30.0]:
    L = max(1.0, c)
    print(f"c = {c:g}, L = {L:g}, seuil 2/L = {2 / L:.6f}")
    for fraction in [0.5, 1.0, 1.9, 2.0, 2.05]:
        print(f"  η = {fraction:.2f}/L : ||x|| = {descente_quadratique(c, fraction / L):.3e}")

for fraction in [1.9, 2.0, 2.05]:
    facteur = 1 - fraction
    print(f"η = {fraction}/L : facteur {facteur:+.2f}, après 200 itérations : {abs(facteur) ** 200:.3e}")

print("  κ |    ||x|| final | facteur raide | facteur mou")
for c in [1.0, 10.0, 19.0, 30.0, 100.0]:
    pas = 1.9 / max(1.0, c)
    print(f"{c:4.0f} | {descente_quadratique(c, pas):.4e} | {1 - pas * c:+.4f} | {1 - pas:+.4f}")


def regime_etabli(eta, depart=0.37, nb_transitoire=20000, nb_gardes=200):
    x = depart
    for _ in range(nb_transitoire):
        x = (1 - eta) * x + eta * x * x
        if not np.isfinite(x) or abs(x) > 1e8:
            return None
    valeurs = []
    for _ in range(nb_gardes):
        x = (1 - eta) * x + eta * x * x
        valeurs.append(x)
    return np.array(valeurs)


def nombre_de_valeurs(eta, depart=0.37):
    valeurs = regime_etabli(eta, depart)
    if valeurs is None:
        return None
    return len(np.unique(np.round(valeurs, 8)))


for eta in [1.9, 2.01, 2.1, 2.44, 2.45, 2.55, 2.57, 2.8, 3.0, 3.0001]:
    nombre = nombre_de_valeurs(eta)
    if nombre is None:
        print(f"η = {eta:6.4f} : diverge")
    else:
        print(f"η = {eta:6.4f} : {nombre:3d} valeur(s) distincte(s)")

liste_eta = np.linspace(1.5, 3.0, 600)
x_tab = np.full(liste_eta.shape, 0.37)
for _ in range(1500):
    x_tab = (1 - liste_eta) * x_tab + liste_eta * x_tab * x_tab
    x_tab = np.where(np.abs(x_tab) > 1e3, np.nan, x_tab)

points_eta = []
points_x = []
for _ in range(80):
    x_tab = (1 - liste_eta) * x_tab + liste_eta * x_tab * x_tab
    x_tab = np.where(np.abs(x_tab) > 1e3, np.nan, x_tab)
    points_eta.append(liste_eta.copy())
    points_x.append(x_tab.copy())

plt.figure(figsize=(9, 5))
plt.plot(np.concatenate(points_eta), np.concatenate(points_x), ",k", alpha=0.5)
plt.xlabel("pas η")
plt.ylabel("valeurs visitées en régime établi")
plt.title("Diagramme de bifurcation de la descente sur x²/2 - x³/3")
plt.show()

for eta in [1.99, 2.0, 2.01, 2.449, 2.45, 2.56, 2.569, 2.57, 3.0, 3.0001]:
    nombre = nombre_de_valeurs(eta)
    if nombre is None:
        print(f"η = {eta:6.4f} : diverge")
    else:
        print(f"η = {eta:6.4f} : {nombre:3d} valeurs")

for eta in [1.5, 2.3, 2.8]:
    r = eta + 1
    A = -(eta + 1) / eta
    u = 0.37
    x = A * u + 1.0
    ecart_max = 0.0
    for _ in range(50):
        u = r * u * (1 - u)
        x = (1 - eta) * x + eta * x * x
        ecart_max = max(ecart_max, abs(x - (A * u + 1.0)))
    print(f"η = {eta} (r = {r:.1f}) : écart maximal {ecart_max:.3e}")

for depart in [0.4, 0.37, 0.1, 0.3]:
    print(f"η = 2.5, départ {depart} : {nombre_de_valeurs(2.5, depart)} valeur(s) distincte(s)")