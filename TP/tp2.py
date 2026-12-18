import unicodedata
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
import scipy

pages = ["accueil", "cours", "tp", "exos", "biblio", "contact", "plan"]
liens = [
    ("accueil", "cours"), ("accueil", "tp"), ("accueil", "plan"),
    ("cours", "tp"), ("cours", "exos"),
    ("tp", "exos"), ("tp", "accueil"),
    ("exos", "tp"),
    ("biblio", "cours"), ("biblio", "accueil"),
    ("contact", "accueil"),
    ("plan", "accueil"), ("plan", "cours"), ("plan", "tp"),
    ("plan", "biblio"), ("plan", "contact"),
]

numero = {nom: i for i, nom in enumerate(pages)}
nb_pages = len(pages)


def construire_adjacence(liste_liens):
    matrice = np.zeros((nb_pages, nb_pages))
    for source, cible in liste_liens:
        matrice[numero[source], numero[cible]] = 1
    return matrice


def normaliser_lignes(matrice):
    sommes = matrice.sum(axis=1, keepdims=True)
    return np.divide(matrice, sommes, out=np.zeros_like(matrice), where=sommes > 0)


adjacence = construire_adjacence(liens)
print("liens sortants :", adjacence.sum(axis=1).astype(int))
print("liens entrants :", adjacence.sum(axis=0).astype(int))

transition = normaliser_lignes(adjacence)
print("chaque ligne somme à 1 :", np.allclose(transition.sum(axis=1), 1))
print("depuis accueil :", transition[numero["accueil"]].round(3))
print("sommes par colonne :", transition.sum(axis=0).round(3))


def position_apres(debut, nb_pas, matrice):
    return debut @ np.linalg.matrix_power(matrice, nb_pas)


depart_contact = np.zeros(nb_pages)
depart_contact[numero["contact"]] = 1.0
depart_uniforme = np.ones(nb_pages) / nb_pages

for nb_pas in [1, 2, 5, 10, 30]:
    print(f"après {nb_pas:2d} pas :", position_apres(depart_contact, nb_pas, transition).round(4))

depuis_contact = position_apres(depart_contact, 30, transition)
depuis_uniforme = position_apres(depart_uniforme, 30, transition)
print("depuis contact  :", depuis_contact.round(4))
print("depuis uniforme :", depuis_uniforme.round(4))
print(f"écart maximal : {np.abs(depuis_contact - depuis_uniforme).max():.2e}")

valeurs_propres, vecteurs_propres = np.linalg.eig(transition.T)
indice_un = np.argmin(np.abs(valeurs_propres - 1))
stationnaire = np.real(vecteurs_propres[:, indice_un])
stationnaire = stationnaire / stationnaire.sum()
print("distribution stationnaire (vecteur propre) :", stationnaire.round(4))
print(f"écart avec la marche à 30 pas : {np.abs(stationnaire - depuis_uniforme).max():.2e}")

adjacence_puits = adjacence.copy()
adjacence_puits[numero["contact"]] = 0
transition_puits = normaliser_lignes(adjacence_puits)

for nb_pas in [0, 1, 5, 10, 30, 100]:
    masse = position_apres(depart_uniforme, nb_pas, transition_puits).sum()
    print(f"après {nb_pas:3d} pas : masse = {masse:.6f}")


def pagerank(matrice, amortissement=0.85, max_iterations=200, tolerance=1e-12):
    taille = matrice.shape[0]
    rang = np.ones(taille) / taille
    for etape in range(max_iterations):
        nouveau = amortissement * (rang @ matrice) + (1 - amortissement) / taille
        if np.abs(nouveau - rang).max() < tolerance:
            return nouveau, etape + 1
        rang = nouveau
    return rang, max_iterations


def afficher_classement(rang):
    classement = sorted(zip(pages, rang), key=lambda paire: -paire[1])
    for nom, score in classement:
        print(f"  {nom:8s} {score:.4f}")


rangs, nb_iterations = pagerank(transition)
print(f"convergence en {nb_iterations} itérations, somme = {rangs.sum():.10f}")
afficher_classement(rangs)

for nom in ["accueil", "tp"]:
    citants = [source for source, cible in liens if cible == nom]
    print(f"{nom:8s} rang {rangs[numero[nom]]:.4f}  cité par {citants}")
print("liens sortants de exos :", [cible for source, cible in liens if source == "exos"])

for amortissement in [0.5, 0.85, 0.99]:
    rang_d, nb_it = pagerank(transition, amortissement)
    contraste = rang_d.max() - rang_d.min()
    print(f"amortissement {amortissement:4.2f} : {nb_it:3d} itérations, écart {contraste:.4f}")

transition_colonnes = adjacence / adjacence.sum(axis=0, keepdims=True)
rangs_faux, _ = pagerank(transition_colonnes)
print("lignes stochastiques :", np.allclose(transition_colonnes.sum(axis=1), 1))
print("somme du résultat    :", round(float(rangs_faux.sum()), 4))
print("classement correct :", [pages[i] for i in np.argsort(-rangs)])
print("classement faux    :", [pages[i] for i in np.argsort(-rangs_faux)])

graphe = nx.DiGraph()
graphe.add_nodes_from(pages)
graphe.add_edges_from(liens)
reference = nx.pagerank(graphe, alpha=0.85, tol=1e-12)
ecart = max(abs(reference[nom] - rangs[numero[nom]]) for nom in pages)
print(f"écart maximal avec networkx : {ecart:.2e}")

liens_modifies = liens + [("contact", "tp")]
transition_modifiee = normaliser_lignes(construire_adjacence(liens_modifies))
rangs_modifies, _ = pagerank(transition_modifiee)
print("rang de tp avant :", round(rangs[numero["tp"]], 4))
print("rang de tp après avoir ajouté contact -> tp :", round(rangs_modifies[numero["tp"]], 4))
print("classement après modification :", [pages[i] for i in np.argsort(-rangs_modifies)])

texte_brut = """Maitre Corbeau, sur un arbre perche, tenait en son bec un fromage.
Maitre Renard, par l'odeur alleche, lui tint a peu pres ce langage :
He ! bonjour, Monsieur du Corbeau. Que vous etes joli ! que vous me semblez beau !
Sans mentir, si votre ramage se rapporte a votre plumage,
vous etes le Phenix des hotes de ces bois. A ces mots le Corbeau ne se sent pas de joie ;
et pour montrer sa belle voix, il ouvre un large bec, laisse tomber sa proie.
Le Renard s'en saisit, et dit : Mon bon Monsieur, apprenez que tout flatteur
vit aux depens de celui qui l'ecoute : cette lecon vaut bien un fromage, sans doute.
Le Corbeau, honteux et confus, jura, mais un peu tard, qu'on ne l'y prendrait plus.
La Cigale, ayant chante tout l'ete, se trouva fort depourvue quand la bise fut venue :
pas un seul petit morceau de mouche ou de vermisseau.
Elle alla crier famine chez la Fourmi sa voisine,
la priant de lui preter quelque grain pour subsister jusqu'a la saison nouvelle.
Je vous paierai, lui dit-elle, avant l'aout, foi d'animal, interet et principal.
La Fourmi n'est pas preteuse : c'est la son moindre defaut.
Que faisiez-vous au temps chaud ? dit-elle a cette emprunteuse.
Nuit et jour a tout venant je chantais, ne vous deplaise.
Vous chantiez ? j'en suis fort aise. Eh bien ! dansez maintenant."""


def nettoyer_texte(texte):
    minuscules = unicodedata.normalize("NFD", texte.lower())
    sans_accents = "".join(c for c in minuscules if unicodedata.category(c) != "Mn")
    resultat = ""
    for c in sans_accents:
        if c.isalpha() and c.isascii():
            resultat += c
        else:
            resultat += " "
    return resultat


texte = " ".join(nettoyer_texte(texte_brut).split())
lettres = sorted(set(texte))
indice = {c: i for i, c in enumerate(lettres)}
nb_lettres = len(lettres)
print("longueur du texte :", len(texte))
print("alphabet :", nb_lettres, "symboles :", repr("".join(lettres)))

comptage = np.zeros((nb_lettres, nb_lettres))
for lettre, suivante in zip(texte, texte[1:]):
    comptage[indice[lettre], indice[suivante]] += 1

print("transitions observées :", int(comptage.sum()))
print("cases non nulles :", int((comptage > 0).sum()), "sur", comptage.size)

modele = normaliser_lignes(comptage)

plt.figure(figsize=(6, 5))
plt.imshow(modele, cmap="viridis")
plt.xticks(range(nb_lettres), lettres, fontsize=7)
plt.yticks(range(nb_lettres), lettres, fontsize=7)
plt.title("modele[a, b] = probabilité que b suive a")
plt.colorbar()
plt.show()


def meilleurs_successeurs(lettre, combien=3):
    ligne = modele[indice[lettre]]
    meilleurs = np.argsort(-ligne)[:combien]
    return ", ".join(f"{lettres[i]!r} {ligne[i]:.2f}" for i in meilleurs)


for lettre in ["q", "u", " ", "e"]:
    print(f"après {lettre!r} : {meilleurs_successeurs(lettre)}")


def generer_texte(longueur=120, temperature=1.0, graine=0, premiere=" "):
    hasard = np.random.default_rng(graine)
    resultat = [premiere]
    for _ in range(longueur - 1):
        ligne = modele[indice[resultat[-1]]]
        if ligne.sum() == 0:
            resultat.append(" ")
            continue
        poids = ligne ** (1 / temperature)
        probabilites = poids / poids.sum()
        choix = hasard.choice(nb_lettres, p=probabilites)
        resultat.append(lettres[choix])
    return "".join(resultat)


print(repr(generer_texte()))
for temperature in [0.3, 1.0, 3.0]:
    print(f"temperature {temperature} : {generer_texte(temperature=temperature)!r}")

for graine in [1, 2, 3]:
    print(f"graine {graine} : {generer_texte(longueur=60, graine=graine)!r}")


def entropie(probabilites):
    non_nulles = probabilites[probabilites > 0]
    return -np.sum(non_nulles * np.log2(non_nulles))


totaux = comptage.sum(axis=1)
frequences = totaux / totaux.sum()

entropie_uniforme = np.log2(nb_lettres)
entropie_frequences = entropie(frequences)
entropie_bigrammes = sum(frequences[i] * entropie(modele[i]) for i in range(nb_lettres))

print(f"uniforme   : {entropie_uniforme:.4f} bits par caractère")
print(f"fréquences : {entropie_frequences:.4f} bits par caractère")
print(f"bigrammes  : {entropie_bigrammes:.4f} bits par caractère")
print(f"gain des bigrammes sur les fréquences : {entropie_frequences - entropie_bigrammes:.4f} bits")

print(f"perplexité uniforme   : {2 ** entropie_uniforme:.2f}")
print(f"perplexité fréquences : {2 ** entropie_frequences:.2f}")
print(f"perplexité bigrammes  : {2 ** entropie_bigrammes:.2f}")