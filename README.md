# CineMatch : recommandation de films par SVD

Projet personnel du module de modélisation mathématique.

## Problématique

Dans quelle mesure la décomposition en valeurs singulières permet-elle de prédire les préférences des utilisateurs et de produire des recommandations pertinentes à partir d'une matrice de notes incomplète ?

## Principe

La matrice (utilisateurs × films) contient les notes de MovieLens 100K. Les notes manquantes sont remplacées par zéro après centrage par la moyenne de chaque utilisateur. On calcule ensuite une décomposition en valeurs singulières et on conserve les `k` plus grandes valeurs :

`A_k = U_k S_k V_k^T`

La moyenne de l'utilisateur est rajoutée à la reconstruction pour obtenir la note estimée. Les notes de test ne sont pas utilisées pour calculer la SVD.

## Lancer le projet

Depuis la racine du dépôt :

```bash
python -m pip install -r projet/requirements.txt
python projet/telecharger_donnees.py
python projet/experiences.py
streamlit run projet/app.py
```

Si le téléchargement automatique des données échoue, ouvre l'URL suivante dans ton navigateur pour télécharger l'archive ZIP :

https://files.grouplens.org/datasets/movielens/ml-100k.zip

Décompresse l'archive, puis place le dossier `ml-100k` dans `projet/data/`. Vérifie que le fichier `projet/data/ml-100k/u.data` existe. Ces données sont ignorées par Git et ne doivent pas être ajoutées au dépôt.

Les tableaux (CSV) et les graphiques (PNG) des expériences sont écrits dans `projet/resultats/`.

## Organisation du dépôt

- `TP/` : solutions des travaux pratiques
- `projet/` : projet CineMatch et ses données
- `projet/resultats/` : résultats tabulaires et graphiques des expériences

### Organisation du code du projet

- `projet/donnees.py` : chargement de MovieLens, séparation entraînement/test, construction de la matrice
- `projet/svd.py` : modèle SVD tronquée et énergie conservée
- `projet/baselines.py` : prédictions par moyennes
- `projet/outils.py` : RMSE et moyennes ignorant les valeurs manquantes
- `projet/experiences.py` : exécution des cinq expériences
- `projet/app.py` : application Streamlit (catalogue, notation, recommandations, statistiques, analyse SVD)

## Expériences

1. Influence du rang (`k = 2, 5, 10, 20, 50`)
2. Erreur quadratique moyenne (RMSE) sur des notes de test
3. Énergie conservée par les valeurs singulières
4. Influence de la quantité de données d'entraînement (20 %, 50 %, 80 %)
5. Comparaison avec des références (moyenne globale, par utilisateur et par film)

## Résultats et interprétation

La RMSE mesure l'écart entre les notes prédites et réelles, sur une échelle de 1 à 5 ; plus elle est faible, meilleure est la prédiction.

### Rang et qualité des prédictions

| Rang `k` | RMSE entraînement | RMSE test |
|---:|---:|---:|
| 2 | 0,972 | 0,994 |
| 5 | 0,946 | 0,988 |
| 10 | 0,910 | **0,984** |
| 20 | 0,855 | 0,989 |
| 50 | 0,729 | 1,002 |

La RMSE d'entraînement diminue avec le rang, car le modèle dispose de plus de composantes pour reconstruire les données. Sur les données de test, le meilleur résultat est obtenu avec `k = 10`. Au-delà, l'erreur remonte : augmenter le rang améliore l'ajustement à l'entraînement, mais pas la capacité à généraliser. Dans cette expérience, `k = 10` offre le meilleur compromis parmi les rangs testés.

### Énergie conservée

| Rang `k` | Énergie cumulée |
|---:|---:|
| 2 | 7,27 % |
| 5 | 10,95 % |
| 10 | 15,51 % |
| 20 | 22,51 % |
| 50 | 38,09 % |

L'énergie augmente avec le nombre de composantes conservées, mais même les 50 premières n'en représentent qu'environ 38 %. L'énergie résumée par les valeurs singulières renseigne sur la reconstruction de la matrice centrée ; elle ne suffit pas à elle seule à choisir le rang qui prédit le mieux les notes inconnues. Ici, la RMSE de test sert aussi à faire ce choix.

### Quantité de données d'entraînement

| Part des notes | Meilleur rang observé | RMSE test |
|---:|---:|---:|
| 20 % | 5 | 1,050 |
| 50 % | 10 | 1,010 |
| 80 % | 10 | **0,984** |

La performance s'améliore globalement quand davantage de notes sont disponibles. Pour 20 % des notes, les résultats des rangs testés sont très proches (environ 1,050) ; avec 50 % puis 80 %, la meilleure RMSE descend à environ 1,010 puis 0,984. Les rangs élevés ne sont pas systématiquement meilleurs, surtout avec peu de données.

### Comparaison aux méthodes de référence

| Méthode | RMSE test |
|---|---:|
| Moyenne globale | 1,126 |
| Moyenne par utilisateur | 1,039 |
| Moyenne par film | 1,030 |
| SVD (`k = 10`) | **0,984** |

La SVD obtient ici une RMSE plus faible que les trois méthodes de référence. Elle améliore notamment la prédiction par rapport à la moyenne par film (environ 0,047 point de RMSE). Ce résultat montre l'intérêt des relations latentes capturées par la SVD sur ce jeu de test, sans garantir les mêmes performances sur une autre séparation des données.

## Limites

- L'évaluation repose sur une seule séparation aléatoire entraînement/test. Les résultats peuvent varier avec une autre graine ; une validation croisée ou plusieurs séparations permettraient de mieux mesurer cette variabilité.
- Les données manquantes sont remplacées par zéro après centrage : la SVD traite donc une matrice complète, et non directement le problème d'optimisation sur les seules notes observées. Cette approximation peut influencer les facteurs appris.
- Les recommandations reposent sur les notes prédites et les préférences présentes dans MovieLens. Le modèle ne traite pas explicitement les nouveaux utilisateurs ou films (problème de démarrage à froid), ni les informations de contenu des films.
- Les résultats portent sur la RMSE, qui mesure l'erreur numérique des notes, mais pas directement la pertinence ou la diversité des listes de recommandations.
- La SVD complète peut devenir coûteuse en temps et en mémoire sur des matrices nettement plus grandes.

## Usage de l'IA

Un assistant IA m'a aidé à réaliser une partie du projet et à corriger certains bugs que j'ai rencontrés. J'ai ensuite retouché les propositions et vérifié les résultats présentés en les comparant aux fichiers CSV produits par les expériences. Il m'a également aidé à organiser et rédiger ce README.
