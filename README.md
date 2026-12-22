# Recherche d'images par similarité visuelle (Image Search by Visual Similarity)

## Présentation
Application qui retrouve, dans une base d'images, les plus ressemblantes à une image
requête, à partir de la couleur et de la forme. Aucun deep learning.

## Objectifs
- Extraire des descripteurs classiques de couleur et de forme.
- Comparer les images et les classer par similarité.
- Mesurer et comparer les performances des méthodes.

## Technologies
Python, OpenCV, NumPy, Matplotlib, pandas, Streamlit.

## Architecture
    app.py               interface Streamlit (6 pages)
    image_processing.py  chargement, prétraitement, Otsu, Canny
    color_features.py    histogramme HSV et métriques
    shape_features.py    moments de Hu, mesures du contour, Fourier
    similarity.py        scores et classement
    database.py          base d'images, cache, ajout, vérité terrain
    evaluation.py        Precision@5, Precision@10, temps, graphiques
    dataset/             images de la base (un dossier par catégorie)
    queries/             images requêtes (un dossier par catégorie)
    results/             tableaux CSV, graphiques, annotations

## Algorithmes

### Prétraitement
Redimensionnement (256 px au maximum), niveaux de gris, flou gaussien 5x5, seuillage
d'Otsu, fermeture morphologique, plus grand contour. Canny (seuils 50 et 150) est affiché
dans l'analyse et peut remplacer Otsu pour comparaison.

### Recherche par couleur
Histogramme 30 x 32 (teinte, saturation) des pixels de l'objet, normalisé à une somme de 1.
La luminosité (V) est ignorée.

### Recherche par forme
Score = 0,5 x Hu + 0,25 x mesures + 0,25 x Fourier.
- Hu : 4 premiers moments en échelle logarithmique (insensibles à la position, à la taille
  et à la rotation). Similarité 1 / (1 + écart moyen).
- Mesures : circularité, solidité, remplissage, allongement.
- Fourier : amplitudes des basses fréquences du contour.

### Recherche combinée
Score final = poids_couleur x score_couleur + poids_forme x score_forme,
avec poids_couleur + poids_forme = 100 %.

### Métriques de comparaison (toutes ramenées entre 0 et 1, 1 = identique)
| Métrique      | Valeur brute                 | Conversion  |
|---------------|------------------------------|-------------|
| Bhattacharyya | distance d de 0 à 1          | 1 - d       |
| Corrélation   | coefficient r de -1 à 1      | max(0, r)   |
| Khi-deux      | distance symétrique de 0 à 4 | 1 - d / 4   |

## Installation (Python 3.10 ou plus récent)
    python -m venv .venv
    .venv\Scripts\activate          (Windows)
    source .venv/bin/activate       (Linux, macOS)
    pip install -r requirements.txt

## Lancement
    streamlit run app.py
    python evaluation.py            (évaluation en ligne de commande)

## Guide d'utilisation
1. **Accueil** : présentation.
2. **Recherche** : charger une image ou choisir un exemple, régler le mode, le nombre de
   résultats, la métrique et les poids, puis « Rechercher ». Export CSV possible.
3. **Analyse** : prétraitement, histogrammes et contours de la dernière recherche.
4. **Évaluation** : annotation manuelle, précision, temps, graphiques, export CSV.
5. **Base d'images** : ajouter des images à la base ou aux requêtes.
6. **Historique** : recherches de la session (il est effacé à la fermeture de la page).

## Méthode d'évaluation
Precision@k = nombre d'images pertinentes parmi les k premières, divisé par k.
Une image est pertinente si elle est de la même catégorie que la requête, sauf si une
annotation manuelle existe (results/verite_terrain.json). Le temps moyen couvre
l'extraction, la comparaison et le tri, sans l'indexation de la base.

## Source des images
Sous-ensemble de Fruits-360 (Mihai Oltean), licence CC BY-SA 4.0
(dataset/LICENSE_Fruits-360.txt) : https://github.com/fruits-360/fruits-360-100x100
La même licence s'applique aux images de queries/.
