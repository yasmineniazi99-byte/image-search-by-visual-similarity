"""Descripteur de couleur : histogramme teinte/saturation."""
import cv2

# La luminosité (V) est ignorée pour mieux résister aux changements d'éclairage
BINS = [30, 32]  # teinte, saturation
PLAGES = [0, 180, 0, 256]


def extraire_couleur(img, masque=None):
    """Histogramme H-S des pixels de l'objet, normalisé (somme = 1)."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], masque, BINS, PLAGES)
    return cv2.normalize(hist, None, 1, 0, cv2.NORM_L1)


METRIQUES = ("bhattacharyya", "correlation", "khi2")


def similarite_couleur(h1, h2, metrique="bhattacharyya"):
    """Similarité entre 0 et 1, où 1 = mêmes couleurs, quelle que soit la métrique.

    bhattacharyya : distance d entre 0 et 1        -> 1 - d
    correlation   : coefficient r entre -1 et 1    -> max(0, r)
    khi2          : distance symétrique entre 0 et 4 -> 1 - d / 4
    """
    if metrique == "bhattacharyya":
        s = 1.0 - cv2.compareHist(h1, h2, cv2.HISTCMP_BHATTACHARYYA)
    elif metrique == "correlation":
        s = cv2.compareHist(h1, h2, cv2.HISTCMP_CORREL)
    elif metrique == "khi2":
        s = 1.0 - cv2.compareHist(h1, h2, cv2.HISTCMP_CHISQR_ALT) / 4.0
    else:
        raise ValueError(f"Métrique inconnue : {metrique}")
    return float(min(1.0, max(0.0, s)))


def histogrammes_1d(img, masque=None):
    """Histogrammes de teinte et de saturation, pour l'affichage."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    teinte = cv2.calcHist([hsv], [0], masque, [180], [0, 180]).ravel()
    saturation = cv2.calcHist([hsv], [1], masque, [256], [0, 256]).ravel()
    return teinte / max(1.0, teinte.sum()), saturation / max(1.0, saturation.sum())
