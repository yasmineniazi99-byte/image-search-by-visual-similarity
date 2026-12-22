"""Chargement et prétraitement des images."""
import cv2
import numpy as np

TAILLE_MAX = 256
SEGMENTATIONS = ("otsu", "canny")


def charger_image(source):
    """Charge une image (chemin ou octets). Lève ValueError si elle est invalide."""
    if isinstance(source, (bytes, bytearray)):
        donnees = np.frombuffer(source, dtype=np.uint8)
    else:
        # np.fromfile gère les chemins avec accents (cv2.imread échoue sous Windows)
        donnees = np.fromfile(str(source), dtype=np.uint8)
    img = cv2.imdecode(donnees, cv2.IMREAD_COLOR) if donnees.size else None
    if img is None:
        raise ValueError("Fichier image illisible ou format non pris en charge")
    return redimensionner(img)


def redimensionner(img, taille_max=TAILLE_MAX):
    """Réduit les grandes images en conservant les proportions."""
    echelle = taille_max / max(img.shape[:2])
    if echelle >= 1:
        return img
    h, l = img.shape[:2]
    taille = (max(1, round(l * echelle)), max(1, round(h * echelle)))
    return cv2.resize(img, taille, interpolation=cv2.INTER_AREA)


def pretraiter(img):
    """Étapes intermédiaires : gris, flou, seuillage d'Otsu et contours de Canny."""
    gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    flou = cv2.GaussianBlur(gris, (5, 5), 0)  # réduction du bruit
    _, seuil = cv2.threshold(flou, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # L'objet doit être blanc : on inverse si le bord (le fond) est blanc
    bord = np.concatenate([seuil[0], seuil[-1], seuil[:, 0], seuil[:, -1]])
    if bord.mean() > 127:
        seuil = cv2.bitwise_not(seuil)
    canny = cv2.Canny(flou, 50, 150)
    return {"gris": gris, "flou": flou, "seuil": seuil, "canny": canny}


def segmenter(img, methode="otsu"):
    """Retourne (masque, contour principal), ou (None, None) si aucun objet.

    'otsu' : région obtenue par seuillage (méthode par défaut).
    'canny' : contour extérieur des arêtes, après fermeture des trous.
    """
    if methode not in SEGMENTATIONS:
        raise ValueError(f"Segmentation inconnue : {methode}")
    etapes = pretraiter(img)
    taille_noyau = 5 if methode == "otsu" else 7
    noyau = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (taille_noyau, taille_noyau))
    source = etapes["seuil" if methode == "otsu" else "canny"]
    binaire = cv2.morphologyEx(source, cv2.MORPH_CLOSE, noyau)
    contours, _ = cv2.findContours(binaire, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, None
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < 0.01 * binaire.size:
        return None, None
    masque = np.zeros_like(binaire)
    cv2.drawContours(masque, [contour], -1, 255, thickness=cv2.FILLED)
    return masque, contour


def dessiner_contour(img, contour):
    """Copie de l'image avec le contour principal tracé en vert."""
    copie = img.copy()
    if contour is not None:
        cv2.drawContours(copie, [contour], -1, (0, 255, 0), 2)
    return copie
