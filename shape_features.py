"""Descripteurs de forme : moments de Hu, mesures et Fourier."""
import cv2
import numpy as np

# Poids dans le score de forme : Hu est le descripteur principal
POIDS_HU, POIDS_MESURES, POIDS_FOURIER = 0.5, 0.25, 0.25

# En dessous de ce seuil, un moment de Hu n'est que du bruit de pixels
PLANCHER_HU = 1e-6


def moments_hu(contour):
    """4 premiers moments de Hu en échelle logarithmique."""
    hu = cv2.HuMoments(cv2.moments(contour)).flatten()[:4]
    return -np.log10(np.maximum(np.abs(hu), PLANCHER_HU))


def mesures_contour(contour):
    """Circularité, solidité, remplissage et allongement (entre 0 et 1)."""
    aire = cv2.contourArea(contour)
    perimetre = cv2.arcLength(contour, True)
    enveloppe = cv2.contourArea(cv2.convexHull(contour))
    largeur, hauteur = cv2.minAreaRect(contour)[1]
    if min(aire, perimetre, enveloppe, largeur, hauteur) <= 0:
        return None
    return np.array([
        min(1.0, 4 * np.pi * aire / perimetre ** 2),
        min(1.0, aire / enveloppe),
        min(1.0, aire / (largeur * hauteur)),
        min(largeur, hauteur) / max(largeur, hauteur),
    ])


def descripteur_fourier(contour, n_points=128, n_freq=10):
    """Amplitudes des basses fréquences du contour.

    Invariant à la position (terme 0 ignoré), à la taille (division par la
    fréquence principale), à la rotation et au point de départ (amplitudes).
    """
    points = contour[:, 0, :].astype(float)
    points = np.vstack([points, points[:1]])  # ferme le contour
    z = points[:, 0] + 1j * points[:, 1]
    longueur = np.r_[0, np.cumsum(np.abs(np.diff(z)))]
    # Points régulièrement espacés le long du contour
    t = np.linspace(0, longueur[-1], n_points, endpoint=False)
    z = np.interp(t, longueur, z.real) + 1j * np.interp(t, longueur, z.imag)
    amplitudes = np.abs(np.fft.fft(z))
    principale = max(amplitudes[1], amplitudes[-1])  # dépend du sens de parcours
    return np.r_[amplitudes[2:2 + n_freq], amplitudes[-n_freq:]] / principale


def extraire_forme(contour):
    """Retourne {'hu', 'mesures', 'fourier'} ou None si la forme est inexploitable."""
    if contour is None:
        return None
    mesures = mesures_contour(contour)
    if mesures is None:
        return None
    return {"hu": moments_hu(contour), "mesures": mesures,
            "fourier": descripteur_fourier(contour)}


def similarite_hu(a, b):
    return float(1.0 / (1.0 + np.mean(np.abs(a["hu"] - b["hu"]))))


def similarite_mesures(a, b):
    return float(max(0.0, 1.0 - 2 * np.mean(np.abs(a["mesures"] - b["mesures"]))))


def similarite_fourier(a, b):
    return float(1.0 / (1.0 + 5 * np.linalg.norm(a["fourier"] - b["fourier"])))


def similarite_forme(a, b):
    """Moyenne pondérée des trois similarités, entre 0 et 1."""
    if a is None or b is None:
        return 0.0
    return (POIDS_HU * similarite_hu(a, b) + POIDS_MESURES * similarite_mesures(a, b)
            + POIDS_FOURIER * similarite_fourier(a, b))
