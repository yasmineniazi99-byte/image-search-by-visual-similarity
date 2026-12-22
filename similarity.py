"""Extraction des descripteurs, scores et classement."""
from color_features import extraire_couleur, similarite_couleur
from image_processing import segmenter
from shape_features import extraire_forme, similarite_forme

MODES = ("couleur", "forme", "combine")


def extraire_descripteurs(img, segmentation="otsu", mode="combine"):
    """Ne calcule que les descripteurs utiles au mode (pour un temps mesuré juste)."""
    masque, contour = segmenter(img, segmentation)
    return {
        "couleur": extraire_couleur(img, masque) if mode != "forme" else None,
        "forme": extraire_forme(contour) if mode != "couleur" else None,
    }


def score(a, b, mode="combine", poids_couleur=0.6, metrique="bhattacharyya"):
    """Similarité selon le mode (1 = identique)."""
    if mode == "couleur":
        return similarite_couleur(a["couleur"], b["couleur"], metrique)
    if mode == "forme":
        return similarite_forme(a["forme"], b["forme"])
    if mode != "combine":
        raise ValueError(f"Mode inconnu : {mode}")
    # Les deux poids font toujours 100 % : poids_forme = 1 - poids_couleur
    return (poids_couleur * score(a, b, "couleur", metrique=metrique)
            + (1 - poids_couleur) * score(a, b, "forme"))


def scores(a, b, poids_couleur=0.6, metrique="bhattacharyya"):
    """Les trois similarités : couleur, forme et combinée."""
    couleur = score(a, b, "couleur", metrique=metrique)
    forme = score(a, b, "forme")
    return {"couleur": couleur, "forme": forme,
            "combine": poids_couleur * couleur + (1 - poids_couleur) * forme}


def classer(requete, base, mode="combine", top=5, poids_couleur=0.6,
            metrique="bhattacharyya"):
    """Les `top` entrées de la base les plus proches, avec leurs trois scores."""
    if mode not in MODES:
        raise ValueError(f"Mode inconnu : {mode}")
    resultats = [(scores(requete, e["descripteurs"], poids_couleur, metrique), e)
                 for e in base]
    resultats.sort(key=lambda r: r[0][mode], reverse=True)
    return resultats[:top]
