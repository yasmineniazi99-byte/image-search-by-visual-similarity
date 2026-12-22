"""Base d'images : chargement, cache des descripteurs, ajout et vérité terrain."""
import json
import re
from pathlib import Path

from image_processing import charger_image
from similarity import extraire_descripteurs

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
RACINE = Path(__file__).parent
DOSSIER_BASE = RACINE / "dataset"
DOSSIER_REQUETES = RACINE / "queries"
DOSSIER_RESULTATS = RACINE / "results"
FICHIER_VERITE = DOSSIER_RESULTATS / "verite_terrain.json"

# Cache : un fichier non modifié n'est analysé qu'une seule fois
_CACHE = {}


def charger_base(dossier=DOSSIER_BASE, segmentation="otsu"):
    """Retourne (entrées, fichiers ignorés). Le sous-dossier donne la catégorie."""
    dossier = Path(dossier)
    if not dossier.is_dir():
        raise FileNotFoundError(f"Dossier d'images introuvable : {dossier}")
    base, ignores = [], []
    for chemin in sorted(dossier.rglob("*")):
        if chemin.suffix.lower() not in EXTENSIONS:
            continue
        try:
            info = chemin.stat()
            cle = (str(chemin), info.st_mtime_ns, info.st_size, segmentation)
            if cle not in _CACHE:
                _CACHE[cle] = extraire_descripteurs(charger_image(chemin), segmentation)
        except (ValueError, OSError):
            ignores.append(chemin.name)
            continue
        base.append({"id": chemin.relative_to(dossier).as_posix(), "chemin": chemin,
                     "categorie": chemin.parent.name, "descripteurs": _CACHE[cle]})
    return base, ignores


def _nettoyer(texte):
    return re.sub(r"[^\w-]+", "_", texte).strip("_")


def ajouter_image(dossier, categorie, nom_fichier, octets):
    """Ajoute une image vérifiée dans dossier/categorie/ sans rien écraser."""
    charger_image(octets)  # lève ValueError si l'image est corrompue
    categorie = _nettoyer(categorie)
    extension = Path(nom_fichier).suffix.lower()
    if not categorie:
        raise ValueError("Indiquez un nom de catégorie")
    if extension not in EXTENSIONS:
        raise ValueError(f"Format non pris en charge : {extension}")
    cible = Path(dossier) / categorie
    cible.mkdir(parents=True, exist_ok=True)
    racine = _nettoyer(Path(nom_fichier).stem) or "image"
    chemin, n = cible / f"{racine}{extension}", 1
    while chemin.exists():
        chemin, n = cible / f"{racine}_{n}{extension}", n + 1
    chemin.write_bytes(octets)
    return chemin


def charger_verite():
    """Annotations manuelles : {id de requête: [ids des images pertinentes]}."""
    try:
        return json.loads(FICHIER_VERITE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def enregistrer_verite(verite):
    FICHIER_VERITE.parent.mkdir(exist_ok=True)
    FICHIER_VERITE.write_text(json.dumps(verite, indent=2, ensure_ascii=False),
                              encoding="utf-8")


def images_pertinentes(requete, base, verite):
    """Annotation manuelle si elle existe, sinon les images de la même catégorie."""
    if requete["id"] in verite:
        return set(verite[requete["id"]])
    return {e["id"] for e in base if e["categorie"] == requete["categorie"]}
