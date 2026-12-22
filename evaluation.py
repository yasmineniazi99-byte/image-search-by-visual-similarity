"""Évaluation : précision@5, précision@10 et temps moyen de recherche.

Lancement en ligne de commande : python evaluation.py
"""
import time

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from color_features import METRIQUES
from database import (DOSSIER_BASE, DOSSIER_REQUETES, DOSSIER_RESULTATS, charger_base,
                      charger_verite, images_pertinentes)
from image_processing import charger_image
from similarity import MODES, extraire_descripteurs, score

NOMS = {"couleur": "Couleur", "forme": "Forme", "combine": "Combinée"}


def evaluer_mode(base, requetes, verite, mode, poids_couleur=0.6,
                 metrique="bhattacharyya", segmentation="otsu", luminosite=1.0):
    """Moyennes sur les requêtes. Le temps couvre extraction + comparaison + tri."""
    p5, p10, temps = [], [], []
    for q in requetes:
        img = charger_image(q["chemin"])
        if luminosite != 1.0:
            img = cv2.convertScaleAbs(img, alpha=luminosite)
        debut = time.perf_counter()
        d = extraire_descripteurs(img, segmentation, mode)
        classement = sorted(base, key=lambda e: score(d, e["descripteurs"], mode,
                                                      poids_couleur, metrique),
                            reverse=True)
        temps.append(time.perf_counter() - debut)
        pertinents = images_pertinentes(q, base, verite)
        trouves = [e["id"] in pertinents for e in classement[:10]]
        p5.append(sum(trouves[:5]) / 5)
        p10.append(sum(trouves) / 10)
    return {"P@5 (%)": 100 * np.mean(p5), "P@10 (%)": 100 * np.mean(p10),
            "Temps (ms)": 1000 * np.mean(temps)}


def evaluer_tout(dossier_base=DOSSIER_BASE, dossier_requetes=DOSSIER_REQUETES,
                 poids_couleur=0.6, metrique="bhattacharyya"):
    """Retourne les tableaux : modes, métriques, luminosité et segmentation."""
    verite = charger_verite()
    requetes, _ = charger_base(dossier_requetes)
    bases = {s: charger_base(dossier_base, s)[0] for s in ("otsu", "canny")}
    base = bases["otsu"]
    if not base or not requetes:
        raise ValueError("La base et le dossier des requêtes doivent contenir des images")
    commun = dict(poids_couleur=poids_couleur, metrique=metrique)

    def tableau(lignes):
        return pd.DataFrame(lignes).set_index("Méthode").round(1)

    return {
        "modes": tableau([{"Méthode": NOMS[m], **evaluer_mode(base, requetes, verite, m, **commun)}
                          for m in MODES]),
        "metriques": tableau([
            {"Méthode": f"{NOMS[m]} - {met}",
             **evaluer_mode(base, requetes, verite, m, poids_couleur, met)}
            for m in ("couleur", "combine") for met in METRIQUES]),
        "luminosite": tableau([
            {"Méthode": f"{NOMS[m]} (60 %)",
             **evaluer_mode(base, requetes, verite, m, luminosite=0.6, **commun)}
            for m in MODES]),
        "segmentation": tableau([
            {"Méthode": f"Forme - {s}",
             **evaluer_mode(bases[s], requetes, verite, "forme", segmentation=s)}
            for s in bases]),
        "nombre": (len(base), len(requetes), sum(q["id"] in verite for q in requetes)),
    }


def graphiques(tables):
    """Figures Matplotlib : précision et temps des trois modes."""
    modes = tables["modes"]
    figure, (a, b) = plt.subplots(1, 2, figsize=(10, 3.8))
    modes[["P@5 (%)", "P@10 (%)"]].plot.bar(ax=a, rot=0, ylim=(0, 110), xlabel="")
    a.set_title("Précision par mode (%)")
    a.legend(loc="lower right")
    for barres in a.containers:
        a.bar_label(barres, fmt="%.0f", fontsize=8)
    modes["Temps (ms)"].plot.bar(ax=b, rot=0, color="gray", xlabel="")
    b.set_title("Temps moyen d'une recherche (ms)")
    figure.tight_layout()
    return figure


def enregistrer(tables):
    DOSSIER_RESULTATS.mkdir(exist_ok=True)
    for nom, valeur in tables.items():
        if nom != "nombre":
            valeur.to_csv(DOSSIER_RESULTATS / f"evaluation_{nom}.csv", encoding="utf-8-sig")
    figure = graphiques(tables)
    figure.savefig(DOSSIER_RESULTATS / "performances.png", dpi=130)
    plt.close(figure)


if __name__ == "__main__":
    resultats = evaluer_tout()
    n_base, n_requetes, n_manuelles = resultats["nombre"]
    print(f"{n_base} images, {n_requetes} requêtes dont {n_manuelles} annotées à la main")
    for nom in ("modes", "metriques", "luminosite", "segmentation"):
        print(f"\n== {nom}\n{resultats[nom]}")
    enregistrer(resultats)
    print(f"\nRésultats enregistrés dans {DOSSIER_RESULTATS}")
