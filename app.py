"""Interface Streamlit. Lancement : streamlit run app.py"""
import time
from datetime import datetime

import cv2
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from color_features import METRIQUES, histogrammes_1d
from database import (DOSSIER_BASE, DOSSIER_REQUETES, EXTENSIONS, ajouter_image,
                      charger_base, charger_verite, enregistrer_verite,
                      images_pertinentes)
from evaluation import enregistrer, evaluer_tout, graphiques
from image_processing import (SEGMENTATIONS, charger_image, dessiner_contour,
                              pretraiter, segmenter)
from similarity import MODES, classer, extraire_descripteurs

MODES_UI = {"Couleur (Color Search)": "couleur", "Forme (Shape Search)": "forme",
            "Combinée (Combined Search)": "combine"}
TYPES = [e.lstrip(".") for e in sorted(EXTENSIONS)]

st.set_page_config(page_title="Recherche d'images", page_icon="🔎", layout="wide")
st.session_state.setdefault("historique", [])


def rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def csv(tableau):
    return tableau.to_csv(index=False).encode("utf-8-sig")


def base_ou_arret(segmentation="otsu"):
    try:
        with st.spinner("Indexation de la base d'images..."):
            base, ignores = charger_base(DOSSIER_BASE, segmentation)
    except FileNotFoundError as erreur:
        st.error(str(erreur))
        st.stop()
    if ignores:
        st.warning(f"{len(ignores)} image(s) illisible(s) ignorée(s) : {', '.join(ignores[:5])}")
    if not base:
        st.error("La base ne contient aucune image lisible.")
        st.stop()
    return base


def page_accueil():
    st.title("🔎 Recherche d'images par similarité visuelle")
    st.write("Cette application retrouve les images qui ressemblent à une image requête, "
             "avec des méthodes classiques de vision par ordinateur (sans deep learning).")
    base = base_ou_arret()
    a, b, c = st.columns(3)
    a.metric("Images dans la base", len(base))
    b.metric("Catégories", len({e["categorie"] for e in base}))
    c.metric("Modes de recherche", len(MODES))
    st.subheader("Fonctionnement")
    st.markdown("1. **Prétraitement** : redimensionnement, gris, flou, seuillage.\n"
                "2. **Descripteurs** : couleur et forme de l'objet.\n"
                "3. **Comparaison** avec chaque image de la base.\n"
                "4. **Classement** de la plus similaire à la moins similaire.")
    st.subheader("Algorithmes")
    g, d = st.columns(2)
    g.markdown("**Couleur**\n\nHistogramme teinte-saturation (HSV), comparé par "
               "Bhattacharyya, corrélation ou khi-deux.")
    d.markdown("**Forme**\n\nMoments de Hu (principal), mesures du contour et "
               "descripteurs de Fourier.")


def page_recherche():
    st.title("Recherche")
    g, d = st.columns(2)
    fichier = g.file_uploader("Image requête", type=TYPES)
    exemples = sorted(p for p in DOSSIER_REQUETES.rglob("*") if p.suffix.lower() in EXTENSIONS)
    exemple = d.selectbox("... ou un exemple", [None] + exemples,
                          format_func=lambda p: "-" if p is None else p.name)
    if fichier is not None:
        octets, nom = fichier.getvalue(), fichier.name
    elif exemple is not None:
        octets, nom = exemple.read_bytes(), exemple.name
    else:
        st.info("Chargez une image ou choisissez un exemple.")
        return
    try:
        img = charger_image(octets)
    except ValueError as erreur:
        st.error(str(erreur))
        return
    st.image(rgb(img), caption=nom, width=220)

    a, b, c = st.columns(3)
    mode = MODES_UI[a.radio("Mode", list(MODES_UI), index=2)]
    top = b.selectbox("Nombre de résultats", [5, 10, 20])
    metrique = b.selectbox("Métrique de couleur", METRIQUES, disabled=mode == "forme")
    poids = c.slider("Poids de la couleur (%)", 0, 100, 60, 5, disabled=mode != "combine")
    c.caption(f"Couleur {poids} % + forme {100 - poids} % = 100 %")
    segmentation = c.selectbox("Segmentation", SEGMENTATIONS,
                               help="Otsu est recommandé. Canny sert à comparer.")

    if st.button("Rechercher", type="primary"):
        base = base_ou_arret(segmentation)
        with st.spinner("Recherche en cours..."):
            debut = time.perf_counter()
            requete = extraire_descripteurs(img, segmentation)
            resultats = classer(requete, base, mode, top, poids / 100, metrique)
            duree = 1000 * (time.perf_counter() - debut)
        if segmenter(img, segmentation)[0] is None:
            st.warning("Aucune forme détectée : le score de forme est nul.")
        lignes = [{"rang": i, "image": e["id"], "categorie": e["categorie"],
                   "score_final": round(s[mode], 4), "score_couleur": round(s["couleur"], 4),
                   "score_forme": round(s["forme"], 4), "chemin": str(e["chemin"])}
                  for i, (s, e) in enumerate(resultats, 1)]
        st.session_state["recherche"] = {"octets": octets, "nom": nom, "lignes": lignes,
                                         "segmentation": segmentation, "mode": mode,
                                         "duree": duree}
        st.session_state["historique"].append({
            "heure": datetime.now().strftime("%H:%M:%S"), "requete": nom, "mode": mode,
            "metrique": metrique, "poids_couleur": poids, "top": top,
            "premier_resultat": lignes[0]["image"], "score": lignes[0]["score_final"],
            "temps_ms": round(duree, 1)})

    recherche = st.session_state.get("recherche")
    if recherche and recherche["nom"] == nom and recherche["octets"] == octets:
        st.subheader("Images les plus similaires")
        st.caption(f"Recherche effectuée en {recherche['duree']:.0f} ms (mode {recherche['mode']})")
        colonnes = st.columns(5)
        for i, r in enumerate(recherche["lignes"]):
            with colonnes[i % 5]:
                st.image(rgb(charger_image(r["chemin"])), width="stretch")
                st.markdown(f"**{r['rang']}. {r['categorie']}**")
                st.caption(f"Final {r['score_final']:.3f} · couleur {r['score_couleur']:.2f} "
                           f"· forme {r['score_forme']:.2f}")
        tableau = pd.DataFrame(recherche["lignes"]).drop(columns="chemin")
        st.download_button("Télécharger les résultats (CSV)", csv(tableau),
                           "resultats.csv", "text/csv")


def page_analyse():
    st.title("Analyse de la dernière recherche")
    recherche = st.session_state.get("recherche")
    if not recherche:
        st.info("Lancez d'abord une recherche.")
        return
    img = charger_image(recherche["octets"])
    masque, contour = segmenter(img, recherche["segmentation"])

    st.subheader("Étapes du prétraitement")
    etapes = pretraiter(img)
    images = [("Originale", rgb(img)), ("Niveaux de gris", etapes["gris"]),
              ("Flou gaussien", etapes["flou"]), ("Seuillage d'Otsu", etapes["seuil"]),
              ("Contours de Canny", etapes["canny"]),
              ("Contour retenu", rgb(dessiner_contour(img, contour)))]
    for colonne, (titre, image) in zip(st.columns(len(images)), images):
        colonne.image(image, caption=titre, width="stretch")

    st.subheader("Histogramme de couleurs de l'objet")
    teinte, saturation = histogrammes_1d(img, masque)
    figure, (a, b) = plt.subplots(1, 2, figsize=(10, 3))
    a.bar(range(180), teinte, width=1, color=plt.cm.hsv([i / 180 for i in range(180)]))
    a.set_title("Teinte (H)")
    b.bar(range(256), saturation, width=1, color="gray")
    b.set_title("Saturation (S)")
    figure.tight_layout()
    st.pyplot(figure)
    plt.close(figure)

    st.subheader("Contours détectés sur les résultats")
    colonnes = st.columns(5)
    for i, r in enumerate(recherche["lignes"]):
        image = charger_image(r["chemin"])
        _, c = segmenter(image, recherche["segmentation"])
        colonnes[i % 5].image(rgb(dessiner_contour(image, c)), width="stretch",
                              caption=f"{r['rang']}. {r['categorie']}")


def annotation():
    """Définition manuelle des images pertinentes (vérité terrain)."""
    base = base_ou_arret()
    requetes, _ = charger_base(DOSSIER_REQUETES)
    if not requetes:
        st.info("Ajoutez des images requêtes depuis la page « Base d'images ».")
        return
    par_id = {e["id"]: e for e in requetes}
    q = par_id[st.selectbox("Requête à annoter", list(par_id))]
    verite = charger_verite()
    pertinents = images_pertinentes(q, base, verite)
    # Candidats : images déjà pertinentes + 20 premiers résultats de chaque mode
    candidats = {e["id"]: e for e in base if e["id"] in pertinents}
    for mode in MODES:
        for _, e in classer(q["descripteurs"], base, mode, 20):
            candidats.setdefault(e["id"], e)
    st.image(rgb(charger_image(q["chemin"])), width=160)
    st.caption("Cochée = pertinente. Par défaut : même catégorie que la requête.")
    with st.form(f"annotation-{q['id']}"):
        choix = []
        colonnes = st.columns(8)
        for i, (identifiant, e) in enumerate(sorted(candidats.items())):
            with colonnes[i % 8]:
                st.image(rgb(charger_image(e["chemin"])), width="stretch")
                if st.checkbox(e["categorie"], identifiant in pertinents,
                               key=f"{q['id']}|{identifiant}"):
                    choix.append(identifiant)
        if st.form_submit_button("Enregistrer l'annotation"):
            verite[q["id"]] = choix
            enregistrer_verite(verite)
            st.success(f"{len(choix)} image(s) pertinente(s) enregistrée(s).")


def page_evaluation():
    st.title("Évaluation des performances")
    st.markdown("**Vérité terrain** : une image est pertinente si elle est de la même "
                "catégorie (dossier) que la requête, sauf annotation manuelle. "
                "**Precision@k** = images pertinentes parmi les k premières, divisées par k.")
    with st.expander("Annoter manuellement les images pertinentes"):
        if st.toggle("Afficher l'outil d'annotation"):
            annotation()
    if st.button("Lancer l'évaluation", type="primary"):
        try:
            with st.spinner("Évaluation en cours (moins d'une minute en général)..."):
                st.session_state["evaluation"] = evaluer_tout()
                enregistrer(st.session_state["evaluation"])
        except (ValueError, FileNotFoundError) as erreur:
            st.error(str(erreur))
    tables = st.session_state.get("evaluation")
    if not tables:
        return
    n_base, n_requetes, n_manuelles = tables["nombre"]
    st.caption(f"{n_base} images, {n_requetes} requêtes, dont {n_manuelles} annotée(s) à la main")
    figure = graphiques(tables)
    st.pyplot(figure)
    plt.close(figure)
    for titre, cle in [("Les trois modes", "modes"), ("Métriques de couleur", "metriques"),
                       ("Requêtes assombries", "luminosite"),
                       ("Segmentation Otsu ou Canny", "segmentation")]:
        st.subheader(titre)
        st.dataframe(tables[cle])
        st.download_button(f"CSV - {titre}", tables[cle].to_csv().encode("utf-8-sig"),
                           f"evaluation_{cle}.csv", "text/csv", key=f"csv-{cle}")
    st.info("Limites : requêtes et base montrent des fruits sur fond blanc sous un "
            "éclairage constant. Les scores seront plus faibles sur des photos ordinaires.")


def page_base():
    st.title("Base d'images")
    base = base_ou_arret()
    comptes = pd.Series([e["categorie"] for e in base]).value_counts().sort_index()
    st.bar_chart(comptes)
    st.subheader("Ajouter des images")
    with st.form("ajout", clear_on_submit=True):
        destination = st.radio("Destination", ["Base de recherche", "Requêtes d'évaluation"])
        categorie = st.text_input("Catégorie (ex. kiwi)")
        fichiers = st.file_uploader("Images", type=TYPES, accept_multiple_files=True)
        envoye = st.form_submit_button("Ajouter")
    if envoye:
        dossier = DOSSIER_BASE if destination == "Base de recherche" else DOSSIER_REQUETES
        ajoutees = 0
        for f in fichiers:
            try:
                ajouter_image(dossier, categorie, f.name, f.getvalue())
                ajoutees += 1
            except (ValueError, OSError) as erreur:
                st.error(f"{f.name} : {erreur}")
        if ajoutees:
            st.session_state.pop("evaluation", None)
            st.success(f"{ajoutees} image(s) ajoutée(s). Les descripteurs seront calculés "
                       "à la prochaine recherche.")


def page_historique():
    st.title("Historique des recherches")
    historique = st.session_state["historique"]
    if not historique:
        st.info("Aucune recherche dans cette session.")
        return
    tableau = pd.DataFrame(historique)
    st.dataframe(tableau, hide_index=True)
    st.download_button("Télécharger l'historique (CSV)", csv(tableau),
                       "historique.csv", "text/csv")


PAGES = {"Accueil": page_accueil, "Recherche": page_recherche, "Analyse": page_analyse,
         "Évaluation": page_evaluation, "Base d'images": page_base,
         "Historique": page_historique}
PAGES[st.sidebar.radio("Navigation", list(PAGES))]()
