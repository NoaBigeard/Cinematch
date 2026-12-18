import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from donnees import charger_notes, charger_titres, separer, construire_matrice
from svd import ModeleSVD
from outils import rmse

st.set_page_config(page_title="CineMatch", page_icon="🎬", layout="wide")

K_RECOMMANDATION = 10


@st.cache_data
def charger():
    notes = charger_notes()
    titres = charger_titres()
    stats = notes.groupby("film")["note"].agg(["count", "mean"])
    stats = stats.reindex(range(len(titres)))
    catalogue = pd.DataFrame({"titre": titres, "nb_notes": stats["count"].fillna(0).astype(int), "moyenne": stats["mean"].round(2)})
    return notes, catalogue


@st.cache_data
def recommander(mes_notes, nombre):
    notes, catalogue = charger()
    A = construire_matrice(notes, notes["user"].max() + 1, len(catalogue))
    ligne = np.full((1, A.shape[1]), np.nan)
    for film, note in mes_notes:
        ligne[0, film] = note
    A = np.vstack([A, ligne])
    prediction = ModeleSVD().entrainer(A).predire(K_RECOMMANDATION)[-1]
    resultat = catalogue.copy()
    resultat["note_estimee"] = prediction.round(2)
    deja_notes = [film for film, _ in mes_notes]
    resultat = resultat.drop(index=deja_notes)
    resultat = resultat[resultat["nb_notes"] >= 20]
    return resultat.sort_values("note_estimee", ascending=False).head(nombre)


@st.cache_data
def analyser(rangs, part_test):
    notes, catalogue = charger()
    train, test = separer(notes, part_test)
    A = construire_matrice(train, notes["user"].max() + 1, len(catalogue))
    modele = ModeleSVD().entrainer(A)
    lignes = []
    for k in rangs:
        prediction = modele.predire(k)
        lignes.append({"k": k, "rmse_train": rmse(prediction, train), "rmse_test": rmse(prediction, test), "energie": modele.energie()[k - 1]})
    return pd.DataFrame(lignes)


if "mes_notes" not in st.session_state:
    st.session_state.mes_notes = {}

notes, catalogue = charger()

st.title("🎬 CineMatch")
st.caption("Explore le catalogue, note tes films et découvre tes recommandations.")
page = st.segmented_control(
    "Navigation",
    ["Catalogue", "Notation", "Recommandations", "Statistiques", "Analyse SVD"],
    default="Catalogue",
    label_visibility="collapsed",
    width="stretch",
)
st.divider()

if page == "Catalogue":
    recherche = st.text_input("Rechercher un film")
    affichage = catalogue[catalogue["titre"].str.contains(recherche, case=False, regex=False)]
    st.dataframe(affichage, use_container_width=True)

elif page == "Notation":
    film = st.selectbox("Film", catalogue.index, format_func=lambda i: catalogue.loc[i, "titre"])
    note = st.slider("Ta note (par demi-point)", 1.0, 5.0, 3.0, step=0.5, format="plain")
    if st.button("Enregistrer la note"):
        st.session_state.mes_notes[film] = note
    if st.button("Effacer toutes mes notes"):
        st.session_state.mes_notes = {}
    if st.session_state.mes_notes:
        st.subheader(f"Mes notes ({len(st.session_state.mes_notes)})")
        colonnes = st.columns(2)
        for position, (film, note) in enumerate(st.session_state.mes_notes.items()):
            with colonnes[position % 2]:
                with st.container(border=True):
                    st.write(catalogue.loc[film, "titre"])
                    note_entiere = int(note)
                    demi_etoile = note % 1 != 0
                    etoiles = "★" * note_entiere + ("½" if demi_etoile else "") + "☆" * (5 - note_entiere - int(demi_etoile))
                    st.markdown(f"**{note:g}/5** · {etoiles}")
                    if st.button("Supprimer", key=f"supprimer_note_{film}"):
                        del st.session_state.mes_notes[film]
                        st.rerun()

elif page == "Recommandations":
    if len(st.session_state.mes_notes) < 5:
        st.warning("Note au moins 5 films dans la page Notation.")
    else:
        nombre = st.slider("Nombre de recommandations", 5, 20, 10)
        st.caption("Rang k fixé à 10 : meilleure RMSE test parmi les rangs évalués (environ 0,984).")
        mes_notes = tuple(sorted(st.session_state.mes_notes.items()))
        st.dataframe(recommander(mes_notes, nombre), use_container_width=True)

elif page == "Statistiques":
    colonne_gauche, colonne_droite = st.columns(2)
    with colonne_gauche:
        st.subheader("Distribution des notes")
        figure, axe = plt.subplots()
        notes["note"].value_counts().sort_index().plot(kind="bar", ax=axe)
        axe.set_xlabel("note")
        axe.set_ylabel("nombre")
        st.pyplot(figure)
    with colonne_droite:
        st.subheader("Films les mieux notés (au moins 50 notes)")
        populaires = catalogue[catalogue["nb_notes"] >= 50].sort_values("moyenne", ascending=False).head(15)
        st.dataframe(populaires, use_container_width=True)
    if st.session_state.mes_notes:
        st.subheader("Ma moyenne")
        st.write(round(sum(st.session_state.mes_notes.values()) / len(st.session_state.mes_notes), 2))

elif page == "Analyse SVD":
    rangs = st.multiselect("Rangs à comparer", [2, 5, 10, 20, 50, 100], default=[2, 5, 10, 20, 50])
    part_test = st.slider("Part de test", 0.1, 0.5, 0.2)
    if rangs and st.button("Lancer l'analyse"):
        tableau = analyser(tuple(sorted(rangs)), part_test)
        st.dataframe(tableau, use_container_width=True)
        figure, axe = plt.subplots()
        axe.plot(tableau["k"], tableau["rmse_train"], marker="o", label="entraînement")
        axe.plot(tableau["k"], tableau["rmse_test"], marker="o", label="test")
        axe.set_xlabel("rang k")
        axe.set_ylabel("RMSE")
        axe.legend()
        st.pyplot(figure)
