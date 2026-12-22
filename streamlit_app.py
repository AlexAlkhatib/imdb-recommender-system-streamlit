# ============================================================
# IMDB MOVIE RECOMMENDATION SYSTEM
# Application Streamlit - Chargement automatique GitHub
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np

from sklearn.preprocessing import MinMaxScaler
from sklearn.neighbors import NearestNeighbors


# ============================================================
# 1. CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="IMDB Movie Recommendation",
    page_icon="🎬",
    layout="wide"
)

st.title("🎬 IMDB Movie Recommendation System")

st.write(
    "Découvre des films similaires à tes films préférés "
    "grâce à un système de recommandation intelligent."
)

st.divider()

# URL du dataset sur GitHub Raw
DATA_URL = (
    "https://raw.githubusercontent.com/AlexAlkhatib/"
    "imdb-recommender-system/main/data/imdb_top_1000.csv"
)


# ============================================================
# 2. CHARGEMENT AUTOMATIQUE DU DATASET
# ============================================================

@st.cache_data
def load_data():

    df = pd.read_csv(DATA_URL)

    required_columns = [
        "Series_Title",
        "Director",
        "Star1",
        "Star2",
        "Star3",
        "Star4"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            "Colonnes manquantes dans le dataset : "
            + ", ".join(missing_columns)
        )

    # Supprimer les films sans titre
    df = df.dropna(
        subset=["Series_Title"]
    ).copy()

    # Nettoyer les titres
    df["Series_Title"] = (
        df["Series_Title"]
        .astype(str)
        .str.strip()
    )

    # Réinitialiser les index pour garantir
    # la correspondance avec les matrices de caractéristiques
    df = df.reset_index(drop=True)

    return df


# ============================================================
# 3. CONSTRUCTION DU SYSTÈME DE RECOMMANDATION
# ============================================================

@st.cache_resource
def prepare_recommendation_system():

    df = load_data()

    categorical_columns = [
        "Director",
        "Star1",
        "Star2",
        "Star3",
        "Star4"
    ]

    # Remplacement des valeurs manquantes
    for col in categorical_columns:

        df[col] = (
            df[col]
            .fillna("Inconnu")
            .astype(str)
            .str.strip()
        )

    # Sélection des caractéristiques
    features = df[categorical_columns].copy()

    # One-Hot Encoding
    features_encoded = pd.get_dummies(
        features,
        dtype=int
    )

    # Normalisation
    scaler = MinMaxScaler()

    features_scaled = scaler.fit_transform(
        features_encoded
    )

    # Construction du modèle
    n_neighbors = min(10, len(df))

    model = NearestNeighbors(
        n_neighbors=n_neighbors,
        metric="euclidean",
        algorithm="brute"
    )

    model.fit(features_scaled)

    return df, features_scaled, model


# ============================================================
# 4. FONCTION DE RECOMMANDATION
# ============================================================

def recommend_movies(
    movie_index,
    df,
    features,
    model
):

    selected_movie = features[
        movie_index
    ].reshape(1, -1)

    distances, indices = model.kneighbors(
        selected_movie,
        n_neighbors=min(6, len(df))
    )

    recommendations = []

    for distance, index in zip(
        distances[0],
        indices[0]
    ):

        if index == movie_index:
            continue

        # Indicateur de proximité basé sur la distance
        similarity = 100 / (1 + distance)

        recommendations.append({
            "index": int(index),
            "similarity": float(similarity)
        })

        if len(recommendations) == 5:
            break

    return recommendations


# ============================================================
# 5. AFFICHAGE DES INFORMATIONS D'UN FILM
# ============================================================

def display_movie_details(movie):

    col1, col2 = st.columns(2)

    with col1:

        st.write(
            f"**Année :** {movie.get('Released_Year', 'Non disponible')}"
        )

        st.write(
            f"**Genre :** {movie.get('Genre', 'Non disponible')}"
        )

        st.write(
            f"**Réalisateur :** {movie.get('Director', 'Non disponible')}"
        )

        st.write(
            f"**Durée :** {movie.get('Runtime', 'Non disponible')}"
        )

    with col2:

        st.write(
            f"**Note IMDb :** {movie.get('IMDB_Rating', 'Non disponible')}"
        )

        st.write(
            f"**Acteur principal :** {movie.get('Star1', 'Non disponible')}"
        )

        st.write(
            f"**Votes :** {movie.get('No_of_Votes', 'Non disponible')}"
        )

        st.write(
            f"**Certification :** {movie.get('Certificate', 'Non disponible')}"
        )


# ============================================================
# 6. MENU LATÉRAL
# ============================================================

st.sidebar.title("🎬 IMDB Movie Recommendation")

st.sidebar.caption(
    "Système de recommandation de films"
)

st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    [
        "Accueil",
        "Explorer les films",
        "Recommandations",
        "À propos du projet"
    ]
)

st.sidebar.divider()

st.sidebar.subheader("📂 Source des données")

st.sidebar.success(
    "Dataset chargé automatiquement depuis GitHub."
)

st.sidebar.caption(
    "Aucun fichier CSV à importer."
)


# ============================================================
# 7. CHARGEMENT DU DATASET ET DU MODÈLE
# ============================================================

try:

    with st.spinner(
        "Chargement du dataset et construction du système..."
    ):

        df, features, model = prepare_recommendation_system()

except Exception as e:

    st.error(
        f"Impossible de charger le dataset ou de construire "
        f"le système de recommandation : {e}"
    )

    st.info(
        "Vérifie que le fichier CSV est accessible depuis "
        "GitHub et que son URL Raw est correcte."
    )

    st.stop()


if len(df) < 2:

    st.error(
        "Le dataset doit contenir au moins deux films."
    )

    st.stop()


# ============================================================
# 8. TABLEAU DE BORD
# ============================================================

if page == "Accueil":

    st.header("Bienvenue dans IMDB Movie Recommendation ! 👋")

    st.write("""
    Cette application permet de découvrir des films similaires
    à partir d'un film choisi par l'utilisateur.

    Le système utilise une approche de recommandation basée
    sur le contenu (*Content-Based Filtering*).

    Les films sont comparés selon leur réalisateur et leurs
    quatre acteurs principaux.
    """)

    # Calcul de la note moyenne
    if "IMDB_Rating" in df.columns:

        average_rating = pd.to_numeric(
            df["IMDB_Rating"],
            errors="coerce"
        ).mean()

    else:
        average_rating = np.nan

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Nombre de films",
        f"{len(df):,}"
    )

    col2.metric(
        "Note IMDb moyenne",
        (
            f"{average_rating:.2f}/10"
            if pd.notna(average_rating)
            else "N/A"
        )
    )

    col3.metric(
        "Nombre de critères",
        "5"
    )

    st.divider()

    st.subheader("🍿 Quelques films du dataset")

    display_columns = [
        col for col in [
            "Series_Title",
            "Released_Year",
            "Genre",
            "Director",
            "IMDB_Rating"
        ]
        if col in df.columns
    ]

    st.dataframe(
        df[display_columns].head(10),
        use_container_width=True,
        hide_index=True
    )

    st.success(
        "Le système de recommandation est prêt à être utilisé !"
    )


# ============================================================
# 9. EXPLORER LES FILMS
# ============================================================

elif page == "Explorer les films":

    st.header("🍿 Explorer les films")

    search = st.text_input(
        "Rechercher un film par son titre",
        placeholder="Exemple : The Dark Knight"
    )

    if search:

        filtered_df = df[
            df["Series_Title"].str.contains(
                search,
                case=False,
                na=False,
                regex=False
            )
        ]

    else:

        filtered_df = df

    st.write(
        f"**{len(filtered_df)} film(s) trouvé(s)**"
    )

    display_columns = [
        col for col in [
            "Series_Title",
            "Released_Year",
            "Genre",
            "Director",
            "IMDB_Rating"
        ]
        if col in filtered_df.columns
    ]

    st.dataframe(
        filtered_df[display_columns],
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# 10. RECOMMANDATIONS
# ============================================================

elif page == "Recommandations":

    st.header("🎯 Trouver des films similaires")

    st.write(
        "Sélectionne un film pour découvrir cinq films "
        "qui présentent des caractéristiques similaires."
    )

    search = st.text_input(
        "Filtrer les films",
        placeholder="Rechercher un titre..."
    )

    if search:

        filtered_df = df[
            df["Series_Title"].str.contains(
                search,
                case=False,
                na=False,
                regex=False
            )
        ]

    else:

        filtered_df = df

    movie_options = filtered_df.index.tolist()

    if len(movie_options) == 0:

        st.warning(
            "Aucun film ne correspond à ta recherche."
        )

        st.stop()

    selected_index = st.selectbox(
        "Choisis un film :",
        options=movie_options,
        format_func=lambda i: (
            f"{df.loc[i, 'Series_Title']}"
            + (
                f" ({df.loc[i, 'Released_Year']})"
                if "Released_Year" in df.columns
                and pd.notna(df.loc[i, "Released_Year"])
                else ""
            )
        )
    )

    selected_movie = df.loc[selected_index]

    st.divider()

    st.subheader("🎬 Film sélectionné")

    st.title(selected_movie["Series_Title"])

    display_movie_details(selected_movie)

    st.divider()

    if st.button(
        "✨ Trouver des films similaires",
        type="primary",
        use_container_width=True
    ):

        recommendations = recommend_movies(
            selected_index,
            df,
            features,
            model
        )

        st.subheader("🍿 Films recommandés")

        if not recommendations:

            st.warning(
                "Aucune recommandation disponible."
            )

        else:

            for i, recommendation in enumerate(
                recommendations,
                start=1
            ):

                movie = df.loc[
                    recommendation["index"]
                ]

                with st.container(border=True):

                    st.markdown(
                        f"### {i}. {movie['Series_Title']}"
                    )

                    similarity = recommendation["similarity"]

                    st.write(
                        f"**Indice de proximité : {similarity:.2f}**"
                    )

                    st.progress(
                        min(
                            max(similarity / 100, 0),
                            1
                        )
                    )

                    display_movie_details(movie)


# ============================================================
# 11. À PROPOS DU PROJET
# ============================================================

elif page == "À propos du projet":

    st.header("ℹ️ À propos du projet")

    st.write("""
    **IMDB Movie Recommendation System**

    Ce projet utilise un système de recommandation basé
    sur le contenu (*Content-Based Filtering*).

    Le système compare les films à partir des informations
    concernant leur réalisateur et leurs acteurs principaux.
    """)

    st.subheader("Algorithmes et techniques utilisés")

    st.markdown("""
    - One-Hot Encoding
    - MinMaxScaler
    - NearestNeighbors
    - Distance euclidienne
    - Content-Based Filtering
    """)

    st.subheader("Caractéristiques utilisées")

    st.markdown("""
    - Director : réalisateur
    - Star1 : premier acteur
    - Star2 : deuxième acteur
    - Star3 : troisième acteur
    - Star4 : quatrième acteur
    """)

    st.subheader("Source des données")

    st.markdown(
        f"[Consulter le dataset IMDb Top 1000]({DATA_URL})"
    )

    st.info(
        "L'indice de proximité est calculé à partir de la "
        "distance entre les caractéristiques des films. "
        "Il ne représente pas une probabilité que l'utilisateur "
        "apprécie le film recommandé."
    )