# 🎬 IMDB Movie Recommendation System

Application Streamlit qui recommande cinq films similaires à un film choisi. Elle utilise un filtrage basé sur le contenu (*Content-Based Filtering*) : encodage one-hot du réalisateur et des quatre acteurs principaux, normalisation MinMax, puis recherche des plus proches voisins (`NearestNeighbors`, distance euclidienne).

Le dataset **IMDb Top 1000** (`imdb_top_1000.csv`) est chargé automatiquement depuis GitHub (`AlexAlkhatib/imdb-recommender-system`). Aucun fichier n'est à importer.

## Pages

- **Accueil** : présentation, nombre de films, note IMDb moyenne, aperçu du dataset.
- **Explorer les films** : recherche par titre et tableau des films.
- **Recommandations** : choix d'un film, fiche du film, puis cinq films similaires avec un indice de proximité.
- **À propos du projet** : algorithmes, caractéristiques et source des données.

## Lancement local

```
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Déploiement sur Streamlit Community Cloud

1. Pousser `streamlit_app.py` et `requirements.txt` dans le dépôt.
2. Cliquer sur **Reboot** dans Streamlit Cloud.
