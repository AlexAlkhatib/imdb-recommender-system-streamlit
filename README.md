# 🎬 IMDB Movie Recommendation System

Application Streamlit qui recommande cinq films similaires à un film choisi. Elle utilise un filtrage basé sur le contenu (*Content-Based Filtering*) : encodage one-hot du réalisateur et des quatre acteurs principaux, normalisation MinMax, puis recherche des plus proches voisins (`NearestNeighbors`, distance euclidienne).

## Lancement local

```
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Application en ligne : https://imdb-recommender-system.streamlit.app

## Déploiement sur Streamlit Community Cloud

1. Pousser `streamlit_app.py` et `requirements.txt` dans le dépôt.
2. Cliquer sur **Reboot** dans Streamlit Cloud.
