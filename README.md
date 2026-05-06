# dm-recommender-\<nom1\>-\<nom2\>

Système de recommandation de films basé sur le dataset MovieLens Small.  
Projet de Fouille de Données — deux approches : **Clustering K-Means** + **Fouille de graphes**.

---

## Structure du projet

```
dm-recommender/
├── data/
│   ├── ratings.csv         # userId, movieId, rating, timestamp
│   └── movies.csv          # movieId, title, genres
├── notebooks/
│   └── recommender_notebook.ipynb   # Version interactive (Jupyter)
├── src/
│   └── recommender.py      # Script Python complet commenté
├── report/
│   ├── eda.png             # Graphiques EDA
│   ├── elbow.png           # Courbe du coude + silhouette
│   ├── heatmap.png         # Matrice utilisateurs × films
│   ├── graphe.png          # Visualisation du graphe biparti
│   └── clusters.png        # Distribution des clusters
├── requirements.txt
└── README.md
```

---

## Installation

```bash
git clone https://github.com/<user>/dm-recommender-<nom1>-<nom2>.git
cd dm-recommender-<nom1>-<nom2>
pip install -r requirements.txt
```

---

## Données

Télécharger le dataset MovieLens Small depuis :  
- https://www.kaggle.com/datasets/shubhammehta21/movie-lens-small-latest-dataset  
- ou https://grouplens.org/datasets/movielens/latest/

Placer `ratings.csv` et `movies.csv` dans le dossier `data/`.

---

## Exécution

### Option 1 — Script Python
```bash
python src/recommender.py
```

### Option 2 — Notebook Jupyter
```bash
jupyter notebook notebooks/recommender_notebook.ipynb
```

---

## Approches implémentées

### 1. Fouille tabulaire (Clustering)
- Matrice utilisateurs × films → réduction SVD (20 composantes)
- K-Means avec sélection de K par silhouette + méthode du coude
- Recommandation : films populaires dans le même cluster, non encore vus

### 2. Fouille de graphes
- Graphe biparti utilisateurs–films (arête si note ≥ 3.5)
- Centralité de degré et PageRank pour identifier les films "hubs"
- Détection de communautés (algorithme de Louvain)
- Recommandation : films à fort PageRank dans la même communauté

---

## Dépendances principales

| Bibliothèque | Usage |
|---|---|
| pandas | Chargement et manipulation des données |
| scikit-learn | K-Means, SVD, silhouette |
| networkx | Construction et analyse du graphe |
| python-louvain | Détection de communautés |
| matplotlib / seaborn | Visualisations |

---

## Auteurs
- \<nom1\>
- \<nom2\>
