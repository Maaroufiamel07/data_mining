"""
============================================================
 PROJET DE FOUILLE DE DONNÉES — Système de Recommandation
 Dataset : MovieLens Small
 Auteurs  : <ratings> - <movies>
============================================================
"""

# ─────────────────────────────────────────────────────────
# 0. IMPORTS
# ─────────────────────────────────────────────────────────
import os
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import TruncatedSVD
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

import networkx as nx
import community as community_louvain   # python-louvain

# ─────────────────────────────────────────────────────────
# 1. CHARGEMENT ET PREPARATION DES DONNÉES
# ─────────────────────────────────────────────────────────

DATA_DIR   = os.path.join(os.path.dirname(__file__), "..", "data")
REPORT_DIR = os.path.join(os.path.dirname(__file__), "..", "report")
os.makedirs(REPORT_DIR, exist_ok=True)

print("=" * 60)
print("1. CHARGEMENT DES DONNÉES")
print("=" * 60)

ratings = pd.read_csv(os.path.join(DATA_DIR, "ratings.csv"))
movies  = pd.read_csv(os.path.join(DATA_DIR, "movies.csv"))

# Fusion
df = ratings.merge(movies, on="movieId", how="left")

# Nettoyage
df.drop_duplicates(inplace=True)
df.dropna(subset=["userId", "movieId", "rating"], inplace=True)
df["userId"]  = df["userId"].astype(int)
df["movieId"] = df["movieId"].astype(int)

print(f"  Nombre de notations   : {len(df):,}")
print(f"  Nombre d'utilisateurs : {df['userId'].nunique()}")
print(f"  Nombre de films       : {df['movieId'].nunique()}")
print(f"  Note moyenne          : {df['rating'].mean():.2f}")
print(f"  Distribution des notes:\n{df['rating'].value_counts().sort_index()}\n")

# ─────────────────────────────────────────────────────────
# 2. EDA — ANALYSE EXPLORATOIRE
# ─────────────────────────────────────────────────────────

print("=" * 60)
print("2. ANALYSE EXPLORATOIRE (EDA)")
print("=" * 60)

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

# Distribution des notes
sns.histplot(df["rating"], bins=10, ax=axes[0], color="#4C72B0")
axes[0].set_title("Distribution des notes")
axes[0].set_xlabel("Note")

# Nombre de notes par utilisateur
user_counts = df.groupby("userId").size()
sns.histplot(user_counts, bins=20, ax=axes[1], color="#DD8452")
axes[1].set_title("Notes par utilisateur")
axes[1].set_xlabel("Nombre de notes")

# Top 10 films les plus notés
top_movies = (
    df.groupby("title")["rating"]
    .agg(["count", "mean"])
    .query("count >= 5")
    .sort_values("count", ascending=False)
    .head(10)
)
top_movies["count"].plot(kind="barh", ax=axes[2], color="#55A868")
axes[2].set_title("Top 10 films (nb de notes)")
axes[2].invert_yaxis()

plt.tight_layout()
plt.savefig(os.path.join(REPORT_DIR, "eda.png"), dpi=150, bbox_inches="tight")
plt.close()
print("  → Graphique EDA sauvegardé : report/eda.png")

# ─────────────────────────────────────────────────────────
# 3. FOUILLE TABULAIRE — CLUSTERING K-MEANS
# ─────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("3. CLUSTERING (K-MEANS)")
print("=" * 60)

# 3.1 Construction de la matrice utilisateurs × films
pivot = df.pivot_table(
    index="userId", columns="movieId", values="rating"
).fillna(0)

# Réduction de dimension avec SVD pour réduire le bruit
svd = TruncatedSVD(n_components=20, random_state=42)
user_matrix = svd.fit_transform(pivot)
print(f"  Matrice pivot : {pivot.shape}  →  après SVD : {user_matrix.shape}")

# Normalisation
scaler = StandardScaler()
user_matrix_scaled = scaler.fit_transform(user_matrix)

# 3.2 Choix du nombre de clusters (méthode du coude)
inertias   = []
sil_scores = []
K_range = range(2, 11)

for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(user_matrix_scaled)
    inertias.append(km.inertia_)
    sil_scores.append(silhouette_score(user_matrix_scaled, km.labels_))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
ax1.plot(K_range, inertias, "o-", color="#4C72B0")
ax1.set_title("Méthode du coude — Inertie")
ax1.set_xlabel("Nombre de clusters K")
ax1.set_ylabel("Inertie")

ax2.plot(K_range, sil_scores, "o-", color="#DD8452")
ax2.set_title("Score de silhouette")
ax2.set_xlabel("Nombre de clusters K")
ax2.set_ylabel("Silhouette")

plt.tight_layout()
plt.savefig(os.path.join(REPORT_DIR, "elbow.png"), dpi=150, bbox_inches="tight")
plt.close()
print("  → Graphique coude+silhouette sauvegardé : report/elbow.png")

# Choix de K
best_k = K_range[np.argmax(sil_scores)]
print(f"\n  Meilleur K (silhouette max) = {best_k}")
print(f"  Score de silhouette pour K={best_k} : {max(sil_scores):.4f}")

# 3.3 Clustering final
kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
labels = kmeans.fit_predict(user_matrix_scaled)

user_clusters = pd.DataFrame({
    "userId":  pivot.index,
    "cluster": labels
})

for c in range(best_k):
    n = (user_clusters["cluster"] == c).sum()
    print(f"  Cluster {c} : {n} utilisateurs")

# ─────────────────────────────────────────────────────────
# 4. RECOMMANDATION BASÉE SUR LES CLUSTERS
# ─────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("4. RECOMMANDATION PAR CLUSTERING")
print("=" * 60)

def recommander_clustering(target_user_id, user_clusters, df, movies, n=10):
    """
    Pour un utilisateur cible, recommande les films les mieux notés
    dans son cluster qu'il n'a pas encore vus.
    """
    # Cluster de l'utilisateur cible
    try:
        cluster_id = user_clusters.loc[
            user_clusters["userId"] == target_user_id, "cluster"
        ].values[0]
    except IndexError:
        return pd.DataFrame(), -1

    # Utilisateurs du même cluster
    cluster_users = user_clusters.loc[
        user_clusters["cluster"] == cluster_id, "userId"
    ].tolist()

    # Films déjà vus par l'utilisateur cible
    already_seen = df.loc[df["userId"] == target_user_id, "movieId"].unique()

    # Notes des films par les utilisateurs du cluster
    cluster_ratings = df[
        (df["userId"].isin(cluster_users)) &
        (~df["movieId"].isin(already_seen))
    ]

    # Score : note moyenne × log(nb de votes + 1)  (wilson-like)
    movie_scores = (
        cluster_ratings.groupby("movieId")["rating"]
        .agg(["mean", "count"])
        .reset_index()
    )
    movie_scores["score"] = movie_scores["mean"] * np.log1p(movie_scores["count"])
    movie_scores = movie_scores.sort_values("score", ascending=False).head(n)
    recs = movie_scores.merge(movies, on="movieId")[
        ["movieId", "title", "genres", "mean", "count", "score"]
    ]
    recs.columns = ["movieId", "titre", "genres", "note_moy", "nb_votes", "score"]
    return recs, cluster_id

# Exemple pour l'utilisateur 1
target = 1
recs_cluster, cluster_id = recommander_clustering(target, user_clusters, df, movies)
print(f"\n  Recommandations pour l'utilisateur {target} (cluster {cluster_id}):")
print(recs_cluster.to_string(index=False))

# ─────────────────────────────────────────────────────────
# 5. TRANSFORMATION EN GRAPHE
# ─────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("5. CONSTRUCTION DU GRAPHE BIPARTI")
print("=" * 60)

# Seuil de note pour créer une arête
SEUIL_NOTE = 3.5

df_edges = df[df["rating"] >= SEUIL_NOTE].copy()

G = nx.Graph()

# Ajout des nœuds utilisateurs
for uid in df_edges["userId"].unique():
    G.add_node(f"U_{uid}", type="user")

# Ajout des nœuds films
for mid in df_edges["movieId"].unique():
    title = movies.loc[movies["movieId"] == mid, "title"].values
    G.add_node(f"M_{mid}", type="movie",
               title=title[0] if len(title) else str(mid))

# Ajout des arêtes
for _, row in df_edges.iterrows():
    G.add_edge(f"U_{int(row['userId'])}", f"M_{int(row['movieId'])}",
               weight=row["rating"])

print(f"  Nœuds : {G.number_of_nodes()} "
      f"({sum(1 for _, d in G.nodes(data=True) if d.get('type') == 'user')} users, "
      f"{sum(1 for _, d in G.nodes(data=True) if d.get('type') == 'movie')} films)")
print(f"  Arêtes : {G.number_of_edges()}")

# ─────────────────────────────────────────────────────────
# 6. FOUILLE DU GRAPHE
# ─────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("6. FOUILLE DU GRAPHE")
print("=" * 60)

# 6.1 Centralité de degré — films "hubs"
print("\n  6.1 Centralité de degré (top 10 films):")
degree_cent = nx.degree_centrality(G)
movie_degree = {
    n: v for n, v in degree_cent.items()
    if G.nodes[n].get("type") == "movie"
}
top_degree = sorted(movie_degree.items(), key=lambda x: x[1], reverse=True)[:10]
for node, cent in top_degree:
    title = G.nodes[node].get("title", node)
    print(f"    {title[:40]:40s}  deg_cent={cent:.4f}")

# 6.2 PageRank — films importants dans le réseau
print("\n  6.2 PageRank (top 10 films):")
pagerank = nx.pagerank(G, weight="weight")
movie_pr = {
    n: v for n, v in pagerank.items()
    if G.nodes[n].get("type") == "movie"
}
top_pr = sorted(movie_pr.items(), key=lambda x: x[1], reverse=True)[:10]
for node, pr in top_pr:
    title = G.nodes[node].get("title", node)
    print(f"    {title[:40]:40s}  pagerank={pr:.6f}")

# 6.3 Détection de communautés (Louvain)
print("\n  6.3 Détection de communautés (Louvain):")
partition = community_louvain.best_partition(G, weight="weight", random_state=42)
num_communities = len(set(partition.values()))
print(f"    Nombre de communautés détectées : {num_communities}")

# Taille des communautés
from collections import Counter
comm_sizes = Counter(partition.values())
for cid, size in comm_sizes.most_common(5):
    print(f"    Communauté {cid} : {size} nœuds")

# ─────────────────────────────────────────────────────────
# 7. RECOMMANDATION PAR GRAPHE
# ─────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("7. RECOMMANDATION PAR GRAPHE")
print("=" * 60)

def recommander_graphe(target_user_id, G, partition, pagerank, df, movies, n=10):
    """
    Pour un utilisateur cible :
    1. Identifie sa communauté dans le graphe.
    2. Recommande les films à fort PageRank dans cette communauté
       que l'utilisateur n'a pas encore notés.
    """
    user_node = f"U_{target_user_id}"
    if user_node not in G:
        return pd.DataFrame(), -1

    user_comm = partition.get(user_node, -1)

    # Films de la même communauté
    comm_movies = [
        n for n, c in partition.items()
        if c == user_comm and G.nodes[n].get("type") == "movie"
    ]

    # Films déjà notés par l'utilisateur cible
    already_seen = {
        f"M_{mid}" for mid in
        df.loc[df["userId"] == target_user_id, "movieId"].unique()
    }

    # Films non encore vus dans la communauté, triés par PageRank
    candidates = [
        (n, pagerank.get(n, 0))
        for n in comm_movies
        if n not in already_seen
    ]
    candidates.sort(key=lambda x: x[1], reverse=True)

    rows = []
    for node, pr in candidates[:n]:
        mid_str = node.replace("M_", "")
        mid = int(mid_str)
        title = G.nodes[node].get("title", mid_str)
        genre_row = movies.loc[movies["movieId"] == mid, "genres"]
        genres = genre_row.values[0] if len(genre_row) else "?"
        rows.append({
            "movieId":   mid,
            "titre":     title,
            "genres":    genres,
            "pagerank":  round(pr, 7),
            "communaute": user_comm,
        })

    return pd.DataFrame(rows), user_comm

# Exemple pour l'utilisateur 1
recs_graph, comm_id = recommander_graphe(
    target, G, partition, pagerank, df, movies
)
print(f"\n  Recommandations graphe pour l'utilisateur {target} (communauté {comm_id}):")
print(recs_graph.to_string(index=False))

# ─────────────────────────────────────────────────────────
# 8. VISUALISATIONS COMPARATIVES
# ─────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("8. VISUALISATIONS")
print("=" * 60)

# 8.1 Heatmap de la matrice utilisateurs × films (extrait)
fig, ax = plt.subplots(figsize=(14, 6))
subset = pivot.iloc[:30, :40]
sns.heatmap(subset, cmap="YlOrRd", ax=ax, cbar_kws={"label": "Note"})
ax.set_title("Matrice utilisateurs × films (extrait 30×40)")
ax.set_xlabel("Film ID")
ax.set_ylabel("User ID")
plt.tight_layout()
plt.savefig(os.path.join(REPORT_DIR, "heatmap.png"), dpi=150, bbox_inches="tight")
plt.close()
print("  → Heatmap sauvegardée : report/heatmap.png")

# 8.2 Visualisation du graphe (sous-graphe pour lisibilité)
fig, ax = plt.subplots(figsize=(14, 10))
# On prend un petit sous-graphe (utilisateurs 1-15)
nodes_subset = (
    [f"U_{i}" for i in range(1, 16) if f"U_{i}" in G]
    + [
        n for u in range(1, 16)
        for n in G.neighbors(f"U_{u}")
        if f"U_{u}" in G
    ]
)
sub = G.subgraph(nodes_subset)

color_map = [
    "#4C72B0" if sub.nodes[n].get("type") == "user" else "#DD8452"
    for n in sub.nodes()
]
size_map = [
    300 if sub.nodes[n].get("type") == "user" else 150
    for n in sub.nodes()
]

pos = nx.spring_layout(sub, seed=42, k=0.5)
nx.draw_networkx(
    sub, pos=pos, ax=ax,
    node_color=color_map, node_size=size_map,
    with_labels=False, edge_color="#cccccc", alpha=0.85
)
from matplotlib.patches import Patch
legend = [Patch(color="#4C72B0", label="Utilisateur"),
          Patch(color="#DD8452", label="Film")]
ax.legend(handles=legend, loc="upper left")
ax.set_title("Sous-graphe biparti (utilisateurs 1–15)")
ax.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(REPORT_DIR, "graphe.png"), dpi=150, bbox_inches="tight")
plt.close()
print("  → Graphe sauvegardé    : report/graphe.png")

# 8.3 Comparaison des deux approches
if not recs_cluster.empty and not recs_graph.empty:
    set_cluster = set(recs_cluster["movieId"].tolist())
    set_graph   = set(recs_graph["movieId"].tolist())
    intersection = set_cluster & set_graph
    print(f"\n  Films en commun entre les deux approches : {len(intersection)}")
    print(f"  Recommandations clustering uniquement : {len(set_cluster - set_graph)}")
    print(f"  Recommandations graphe uniquement     : {len(set_graph - set_cluster)}")

# 8.4 Distribution des clusters
fig, ax = plt.subplots(figsize=(7, 4))
user_clusters["cluster"].value_counts().sort_index().plot(
    kind="bar", ax=ax, color="#4C72B0"
)
ax.set_title("Répartition des utilisateurs par cluster")
ax.set_xlabel("Cluster")
ax.set_ylabel("Nombre d'utilisateurs")
plt.tight_layout()
plt.savefig(os.path.join(REPORT_DIR, "clusters.png"), dpi=150, bbox_inches="tight")
plt.close()
print("  → Distribution clusters : report/clusters.png")

# ─────────────────────────────────────────────────────────
# 9. RÉSUMÉ FINAL
# ─────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("9. RÉSUMÉ DU PIPELINE")
print("=" * 60)
print(f"  Dataset        : {len(df):,} notes | {df['userId'].nunique()} users | {df['movieId'].nunique()} films")
print(f"  Clustering     : K-Means, K={best_k}, silhouette={max(sil_scores):.4f}")
print(f"  Graphe         : {G.number_of_nodes()} nœuds, {G.number_of_edges()} arêtes")
print(f"  Communautés    : {num_communities} communautés (Louvain)")
print(f"  Fichiers générés dans report/ :")
for f in os.listdir(REPORT_DIR):
    print(f"    - {f}")
print("\n  ✓ Pipeline terminé avec succès.")
