"""
User clustering using scikit-learn (KMeans, Silhouette, StandardScaler).
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score
from sklearn.preprocessing import StandardScaler

from src.config import K_RANGE, N_CLUSTERS, RANDOM_STATE, RESULTS_DIR


def find_optimal_k(
    embeddings: np.ndarray,
    k_range=K_RANGE,
    random_state: int = RANDOM_STATE,
    save_plot: bool = True,
) -> dict:
    """
    Run sklearn KMeans for each k in k_range, compute inertia and silhouette scores.
    """
    scaler = StandardScaler()
    X = scaler.fit_transform(embeddings)

    inertias = []
    silhouettes = []
    k_values = list(k_range)

    print(f"[clustering] Evaluating k in {k_values} using sklearn.cluster.KMeans ...")
    for k in k_values:
        km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        labels = km.fit_predict(X)
        inertias.append(km.inertia_)
        sil = silhouette_score(X, labels)
        silhouettes.append(sil)
        print(f"  k={k:>2d}  inertia={km.inertia_:>12,.0f}  silhouette={sil:.4f}")

    best_k = k_values[int(np.argmax(silhouettes))]
    print(f"[clustering] Best k by silhouette: {best_k}")

    if save_plot:
        os.makedirs(RESULTS_DIR, exist_ok=True)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

        ax1.plot(k_values, inertias, "bo-")
        ax1.set_xlabel("k")
        ax1.set_ylabel("Inertia")
        ax1.set_title("Elbow Plot (KMeans Inertia)")
        ax1.grid(True, alpha=0.3)

        ax2.plot(k_values, silhouettes, "rs-")
        ax2.set_xlabel("k")
        ax2.set_ylabel("Silhouette Score")
        ax2.set_title("Silhouette Score vs. k")
        ax2.axvline(x=best_k, color="green", linestyle="--", label=f"Best k={best_k}")
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plot_path = os.path.join(RESULTS_DIR, "elbow_silhouette.png")
        plt.savefig(plot_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"[clustering] Saved elbow/silhouette plot to {plot_path}")

    return {
        "k_values": k_values,
        "inertias": inertias,
        "silhouettes": silhouettes,
        "best_k": best_k,
    }


def cluster_users(
    embeddings: np.ndarray,
    n_clusters: int = N_CLUSTERS,
    random_state: int = RANDOM_STATE,
) -> tuple:
    """
    Cluster users using sklearn KMeans.

    Returns:
        (labels, kmeans_model, scaler)
    """
    scaler = StandardScaler()
    X = scaler.fit_transform(embeddings)

    km = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    labels = km.fit_predict(X)

    print(f"\n[clustering] Cluster sizes (k={n_clusters}):")
    unique, counts = np.unique(labels, return_counts=True)
    for c, cnt in zip(unique, counts):
        print(f"  Cluster {c}: {cnt:,} users ({cnt/len(labels)*100:.1f}%)")

    return labels, km, scaler


def assign_cluster(
    user_embedding: np.ndarray,
    kmeans_model,
    scaler,
) -> np.ndarray:
    """Assign user embedding(s) to clusters."""
    X = scaler.transform(
        user_embedding.reshape(1, -1) if user_embedding.ndim == 1 else user_embedding
    )
    return kmeans_model.predict(X)


def cluster_genre_profiles(
    labels: np.ndarray,
    user_ids: list,
    ratings: pd.DataFrame,
    movies: pd.DataFrame,
    save_plot: bool = True,
) -> pd.DataFrame:
    """Compute and visualize genre distribution per cluster."""
    uid_to_cluster = {uid: int(labels[i]) for i, uid in enumerate(user_ids)}

    movies_exploded = movies.assign(
        genre=movies["genres"].str.split("|")
    ).explode("genre")
    movies_exploded = movies_exploded[movies_exploded["genre"] != "(no genres listed)"]

    rated = ratings[ratings["userId"].isin(uid_to_cluster)].copy()
    rated["cluster"] = rated["userId"].map(uid_to_cluster)
    rated = rated.merge(movies_exploded[["movieId", "genre"]], on="movieId", how="inner")

    genre_counts = rated.groupby(["cluster", "genre"]).size().unstack(fill_value=0)
    genre_props = genre_counts.div(genre_counts.sum(axis=1), axis=0)

    if save_plot:
        os.makedirs(RESULTS_DIR, exist_ok=True)
        fig, ax = plt.subplots(figsize=(14, 6))
        genre_props.T.plot(kind="bar", ax=ax, width=0.8)
        ax.set_xlabel("Genre")
        ax.set_ylabel("Proportion")
        ax.set_title("Genre Distribution per Cluster")
        ax.legend(title="Cluster", bbox_to_anchor=(1.05, 1), loc="upper left")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        plot_path = os.path.join(RESULTS_DIR, "cluster_genres.png")
        plt.savefig(plot_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"[clustering] Saved genre profile plot to {plot_path}")

    return genre_props


def seed_stability_check(
    embeddings: np.ndarray,
    n_clusters: int,
    n_runs: int = 5,
) -> float:
    """Measure cluster stability across random seeds via Adjusted Rand Index."""
    scaler = StandardScaler()
    X = scaler.fit_transform(embeddings)

    all_labels = []
    for seed in range(n_runs):
        km = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)
        all_labels.append(km.fit_predict(X))

    ari_scores = []
    for i in range(len(all_labels) - 1):
        ari = adjusted_rand_score(all_labels[i], all_labels[i + 1])
        ari_scores.append(ari)

    mean_ari = float(np.mean(ari_scores))
    print(f"[clustering] Seed stability (ARI over {n_runs} runs): {mean_ari:.4f}")
    return mean_ari
