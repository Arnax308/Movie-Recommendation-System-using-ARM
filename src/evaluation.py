"""
Evaluation metrics: Hit Rate@K, Precision@K.
Also: side-by-side comparison and random-groups control.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os

from src.config import EVAL_K, RESULTS_DIR


def hit_rate_at_k(
    recommender, ground_truth: dict, k: int = EVAL_K
) -> float:
    """
    Hit Rate@K: fraction of users for whom at least one recommended
    movie appears in their test set.

    Args:
        recommender: object with .recommend(user_id, k) -> list
        ground_truth: {userId: set(movieIds)} from test set
        k: number of recommendations

    Returns:
        Hit rate (float between 0 and 1)
    """
    hits = 0
    total = 0
    for uid, true_movies in ground_truth.items():
        recs = recommender.recommend(uid, k)
        if set(recs) & true_movies:
            hits += 1
        total += 1

    rate = hits / total if total > 0 else 0.0
    return rate


def precision_at_k(
    recommender, ground_truth: dict, k: int = EVAL_K
) -> float:
    """
    Precision@K: average fraction of recommended movies that are relevant.

    Args:
        recommender: object with .recommend(user_id, k) -> list
        ground_truth: {userId: set(movieIds)}
        k: number of recommendations

    Returns:
        Mean precision (float between 0 and 1)
    """
    precisions = []
    for uid, true_movies in ground_truth.items():
        recs = recommender.recommend(uid, k)
        if not recs:
            precisions.append(0.0)
            continue
        relevant = len(set(recs) & true_movies)
        precisions.append(relevant / len(recs))

    return np.mean(precisions) if precisions else 0.0


def coverage(
    recommender, user_ids: list, all_movie_ids: set, k: int = EVAL_K
) -> float:
    """
    Catalog coverage: fraction of all movies that appear in at least
    one user's recommendations.
    """
    recommended_movies = set()
    for uid in user_ids:
        recs = recommender.recommend(uid, k)
        recommended_movies.update(recs)

    return len(recommended_movies) / len(all_movie_ids) if all_movie_ids else 0.0


def evaluate_recommender(
    name: str, recommender, ground_truth: dict, k: int = EVAL_K
) -> dict:
    """Run all metrics on a recommender and return results dict."""
    hr = hit_rate_at_k(recommender, ground_truth, k)
    prec = precision_at_k(recommender, ground_truth, k)
    results = {
        "method": name,
        f"hit_rate@{k}": hr,
        f"precision@{k}": prec,
    }
    print(f"  {name:<30s}  HR@{k}={hr:.4f}  Prec@{k}={prec:.4f}")
    return results


def compare_recommenders(
    recommenders: dict, ground_truth: dict, k: int = EVAL_K, save_plot: bool = True
) -> pd.DataFrame:
    """
    Evaluate and compare multiple recommenders.

    Args:
        recommenders: {name: recommender_object}
        ground_truth: {userId: set(movieIds)}
        k: recommendation list size

    Returns:
        DataFrame with comparison results
    """
    print(f"\n{'='*60}")
    print(f"  Evaluation Results (k={k})")
    print(f"{'='*60}")

    results = []
    for name, rec in recommenders.items():
        results.append(evaluate_recommender(name, rec, ground_truth, k))

    df = pd.DataFrame(results)

    if save_plot and len(df) > 0:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        hr_col = f"hit_rate@{k}"
        pr_col = f"precision@{k}"

        colors = plt.cm.Set2(np.linspace(0, 1, len(df)))

        axes[0].barh(df["method"], df[hr_col], color=colors)
        axes[0].set_xlabel(f"Hit Rate@{k}")
        axes[0].set_title(f"Hit Rate@{k}")
        axes[0].set_xlim(0, max(df[hr_col].max() * 1.2, 0.01))
        for i, v in enumerate(df[hr_col]):
            axes[0].text(v + 0.001, i, f"{v:.4f}", va="center")

        axes[1].barh(df["method"], df[pr_col], color=colors)
        axes[1].set_xlabel(f"Precision@{k}")
        axes[1].set_title(f"Precision@{k}")
        axes[1].set_xlim(0, max(df[pr_col].max() * 1.2, 0.01))
        for i, v in enumerate(df[pr_col]):
            axes[1].text(v + 0.001, i, f"{v:.4f}", va="center")

        plt.suptitle("Recommender Comparison", fontsize=14, fontweight="bold")
        plt.tight_layout()
        plot_path = os.path.join(RESULTS_DIR, "comparison.png")
        plt.savefig(plot_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"\n[evaluation] Saved comparison plot to {plot_path}")

    return df


def random_groups_control(
    train_ratings: pd.DataFrame,
    user_ids: list,
    n_clusters: int,
    random_state: int = 42,
) -> dict:
    """
    Create random cluster assignments of the same sizes as real clusters.
    This is the control to test whether clustering actually helped.

    Returns:
        {userId: random_cluster_id}
    """
    rng = np.random.RandomState(random_state)
    random_labels = rng.randint(0, n_clusters, size=len(user_ids))
    user_cluster_map = {uid: int(label) for uid, label in zip(user_ids, random_labels)}
    print(f"[evaluation] Random groups control: {n_clusters} random clusters "
          f"for {len(user_ids)} users")
    return user_cluster_map
