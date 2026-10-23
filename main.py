"""
main.py - End-to-end pipeline for the ARM + Clustering movie recommender.

Uses standard libraries:
  - mlxtend: FP-Growth, Apriori, Association Rules, TransactionEncoder
  - scikit-learn: NMF / TruncatedSVD embeddings, KMeans clustering, Silhouette
"""
import sys
import os
import warnings
import pandas as pd
warnings.filterwarnings("ignore")

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config import (
    DATASET, MIN_SUPPORT, MIN_CONFIDENCE, EVAL_K,
    POPULARITY_TOP_N, RESULTS_DIR
)
from src.data_loader import download_dataset, load_ratings, load_movies, print_data_summary
from src.baskets import (
    time_based_split, build_baskets, baskets_to_transactions, build_test_ground_truth
)
from src.fpgrowth_mining import (
    encode_transactions, mine_fpgrowth, mine_apriori, filter_popular_consequents, rules_summary
)
from src.embeddings import build_rating_matrix, compute_user_embeddings
from src.clustering import (
    find_optimal_k, cluster_users, cluster_genre_profiles, seed_stability_check
)
from src.recommender import (
    PopularityRecommender, ARMRecommender, ClusterARMRecommender, get_popular_movies
)
from src.evaluation import compare_recommenders, random_groups_control


def main():
    print("=" * 70)
    print(f"  Movie Recommender Pipeline - ARM + Clustering")
    print(f"  Dataset: {DATASET}")
    print(f"  Libraries: mlxtend (FP-Growth, Apriori) & scikit-learn (NMF, KMeans)")
    print("=" * 70)

    # -- Step 1: Download & load data --------------------------------------
    print("\n>> Step 1: Loading dataset ...")
    download_dataset()
    ratings = load_ratings()
    movies = load_movies()
    print_data_summary(ratings, movies)

    # -- Step 2: Time-based train/test split -------------------------------
    print("\n>> Step 2: Train/test split ...")
    train_ratings, test_ratings = time_based_split(ratings)

    # -- Step 3: Build baskets from training data --------------------------
    print("\n>> Step 3: Building baskets ...")
    train_baskets = build_baskets(train_ratings)
    transactions = baskets_to_transactions(train_baskets)
    ground_truth = build_test_ground_truth(test_ratings)

    print(f"  Total transactions: {len(transactions):,}")
    print(f"  Test users with ground truth: {len(ground_truth):,}")

    # -- Step 4: Global FP-Growth & Apriori Benchmark ----------------------
    print("\n>> Step 4: One-hot encoding transactions for mlxtend ...")
    encoded_df = encode_transactions(transactions)
    print(f"  Encoded shape: {encoded_df.shape[0]:,} transactions x {encoded_df.shape[1]:,} items")

    print("\n>> Running mlxtend.fpgrowth ...")
    fp_rules, fp_time = mine_fpgrowth(encoded_df, min_support=MIN_SUPPORT, min_confidence=MIN_CONFIDENCE)

    print("\n>> Running mlxtend.apriori vs mlxtend.fpgrowth runtime benchmark ...")
    _, ap_time = mine_apriori(encoded_df, min_support=0.07, min_confidence=MIN_CONFIDENCE, max_len=3)
    _, fp_time_comp = mine_fpgrowth(encoded_df, min_support=0.07, min_confidence=MIN_CONFIDENCE, max_len=3, verbose=False)

    if fp_time_comp > 0:
        print(f"\n  [benchmark at s=0.07] FP-Growth: {fp_time_comp:.2f}s vs Apriori: {ap_time:.2f}s (Speedup: {ap_time/fp_time_comp:.1f}x)")

    global_rules = fp_rules

    # Filter out rules with only-popular consequents
    popular_ids = set(get_popular_movies(train_ratings, POPULARITY_TOP_N))
    global_rules_filtered = filter_popular_consequents(global_rules, popular_ids)

    rules_summary(global_rules_filtered, movies)

    # -- Step 5: Build recommenders ----------------------------------------
    print("\n>> Step 5: Building recommenders ...")
    pop_rec = PopularityRecommender(train_ratings, top_n=200)
    global_arm_rec = ARMRecommender(global_rules_filtered, train_ratings)

    # -- Step 6: Initial evaluation (Global ARM vs. Popularity) ------------
    print("\n>> Step 6: Initial evaluation (Global ARM vs. Popularity) ...")
    compare_recommenders(
        {"Popularity": pop_rec, "Global ARM": global_arm_rec},
        ground_truth,
        k=EVAL_K,
        save_plot=False,
    )

    # -- Step 7: User embeddings via sklearn NMF ---------------------------
    print("\n>> Step 7: Computing user embeddings with scikit-learn ...")
    rating_matrix, user_ids, movie_ids, uid_to_idx, mid_to_idx = build_rating_matrix(train_ratings)
    user_embeddings = compute_user_embeddings(rating_matrix, method="nmf")

    # -- Step 8: Cluster users with sklearn KMeans -------------------------
    print("\n>> Step 8: Clustering users ...")
    k_analysis = find_optimal_k(user_embeddings)
    best_k = k_analysis["best_k"]
    print(f"  Using optimal k={best_k} from silhouette score")

    labels, km_model, scaler = cluster_users(user_embeddings, n_clusters=best_k)

    cluster_genre_profiles(labels, user_ids, train_ratings, movies)
    seed_stability_check(user_embeddings, best_k)

    user_cluster_map = {uid: int(labels[i]) for i, uid in enumerate(user_ids)}

    # -- Step 9: Per-cluster FP-Growth -------------------------------------
    print("\n>> Step 9: Per-cluster FP-Growth ...")
    cluster_rules = {}
    for cid in range(best_k):
        cluster_user_ids = {uid for uid, c in user_cluster_map.items() if c == cid}
        cluster_baskets = train_baskets[train_baskets["userId"].isin(cluster_user_ids)]

        if len(cluster_baskets) < 10:
            print(f"  Cluster {cid}: too few baskets ({len(cluster_baskets)}), skipping")
            cluster_rules[cid] = pd.DataFrame()
            continue

        cluster_txns = baskets_to_transactions(cluster_baskets)
        cluster_encoded = encode_transactions(cluster_txns)

        relative_support = max(
            MIN_SUPPORT * 0.5,
            min(MIN_SUPPORT * (len(train_baskets) / len(cluster_baskets)), 0.15)
        )

        print(f"\n  Cluster {cid} ({len(cluster_baskets)} baskets, relative_support={relative_support:.4f}):")
        c_rules, _ = mine_fpgrowth(
            cluster_encoded,
            min_support=relative_support,
            min_confidence=MIN_CONFIDENCE,
            verbose=True,
        )
        c_rules = filter_popular_consequents(c_rules, popular_ids)
        cluster_rules[cid] = c_rules

    # -- Step 10: Full evaluation ------------------------------------------
    print("\n>> Step 10: Full evaluation ...")

    cluster_arm_rec = ClusterARMRecommender(
        cluster_rules, global_rules_filtered, train_ratings, user_cluster_map
    )

    # Random-groups control
    random_cluster_map = random_groups_control(train_ratings, user_ids, best_k)
    random_cluster_rules = {}
    for cid in range(best_k):
        random_user_ids = {uid for uid, c in random_cluster_map.items() if c == cid}
        random_baskets = train_baskets[train_baskets["userId"].isin(random_user_ids)]
        if len(random_baskets) < 10:
            random_cluster_rules[cid] = pd.DataFrame()
            continue
        random_txns = baskets_to_transactions(random_baskets)
        random_encoded = encode_transactions(random_txns)
        relative_support = max(
            MIN_SUPPORT * 0.5,
            min(MIN_SUPPORT * (len(train_baskets) / len(random_baskets)), 0.15)
        )
        r_rules, _ = mine_fpgrowth(
            random_encoded, min_support=relative_support,
            min_confidence=MIN_CONFIDENCE, verbose=False,
        )
        r_rules = filter_popular_consequents(r_rules, popular_ids)
        random_cluster_rules[cid] = r_rules

    random_arm_rec = ClusterARMRecommender(
        random_cluster_rules, global_rules_filtered, train_ratings, random_cluster_map
    )

    all_results = compare_recommenders(
        {
            "Popularity": pop_rec,
            "Global ARM": global_arm_rec,
            "Cluster ARM": cluster_arm_rec,
            "Random-Groups ARM": random_arm_rec,
        },
        ground_truth,
        k=EVAL_K,
        save_plot=True,
    )

    results_path = os.path.join(RESULTS_DIR, "results.csv")
    all_results.to_csv(results_path, index=False)
    print(f"\n[main] Results saved to {results_path}")

    print("\n" + "=" * 70)
    print("  Pipeline complete!")
    print("=" * 70)

    return all_results


if __name__ == "__main__":
    main()
