"""
Recommendation engines:
  1. Popularity baseline
  2. Global ARM recommender (mlxtend rules DataFrame)
  3. Cluster-wise ARM recommender
"""
import pandas as pd
from collections import defaultdict

from src.config import EVAL_K, TOP_K_RULES


def get_popular_movies(
    train_ratings: pd.DataFrame, top_n: int = 100
) -> list:
    """Return the top_n most-rated movies in the training set."""
    counts = train_ratings.groupby("movieId").size().sort_values(ascending=False)
    return counts.head(top_n).index.tolist()


class PopularityRecommender:
    """Recommend the most popular movies the user hasn't seen yet."""

    def __init__(self, train_ratings: pd.DataFrame, top_n: int = 200):
        self.popular = get_popular_movies(train_ratings, top_n)
        self.user_seen = train_ratings.groupby("userId")["movieId"].apply(set).to_dict()
        print(f"[baseline] Popularity recommender initialized with top-{top_n} movies")

    def recommend(self, user_id: int, k: int = EVAL_K) -> list:
        seen = self.user_seen.get(user_id, set())
        recs = [m for m in self.popular if m not in seen]
        return recs[:k]


class ARMRecommender:
    """
    Recommend movies using association rules (mlxtend DataFrame).

    Given a user's liked movies (antecedent candidates), find matching rules,
    rank by lift, and return top-k consequent movies not already seen.
    """

    def __init__(self, rules: pd.DataFrame, train_ratings: pd.DataFrame):
        """
        Args:
            rules: DataFrame with 'antecedents', 'consequents', 'lift', 'confidence'
            train_ratings: training ratings to determine user viewing history
        """
        self.rules = rules.copy() if not rules.empty else pd.DataFrame()
        self.user_seen = train_ratings.groupby("userId")["movieId"].apply(set).to_dict()

        # Convert to lightweight list of tuples: (antecedents, consequents, lift)
        if not self.rules.empty:
            self.rule_tuples = [
                (set(row.antecedents), list(row.consequents), float(row.lift))
                for row in self.rules.itertuples(index=False)
            ]
        else:
            self.rule_tuples = []

        # Pre-index rules by antecedent items for fast subset filtering
        self._rule_index = defaultdict(list)
        for idx, (ant, _, _) in enumerate(self.rule_tuples):
            for item in ant:
                self._rule_index[item].append(idx)

        print(f"[recommender] ARM recommender initialized with {len(self.rule_tuples):,} rules")

    def recommend(self, user_id: int, k: int = EVAL_K) -> list:
        """Recommend top-k movies for a user based on lift-ranked matching rules."""
        if not self.rule_tuples:
            return []

        basket = self.user_seen.get(user_id, set())
        if not basket:
            return []

        # Find candidate rule indices
        candidate_idxs = set()
        for item in basket:
            candidate_idxs.update(self._rule_index.get(item, []))

        # Check antecedent is strict subset of user's basket
        matched = []
        for idx in candidate_idxs:
            ant, cons, lift = self.rule_tuples[idx]
            if ant.issubset(basket):
                matched.append((cons, lift))

        if not matched:
            return []

        # Sort matched rules by lift descending
        matched.sort(key=lambda r: r[1], reverse=True)

        # Collect unseen consequent movies
        recs = []
        seen_recs = set()
        for cons, _ in matched[:TOP_K_RULES * 5]:
            for movie in cons:
                if movie not in basket and movie not in seen_recs:
                    recs.append(movie)
                    seen_recs.add(movie)
                    if len(recs) >= k:
                        return recs

        return recs


class ClusterARMRecommender:
    """
    Route each user to their cluster's ARM recommender.
    Falls back to global ARM if cluster has no matching rules.
    """

    def __init__(
        self,
        cluster_rules: dict,
        global_rules: pd.DataFrame,
        train_ratings: pd.DataFrame,
        user_cluster_map: dict,
    ):
        """
        Args:
            cluster_rules: {cluster_id: rules_df}
            global_rules: global ARM rules DataFrame (fallback)
            train_ratings: training ratings
            user_cluster_map: {userId: cluster_id}
        """
        self.user_cluster_map = user_cluster_map
        self.cluster_recs = {}
        for cid, rules_df in cluster_rules.items():
            if not rules_df.empty:
                self.cluster_recs[cid] = ARMRecommender(rules_df, train_ratings)
            else:
                print(f"[cluster-arm] Cluster {cid} has no rules, will use global fallback")

        self.global_rec = ARMRecommender(global_rules, train_ratings)
        print(f"[cluster-arm] Cluster ARM recommender: {len(self.cluster_recs)} "
              f"cluster recommenders + global fallback")

    def recommend(self, user_id: int, k: int = EVAL_K) -> list:
        cid = self.user_cluster_map.get(user_id)
        if cid is not None and cid in self.cluster_recs:
            recs = self.cluster_recs[cid].recommend(user_id, k)
            if recs:
                return recs
        return self.global_rec.recommend(user_id, k)
