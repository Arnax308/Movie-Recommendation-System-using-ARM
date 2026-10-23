"""
Basket construction and train/test splitting.

Basket = set of movieIds that a user rated >= RATING_THRESHOLD.
Split is time-based: for each user, the earliest TRAIN_RATIO fraction
of ratings become training data, the rest become test.
"""
import pandas as pd
from typing import Tuple

from src.config import RATING_THRESHOLD, TRAIN_RATIO


def time_based_split(
    ratings: pd.DataFrame, train_ratio: float = TRAIN_RATIO
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split ratings into train/test by timestamp per user.

    For each user, sort by timestamp, take the first `train_ratio` fraction
    as training, the rest as test. This avoids future-leakage.

    Returns:
        (train_ratings, test_ratings) DataFrames
    """
    ratings = ratings.sort_values(["userId", "timestamp"])

    train_parts = []
    test_parts = []

    for uid, group in ratings.groupby("userId"):
        n = len(group)
        split_idx = max(1, int(n * train_ratio))  # At least 1 in train
        train_parts.append(group.iloc[:split_idx])
        if split_idx < n:
            test_parts.append(group.iloc[split_idx:])

    train = pd.concat(train_parts, ignore_index=True)
    test = pd.concat(test_parts, ignore_index=True) if test_parts else pd.DataFrame(
        columns=ratings.columns
    )

    print(f"[baskets] Time-based split: {len(train):,} train, {len(test):,} test ratings")
    return train, test


def build_baskets(
    ratings: pd.DataFrame, threshold: float = RATING_THRESHOLD
) -> pd.DataFrame:
    """
    Build user baskets from ratings.

    Each basket is a frozenset of movieIds the user rated >= threshold.

    Returns:
        DataFrame with columns ['userId', 'basket'] where basket is a frozenset.
    """
    liked = ratings[ratings["rating"] >= threshold]
    baskets = (
        liked.groupby("userId")["movieId"]
        .apply(frozenset)
        .reset_index()
        .rename(columns={"movieId": "basket"})
    )
    # Filter out users with fewer than 2 movies (can't form rules)
    baskets = baskets[baskets["basket"].apply(len) >= 2].reset_index(drop=True)

    print(f"[baskets] Built {len(baskets):,} baskets (threshold >= {threshold})")
    print(f"[baskets] Basket sizes: min={baskets['basket'].apply(len).min()}, "
          f"median={baskets['basket'].apply(len).median():.0f}, "
          f"max={baskets['basket'].apply(len).max()}")
    return baskets


def baskets_to_transactions(baskets: pd.DataFrame) -> list:
    """Convert basket DataFrame to list-of-lists for mlxtend."""
    return [list(b) for b in baskets["basket"]]


def build_test_ground_truth(
    test_ratings: pd.DataFrame, threshold: float = RATING_THRESHOLD
) -> dict:
    """
    Build ground truth for evaluation: for each user, the set of movieIds
    they liked (rated >= threshold) in the test period.

    Returns:
        dict: {userId: set(movieIds)}
    """
    liked = test_ratings[test_ratings["rating"] >= threshold]
    truth = liked.groupby("userId")["movieId"].apply(set).to_dict()
    print(f"[baskets] Test ground truth: {len(truth):,} users with liked test movies")
    return truth
