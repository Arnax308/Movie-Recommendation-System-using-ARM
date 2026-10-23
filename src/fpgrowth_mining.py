"""
Association Rule Mining using mlxtend (FP-Growth and Apriori).
"""
import time
import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import fpgrowth, apriori, association_rules

from src.config import MIN_SUPPORT, MIN_CONFIDENCE, MIN_LIFT, MAX_ANTECEDENT_LEN


def encode_transactions(transactions: list) -> pd.DataFrame:
    """
    One-hot encode transactions into a boolean DataFrame for mlxtend.

    Args:
        transactions: list of item lists (e.g. [[movieId1, movieId2], ...])

    Returns:
        pd.DataFrame: Boolean DataFrame where columns are movieIds.
    """
    te = TransactionEncoder()
    te_ary = te.fit(transactions).transform(transactions)
    df = pd.DataFrame(te_ary, columns=te.columns_)
    return df


def mine_fpgrowth(
    encoded_df: pd.DataFrame,
    min_support: float = MIN_SUPPORT,
    min_confidence: float = MIN_CONFIDENCE,
    min_lift: float = MIN_LIFT,
    max_len: int = MAX_ANTECEDENT_LEN + 1,
    verbose: bool = True,
) -> tuple:
    """
    Mine frequent itemsets and rules using mlxtend's fpgrowth.

    Returns:
        (rules_df, elapsed_seconds)
    """
    if verbose:
        print(f"[fpgrowth] Mining with mlxtend.fpgrowth: min_support={min_support:.4f}, "
              f"min_confidence={min_confidence:.2f}, max_len={max_len} ...")

    t0 = time.time()
    freq_items = fpgrowth(encoded_df, min_support=min_support, use_colnames=True, max_len=max_len)
    elapsed = time.time() - t0

    if freq_items.empty:
        if verbose:
            print("[fpgrowth] No frequent itemsets found!")
        return pd.DataFrame(), elapsed

    rules = association_rules(freq_items, metric="confidence", min_threshold=min_confidence)
    if not rules.empty and min_lift > 0:
        rules = rules[rules["lift"] >= min_lift]
    if not rules.empty and MAX_ANTECEDENT_LEN is not None:
        rules = rules[rules["antecedents"].apply(len) <= MAX_ANTECEDENT_LEN]

    rules = rules.sort_values("lift", ascending=False).reset_index(drop=True)

    if verbose:
        print(f"[fpgrowth] Found {len(freq_items):,} frequent itemsets, "
              f"{len(rules):,} rules in {elapsed:.2f}s")

    return rules, elapsed


def mine_apriori(
    encoded_df: pd.DataFrame,
    min_support: float = MIN_SUPPORT,
    min_confidence: float = MIN_CONFIDENCE,
    min_lift: float = MIN_LIFT,
    max_len: int = MAX_ANTECEDENT_LEN + 1,
    verbose: bool = True,
) -> tuple:
    """
    Mine frequent itemsets and rules using mlxtend's apriori.

    Returns:
        (rules_df, elapsed_seconds)
    """
    if verbose:
        print(f"[apriori] Mining with mlxtend.apriori: min_support={min_support:.4f}, "
              f"min_confidence={min_confidence:.2f}, max_len={max_len} ...")

    t0 = time.time()
    freq_items = apriori(encoded_df, min_support=min_support, use_colnames=True, max_len=max_len)
    elapsed = time.time() - t0

    if freq_items.empty:
        if verbose:
            print("[apriori] No frequent itemsets found!")
        return pd.DataFrame(), elapsed

    rules = association_rules(freq_items, metric="confidence", min_threshold=min_confidence)
    if not rules.empty and min_lift > 0:
        rules = rules[rules["lift"] >= min_lift]
    if not rules.empty and MAX_ANTECEDENT_LEN is not None:
        rules = rules[rules["antecedents"].apply(len) <= MAX_ANTECEDENT_LEN]

    rules = rules.sort_values("lift", ascending=False).reset_index(drop=True)

    if verbose:
        print(f"[apriori] Found {len(freq_items):,} frequent itemsets, "
              f"{len(rules):,} rules in {elapsed:.2f}s")

    return rules, elapsed


def filter_popular_consequents(rules: pd.DataFrame, popular_movie_ids: set) -> pd.DataFrame:
    """
    Remove rules whose consequent consists entirely of top popular movies.
    Prevents blockbuster domination.
    """
    if rules.empty:
        return rules

    mask = rules["consequents"].apply(
        lambda cs: not set(cs).issubset(popular_movie_ids)
    )
    filtered = rules[mask].reset_index(drop=True)
    removed = len(rules) - len(filtered)
    print(f"[mining] Removed {removed:,} rules with only-popular consequents "
          f"({len(filtered):,} remaining)")
    return filtered


def rules_summary(rules: pd.DataFrame, movies_df: pd.DataFrame, top_n: int = 10):
    """Display top rules with human-readable movie titles."""
    if rules.empty:
        print("[mining] No rules to display.")
        return

    title_map = movies_df.set_index("movieId")["title"].to_dict()

    print(f"\n{'='*80}")
    print(f"  Top {min(top_n, len(rules))} Association Rules (by lift)")
    print(f"{'='*80}")

    for idx, row in rules.head(top_n).iterrows():
        ant = ", ".join(title_map.get(m, str(m)) for m in row["antecedents"])
        con = ", ".join(title_map.get(m, str(m)) for m in row["consequents"])
        print(f"  {ant}")
        print(f"    -> {con}")
        print(f"    support={row['support']:.4f}  conf={row['confidence']:.3f}  lift={row['lift']:.2f}")
        print()
