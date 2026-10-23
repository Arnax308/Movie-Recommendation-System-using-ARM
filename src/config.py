"""
Configuration: paths, thresholds, hyperparameters.
All tunables in one place.
"""
import os

# -- Paths ------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")

# Dataset selection: "ml-latest-small" for prototype, "ml-25m" for full run
DATASET = "ml-latest-small"
DATASET_URL = f"https://files.grouplens.org/datasets/movielens/{DATASET}.zip"
DATASET_DIR = os.path.join(DATA_DIR, DATASET)

# -- Basket construction ---------------------------------------------------
RATING_THRESHOLD = 4.0  # Only movies rated >= this go into baskets

# -- Train/test split -----------------------------------------------------
TRAIN_RATIO = 0.80  # Time-based: earliest 80% of each user's ratings

# -- FP-Growth / Apriori --------------------------------------------------
MIN_SUPPORT = 0.04       # Global FP-Growth minimum support
MIN_CONFIDENCE = 0.25    # Minimum confidence for rules
MIN_LIFT = 1.0           # Only keep rules with lift > 1
MAX_ANTECEDENT_LEN = 3   # Cap antecedent size for tractability
TOP_K_RULES = 10         # Rules to consider per recommendation

# -- Popularity baseline --------------------------------------------------
POPULARITY_TOP_N = 100   # Filter rules whose consequent is in top-N popular

# -- ALS / NMF embeddings -------------------------------------------------
EMBEDDING_DIM = 30       # Latent factor dimension
ALS_MAX_ITER = 80        # ALS iterations (or NMF for prototype)
ALS_REG = 0.1            # Regularization

# -- Clustering ------------------------------------------------------------
K_RANGE = range(3, 8)    # Range of k to try for elbow/silhouette
N_CLUSTERS = 5           # Default k (overridden by elbow analysis)
RANDOM_STATE = 42        # Reproducibility

# -- Evaluation ------------------------------------------------------------
EVAL_K = 10              # Hit Rate@K, Precision@K

# -- Ensure directories exist ---------------------------------------------
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)
