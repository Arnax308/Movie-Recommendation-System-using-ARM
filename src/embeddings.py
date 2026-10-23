"""
User embeddings via scikit-learn (NMF / TruncatedSVD).
"""
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import NMF, TruncatedSVD

from src.config import EMBEDDING_DIM, ALS_MAX_ITER, RANDOM_STATE


def build_rating_matrix(ratings: pd.DataFrame):
    """
    Build a sparse user-movie rating matrix.

    Returns:
        (sparse_matrix, user_ids, movie_ids, user_id_to_idx, movie_id_to_idx)
    """
    user_ids = sorted(ratings["userId"].unique())
    movie_ids = sorted(ratings["movieId"].unique())
    user_id_to_idx = {uid: i for i, uid in enumerate(user_ids)}
    movie_id_to_idx = {mid: i for i, mid in enumerate(movie_ids)}

    rows = ratings["userId"].map(user_id_to_idx).values
    cols = ratings["movieId"].map(movie_id_to_idx).values
    vals = ratings["rating"].values

    matrix = csr_matrix((vals, (rows, cols)), shape=(len(user_ids), len(movie_ids)))

    print(f"[embeddings] Rating matrix: {matrix.shape[0]} users x {matrix.shape[1]} movies, "
          f"{matrix.nnz:,} nonzero entries")
    return matrix, user_ids, movie_ids, user_id_to_idx, movie_id_to_idx


def compute_user_embeddings(
    rating_matrix,
    n_components: int = EMBEDDING_DIM,
    method: str = "nmf",
    max_iter: int = ALS_MAX_ITER,
    random_state: int = RANDOM_STATE,
) -> np.ndarray:
    """
    Compute user latent embeddings using scikit-learn NMF or TruncatedSVD.

    Args:
        rating_matrix: sparse user-movie matrix
        n_components: latent dimension
        method: 'nmf' (non-negative) or 'svd' (mean-centered TruncatedSVD)
        max_iter: maximum iterations
        random_state: reproducibility seed

    Returns:
        user_embeddings: (n_users, n_components) array
    """
    if method == "nmf":
        print(f"[embeddings] Computing sklearn.decomposition.NMF (dim={n_components}, max_iter={max_iter}) ...")
        model = NMF(
            n_components=n_components,
            init="nndsvda",
            max_iter=max_iter,
            random_state=random_state,
        )
        embeddings = model.fit_transform(rating_matrix)
        print(f"[embeddings] NMF reconstruction error: {model.reconstruction_err_:.2f}")
    elif method == "svd":
        print(f"[embeddings] Computing sklearn.decomposition.TruncatedSVD (dim={n_components}) ...")
        model = TruncatedSVD(n_components=n_components, random_state=random_state)
        embeddings = model.fit_transform(rating_matrix)
        print(f"[embeddings] SVD explained variance ratio sum: {model.explained_variance_ratio_.sum():.4f}")
    else:
        raise ValueError(f"Unknown embedding method: {method}")

    print(f"[embeddings] User embeddings shape: {embeddings.shape}")
    return embeddings
