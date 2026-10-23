"""
Download MovieLens dataset and load into pandas DataFrames.
"""
import os
import zipfile
import requests
import pandas as pd
from tqdm import tqdm

from src.config import DATASET_URL, DATASET_DIR, DATA_DIR, DATASET


def download_dataset():
    """Download and extract the MovieLens dataset if not already present."""
    if os.path.exists(DATASET_DIR) and os.listdir(DATASET_DIR):
        print(f"[data_loader] Dataset already exists at {DATASET_DIR}")
        return

    zip_path = os.path.join(DATA_DIR, f"{DATASET}.zip")

    if not os.path.exists(zip_path):
        print(f"[data_loader] Downloading {DATASET_URL} ...")
        resp = requests.get(DATASET_URL, stream=True)
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        with open(zip_path, "wb") as f, tqdm(
            total=total, unit="B", unit_scale=True, desc=DATASET
        ) as bar:
            for chunk in resp.iter_content(chunk_size=8192):
                f.write(chunk)
                bar.update(len(chunk))

    print(f"[data_loader] Extracting to {DATA_DIR} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(DATA_DIR)

    os.remove(zip_path)
    print(f"[data_loader] Done. Files in {DATASET_DIR}")


def load_ratings() -> pd.DataFrame:
    """Load ratings.csv -> DataFrame[userId, movieId, rating, timestamp]."""
    path = os.path.join(DATASET_DIR, "ratings.csv")
    df = pd.read_csv(path)
    df.columns = ["userId", "movieId", "rating", "timestamp"]
    return df


def load_movies() -> pd.DataFrame:
    """Load movies.csv -> DataFrame[movieId, title, genres]."""
    path = os.path.join(DATASET_DIR, "movies.csv")
    df = pd.read_csv(path)
    df.columns = ["movieId", "title", "genres"]
    return df


def load_tags() -> pd.DataFrame:
    """Load tags.csv if available."""
    path = os.path.join(DATASET_DIR, "tags.csv")
    if not os.path.exists(path):
        return pd.DataFrame(columns=["userId", "movieId", "tag", "timestamp"])
    df = pd.read_csv(path)
    df.columns = ["userId", "movieId", "tag", "timestamp"]
    return df


def print_data_summary(ratings: pd.DataFrame, movies: pd.DataFrame):
    """Print basic statistics about the dataset."""
    print(f"\n{'='*60}")
    print(f"  Dataset Summary: {DATASET}")
    print(f"{'='*60}")
    print(f"  Ratings:  {len(ratings):>10,}")
    print(f"  Users:    {ratings['userId'].nunique():>10,}")
    print(f"  Movies:   {ratings['movieId'].nunique():>10,}")
    print(f"  Sparsity: {1 - len(ratings) / (ratings['userId'].nunique() * ratings['movieId'].nunique()):>10.4%}")
    print(f"  Rating range: {ratings['rating'].min()} - {ratings['rating'].max()}")
    print(f"  Mean rating:  {ratings['rating'].mean():.2f}")
    print(f"{'='*60}\n")
