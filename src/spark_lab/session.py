"""Spark session and MovieLens loading shared by every page of the UI."""
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Workers must run the same interpreter as the driver (required on Windows).
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

from pyspark import cloudpickle  # noqa: E402
from pyspark.sql import SparkSession, functions as F  # noqa: E402

from src.config import DATASET_DIR, RATING_THRESHOLD  # noqa: E402
from src.data_loader import download_dataset  # noqa: E402

# Windows has no fork(), so every Spark task starts a fresh Python process (~0.75 s each);
# fewer partitions means fewer of those. See the notebook's setup section.
NUM_PARTITIONS = 2 if os.name == "nt" else 8
SEED = 42
# MovieLens-small fits comfortably in 1 GB. Keep the default small so the app also runs on
# hosts with ~2-3 GB of RAM (e.g. Streamlit Community Cloud); override with SPARK_DRIVER_MEMORY.
DRIVER_MEMORY = os.environ.get("SPARK_DRIVER_MEMORY", "1g")


def _ship_by_value():
    """Pickle this package's functions by value, so Spark workers never need to import `src`."""
    import src.spark_lab.itemsets as itemsets
    cloudpickle.register_pickle_by_value(itemsets)


def get_spark():
    _ship_by_value()
    spark = (SparkSession.builder
             .master("local[*,4]")       # all cores; retry a failed task up to 4 times
             .appName("BigData-Algorithm-Lab")
             .config("spark.driver.memory", DRIVER_MEMORY)
             .config("spark.driver.extraJavaOptions", "-Xss16m")
             .config("spark.sql.shuffle.partitions", str(NUM_PARTITIONS))
             .config("spark.default.parallelism", str(NUM_PARTITIONS))
             .config("spark.ui.showConsoleProgress", "false")
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    return spark


@dataclass
class MovieLens:
    ratings: object          # Spark DataFrame: userId, movieId, rating, timestamp
    movies: object           # Spark DataFrame: movieId, title, genres
    baskets_df: object       # Spark DataFrame: userId, items (movies rated >= 4)
    transactions: object     # RDD[frozenset[int]]
    n_tx: int
    titles: dict             # movieId -> title
    n_ratings: int
    n_users: int
    n_movies: int
    basket_sizes: np.ndarray


def load_movielens(spark) -> MovieLens:
    download_dataset()
    data_dir = Path(DATASET_DIR)
    ratings = (spark.read.csv(str(data_dir / "ratings.csv"), header=True, inferSchema=True)
               .select("userId", "movieId", "rating", "timestamp").cache())
    movies = spark.read.csv(str(data_dir / "movies.csv"), header=True, inferSchema=True,
                            quote='"', escape='"').cache()
    baskets_df = (ratings.filter(F.col("rating") >= RATING_THRESHOLD)
                  .groupBy("userId")
                  .agg(F.sort_array(F.collect_set("movieId")).alias("items"))
                  .repartition(NUM_PARTITIONS)
                  .cache())
    transactions = baskets_df.rdd.map(lambda r: frozenset(r["items"])).cache()
    sizes = np.array(transactions.map(len).collect())
    return MovieLens(
        ratings=ratings, movies=movies, baskets_df=baskets_df, transactions=transactions,
        n_tx=len(sizes), titles=dict(movies.select("movieId", "title").rdd.map(tuple).collect()),
        n_ratings=ratings.count(), n_users=ratings.select("userId").distinct().count(),
        n_movies=movies.count(), basket_sizes=sizes)
