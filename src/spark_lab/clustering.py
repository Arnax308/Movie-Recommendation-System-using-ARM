"""User clustering on Spark: ALS taste vectors -> K-Means / Bisecting K-Means / Gaussian Mixture."""
import time

import numpy as np
import pandas as pd
from pyspark.ml.clustering import BisectingKMeans, GaussianMixture, KMeans
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.ml.feature import PCA, StandardScaler
from pyspark.ml.functions import array_to_vector
from pyspark.ml.recommendation import ALS
from pyspark.sql import functions as F

from src.config import RATING_THRESHOLD
from src.spark_lab.session import SEED

CLUSTERERS = {
    "K-Means": lambda k: KMeans(k=k, seed=SEED, featuresCol="features"),
    "Bisecting K-Means": lambda k: BisectingKMeans(k=k, seed=SEED, featuresCol="features"),
    "Gaussian Mixture": lambda k: GaussianMixture(k=k, seed=SEED, featuresCol="features"),
}


def user_taste_vectors(ratings, rank=20):
    """ALS user factors, scaled to unit variance but NOT mean-centred.

    Spark's Bisecting K-Means splits a cluster by nudging its centre proportionally to the
    centre's norm; on mean-centred data the root centre is ~0, so it never splits.
    """
    als = ALS(rank=rank, maxIter=10, regParam=0.1, userCol="userId", itemCol="movieId",
              ratingCol="rating", coldStartStrategy="drop", nonnegative=True, seed=SEED)
    model = als.fit(ratings)
    vecs = model.userFactors.select(F.col("id").alias("userId"), array_to_vector("features").alias("raw"))
    user_X = (StandardScaler(inputCol="raw", outputCol="features", withMean=False, withStd=True)
              .fit(vecs).transform(vecs).select("userId", "features").cache())
    pca = PCA(k=2, inputCol="features", outputCol="pc").fit(user_X)
    pcs = pca.transform(user_X).select("userId", "pc").toPandas().sort_values("userId").set_index("userId")
    pcs[["pc1", "pc2"]] = np.vstack(pcs.pop("pc").apply(lambda v: v.toArray()))
    return user_X, pcs


def cluster_users(user_X, algorithm, k):
    """Fit one clusterer; returns labels (pd.Series by userId), silhouette and seconds."""
    t0 = time.perf_counter()
    pred = CLUSTERERS[algorithm](k).fit(user_X).transform(user_X).cache()
    labels = (pred.select("userId", "prediction").toPandas()
              .sort_values("userId").set_index("userId")["prediction"])
    n_used = labels.nunique()
    sil = (ClusteringEvaluator(featuresCol="features", predictionCol="prediction", metricName="silhouette")
           .evaluate(pred) if n_used > 1 else float("nan"))
    pred.unpersist()
    return labels, sil, time.perf_counter() - t0


def genre_log_ratio(spark, ratings, movies, labels):
    """log2(cluster share of a genre among liked movies / overall share). Rows = clusters."""
    user_cluster = spark.createDataFrame(labels.rename("cluster").reset_index())
    liked = (ratings.filter(F.col("rating") >= RATING_THRESHOLD)
             .join(movies, "movieId")
             .withColumn("genre", F.explode(F.split("genres", r"\|")))
             .filter(F.col("genre") != "(no genres listed)")
             .join(user_cluster, "userId"))
    g = (liked.groupBy("cluster", "genre").count().toPandas()
         .pivot(index="cluster", columns="genre", values="count").fillna(0))
    share = g.div(g.sum(axis=1), axis=0)
    overall = g.sum() / g.values.sum()
    out = np.log2((share + 1e-9) / overall)
    return out[overall.sort_values(ascending=False).index]


def silhouette_sweep(user_X, ks, algorithms=tuple(CLUSTERERS)):
    rows = []
    for k in ks:
        for name in algorithms:
            labels, sil, secs = cluster_users(user_X, name, k)
            rows.append(dict(algorithm=name, k=k, silhouette=sil, seconds=secs,
                             clusters_used=labels.nunique()))
    return pd.DataFrame(rows)
