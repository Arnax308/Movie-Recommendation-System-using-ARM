"""Decision trees on Spark: "will this user like this movie?" (rating >= 4) on MovieLens.

Features per (user, movie) pair: smoothed user / movie statistics computed on the training split
only (leave-one-out on the training rows themselves), release year and 19 genre flags.
"""
import re
import time
from dataclasses import dataclass

import pandas as pd
from pyspark.ml.classification import (DecisionTreeClassifier, GBTClassifier, LogisticRegression,
                                       RandomForestClassifier)
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator
from pyspark.ml.feature import VectorAssembler
from pyspark.sql import functions as F

from src.config import RATING_THRESHOLD
from src.spark_lab.session import SEED

PRIOR = 5.0   # pseudo-ratings pulling sparse users / movies towards the global mean

# rank by P(liked): Spark trees put raw leaf class *counts* in rawPrediction
# (built on demand: evaluators need a running SparkContext)
def _auc(p):
    return BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="probability",
                                         metricName="areaUnderROC").evaluate(p)


def _multi(p, metric):
    return MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction",
                                             metricName=metric).evaluate(p)


@dataclass
class TreeData:
    train: object
    val: object
    test: object
    feature_names: list
    featurize: object           # (DataFrame of userId, movieId[, rating, label]) -> features
    rows: dict                  # split name -> row count


def _gcol(g):
    return "g_" + g.replace("-", "_").replace("'", "").replace(" ", "_")


def build_tree_data(ratings, movies) -> TreeData:
    genres = sorted(r[0] for r in movies.select(F.explode(F.split("genres", r"\|")).alias("g")).distinct().collect()
                    if r[0] != "(no genres listed)")
    content = movies.select(
        "movieId",
        F.regexp_extract("title", r"\((\d{4})\)\s*$", 1).try_cast("int").alias("year"),
        *[F.array_contains(F.split("genres", r"\|"), g).cast("int").alias(_gcol(g)) for g in genres])
    content = content.fillna({"year": int(content.approxQuantile("year", [0.5], 0.01)[0])})

    data = ratings.withColumn("label", (F.col("rating") >= RATING_THRESHOLD).cast("double"))
    train, val, test = data.randomSplit([0.70, 0.15, 0.15], seed=SEED)
    glob = train.agg(F.avg("rating").alias("m"), F.avg("label").alias("l")).first()
    g_mean, g_like = glob["m"], glob["l"]

    def side(key, p):
        return train.groupBy(key).agg(F.sum("rating").alias(f"{p}_sum"), F.sum("label").alias(f"{p}_likes"),
                                      F.count("*").alias(f"{p}_cnt"))
    u_stats, m_stats = side("userId", "u"), side("movieId", "m")

    feats = ["u_mean", "u_like_rate", "u_n", "m_mean", "m_like_rate", "m_n", "year"] + [_gcol(g) for g in genres]
    names = ["user mean rating", "user like-rate", "user #ratings", "movie mean rating",
             "movie like-rate", "movie #ratings", "release year"] + [f"genre: {g}" for g in genres]
    assembler = VectorAssembler(inputCols=feats, outputCol="features")

    def featurize(df, leave_one_out=False):
        own_r = F.col("rating") if leave_one_out else F.lit(0.0)
        own_l = F.col("label") if leave_one_out else F.lit(0.0)
        own_n = 1 if leave_one_out else 0
        df = (df.join(u_stats, "userId", "left").join(m_stats, "movieId", "left")
                .fillna(0, subset=["u_sum", "u_likes", "u_cnt", "m_sum", "m_likes", "m_cnt"])
                .join(content, "movieId", "left"))
        for p in ["u", "m"]:
            n = F.col(f"{p}_cnt") - own_n
            df = (df.withColumn(f"{p}_mean", (F.col(f"{p}_sum") - own_r + PRIOR * g_mean) / (n + PRIOR))
                    .withColumn(f"{p}_like_rate", (F.col(f"{p}_likes") - own_l + PRIOR * g_like) / (n + PRIOR))
                    .withColumn(f"{p}_n", n.cast("double")))
        return assembler.transform(df)

    cols = ["features", "label"]
    tr = featurize(train, True).select(*cols).cache()
    va = featurize(val).select(*cols).cache()
    te = featurize(test).select(*cols).cache()
    return TreeData(tr, va, te, names, featurize, {"train": tr.count(), "validation": va.count(), "test": te.count()})


def train_tree(td: TreeData, impurity, depth):
    t0 = time.perf_counter()
    model = DecisionTreeClassifier(featuresCol="features", labelCol="label", maxDepth=depth,
                                   impurity=impurity, maxBins=64, seed=SEED).fit(td.train)
    secs = time.perf_counter() - t0
    scores = {}
    for split, df in [("train", td.train), ("validation", td.val), ("test", td.test)]:
        p = model.transform(df)
        scores[split] = dict(auc=_auc(p), accuracy=_multi(p, "accuracy"), f1=_multi(p, "f1"))
    return model, scores, secs


def confusion(model, df):
    cm = (model.transform(df).groupBy("label", "prediction").count().toPandas()
          .pivot(index="label", columns="prediction", values="count")
          .reindex(index=[0.0, 1.0], columns=[0.0, 1.0]).fillna(0).astype(int))
    cm.index = ["actual: not liked", "actual: liked"]
    cm.columns = ["predicted: not liked", "predicted: liked"]
    return cm


def importances(model, names):
    return pd.Series(model.featureImportances.toArray(), index=names).sort_values(ascending=False)


def readable_tree(model, names):
    return re.sub(r"feature (\d+)", lambda m: names[int(m.group(1))], model.toDebugString)


def depth_sweep(td: TreeData, depths, impurities=("gini", "entropy")):
    rows = []
    for imp in impurities:
        for d in depths:
            model, scores, secs = train_tree(td, imp, d)
            rows.append(dict(impurity=imp, depth=d, nodes=model.numNodes, seconds=secs,
                             train_auc=scores["train"]["auc"], val_auc=scores["validation"]["auc"]))
    return pd.DataFrame(rows)


def compare_models(td: TreeData, impurity, depth):
    models = {
        f"Decision Tree ({impurity}, depth {depth})": DecisionTreeClassifier(maxDepth=depth, impurity=impurity, maxBins=64, seed=SEED),
        "Random Forest (50 trees)": RandomForestClassifier(numTrees=50, maxDepth=depth, maxBins=64, seed=SEED),
        "Gradient-Boosted Trees (30 iters)": GBTClassifier(maxIter=30, maxDepth=5, maxBins=64, seed=SEED),
        "Logistic Regression": LogisticRegression(maxIter=100, regParam=0.01),
    }
    rows = []
    for name, est in models.items():
        t0 = time.perf_counter()
        m = est.setFeaturesCol("features").setLabelCol("label").fit(td.train)
        secs = time.perf_counter() - t0
        p = m.transform(td.test)
        rows.append(dict(model=name, test_auc=_auc(p), test_accuracy=_multi(p, "accuracy"),
                         test_f1=_multi(p, "f1"), train_seconds=secs))
    return pd.DataFrame(rows)


def predict_pairs(spark, td: TreeData, model, user_id, movie_ids):
    """P(liked) for one user and a list of movies."""
    pairs = spark.createDataFrame([(int(user_id), int(m)) for m in movie_ids], ["userId", "movieId"])
    p = model.transform(td.featurize(pairs)).select("movieId", "probability").toPandas()
    p["p_like"] = p.pop("probability").apply(lambda v: float(v[1]))
    return p.set_index("movieId")["p_like"]
