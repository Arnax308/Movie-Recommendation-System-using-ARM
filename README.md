# Movie Recommendation System using Association Rule Mining

> Does segmenting users into taste clusters before mining association rules produce better recommendations than a single global model?

This project builds and evaluates a movie recommendation pipeline that combines **Association Rule Mining (ARM)** with **user taste clustering**. Rules are mined per-cluster using FP-Growth, and recommendations are compared against popularity baselines, global ARM, and a random-groups control.

---

## Pipeline

```
MovieLens Ratings
       │
       ▼
[1] Temporal Train/Test Split (80/20 per user, no leakage)
       │
       ├──────────────────────────────────────┐
       ▼                                      ▼
[2] Basket Construction              [4] Sparse User-Movie Matrix
    (movies rated ≥ 4.0)                      │
       │                                      ▼
       ▼                             [5] NMF Latent Embeddings (d=30)
[3] Global FP-Growth                          │
    ├─ Apriori runtime benchmark              ▼
    └─ Lift ranking +                [6] KMeans User Clustering
       blockbuster filtering             ├─ Elbow / Silhouette
       │                                 └─ Multi-seed ARI stability
       ├──────────────────────────────────────┘
       ▼
[7] Per-Cluster FP-Growth (relative support scaling)
       │
       ▼
[8] Evaluation: Hit Rate@10, Precision@10
    ├─ Popularity Baseline
    ├─ Global ARM
    ├─ Cluster-Wise ARM
    └─ Random-Groups Control
```

---

## Results (MovieLens Latest Small)

| Method | Hit Rate@10 | Precision@10 |
|:---|:---:|:---:|
| Popularity Baseline | 0.3226 | 0.0578 |
| Global ARM | 0.2855 | 0.0527 |
| Random-Groups Control | 0.2855 | 0.0527 |
| Cluster-Wise ARM | 0.2061 | 0.0506 |

**Key findings:**
- Partitioning ~600 users into clusters fragments support, causing sparse niche rules to fall below thresholds — cluster ARM underperforms on small data.
- The random-groups control produced zero cluster-specific rules, so all users fell back to global ARM — validating the experimental design.
- Blockbuster filtering removed ~96.5% of raw rules, isolating genuine taste affinities.
- Scaling to MovieLens 25M (with PySpark) would give clusters tens of thousands of users, restoring statistical power.

---

## Algorithm Comparison Assignment (PySpark)

[`algorithm_comparison.ipynb`](algorithm_comparison.ipynb) implements the syllabus algorithms on **Apache Spark (PySpark)** and compares them on MovieLens:

| Family | Algorithms | Implementation |
|:---|:---|:---|
| Frequent itemsets | Apriori, FP-Growth, ECLAT, Dynamic Itemset Counting | Apriori / ECLAT / DIC hand-written on Spark RDDs; FP-Growth from Spark MLlib. All verified against `mlxtend`. |
| Clustering | K-Means, Bisecting K-Means, Gaussian Mixture | Spark MLlib on Spark ALS user taste vectors |
| Classification | Decision Tree (Gini vs. Entropy, depth sweep) + RF / GBT / Logistic Regression baselines | Spark MLlib, "will this user like this movie?" |

The comparison covers runtime vs. support, database scans, candidates counted, DIC's block-count trade-off, scaling with data volume, silhouette / cluster agreement, and train-vs-validation AUC. The notebook also explains why PySpark was chosen over Pydoop.

### Interactive UI

`app.py` is a Streamlit app that runs the same algorithms live on Spark:

| Page | What it does |
|:---|:---|
| Frequent itemsets | Run any of the four miners at a chosen support, check them against `mlxtend`, compare time / scans / candidates, browse itemsets and association rules, and build a runtime-vs-support chart from your runs |
| Rule recommender | Pick movies you like and get recommendations from FP-Growth rules |
| Clustering | K-Means / Bisecting K-Means / GMM on ALS taste vectors: PCA scatter, cluster sizes, genre heat map, ARI agreement, silhouette sweep |
| Decision tree | Train a tree at any depth and impurity, see the confusion matrix and feature importances, read the tree, sweep depth to watch overfitting, compare with RF / GBT / LR, and score user × movie pairs |

The app imports the Spark code from `src/spark_lab/` (the notebook keeps its own inline copy, as the assignment asks for one self-contained notebook).

---

## Project Structure

```
├── algorithm_comparison.ipynb # PySpark algorithm comparison assignment (pre-executed)
├── app.py                    # Streamlit UI for the algorithm comparison
├── ui/                       # One module per UI page + shared chart helpers
├── movie_recommender.ipynb   # Interactive notebook walkthrough (pre-executed with outputs)
├── main.py                   # CLI pipeline runner
├── src/
│   ├── config.py             # Hyperparameters and paths
│   ├── data_loader.py        # Dataset download and loading
│   ├── baskets.py            # Basket construction and temporal split
│   ├── fpgrowth_mining.py    # FP-Growth and Apriori via mlxtend
│   ├── embeddings.py         # NMF user embeddings
│   ├── clustering.py         # KMeans with elbow/silhouette diagnostics
│   ├── recommender.py        # Popularity, Global ARM, Cluster ARM recommenders
│   ├── evaluation.py         # Hit Rate@K, Precision@K, comparison plots
│   └── spark_lab/            # PySpark Apriori / FP-Growth / ECLAT / DIC, clustering, decision trees
├── requirements.txt
└── .gitignore
```

---

## Getting Started

### Prerequisites

- Python 3.10–3.13
- pip
- Java 17+ (for PySpark; `java -version` should work)

### Installation

```bash
git clone https://github.com/Arnax308/Movie-Recommendation-System-using-ARM.git
cd Movie-Recommendation-System-using-ARM
python -m venv .venv
source .venv/bin/activate        # Linux/macOS
# .venv\Scripts\activate         # Windows
pip install -r requirements.txt
```

### Run

**Notebook** — open `movie_recommender.ipynb` in Jupyter or VS Code. All cells are pre-executed with embedded plots and tables.

**Algorithm comparison** — open `algorithm_comparison.ipynb` and select the `.venv` interpreter as the kernel. A full re-run takes about 20 minutes on a laptop. On Windows, PySpark starts a new Python process for every task, so the notebook deliberately uses 2 partitions there (explained in its setup section).

**UI** — start the Streamlit app (opens at http://localhost:8501):

```bash
streamlit run app.py
```

The first visit to each page takes 15–30 s while Spark starts and prepares data; after that, results are cached. DIC is the slow miner (30 s to a few minutes, depending on support).

To host the UI on **Streamlit Community Cloud**, deploy this repo with `app.py` as the main file and Python 3.12. `packages.txt` installs Java (17 or newer, which Spark 4 needs), and the MovieLens data downloads on first start. The Spark driver uses 1 GB by default; set the `SPARK_DRIVER_MEMORY` environment variable to change it.

**CLI** — run the full pipeline from the terminal:

```bash
python main.py
```

The dataset (`ml-latest-small`) is downloaded automatically on first run.

---

## Dataset

[MovieLens Latest Small](https://grouplens.org/datasets/movielens/) — 100,836 ratings across 9,742 movies by 610 users. Auto-downloaded into `data/` (gitignored).
