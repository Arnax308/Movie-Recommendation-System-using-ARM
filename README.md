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

## Project Structure

```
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
│   └── evaluation.py         # Hit Rate@K, Precision@K, comparison plots
├── requirements.txt
└── .gitignore
```

---

## Getting Started

### Prerequisites

- Python 3.10+
- pip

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

**CLI** — run the full pipeline from the terminal:

```bash
python main.py
```

The dataset (`ml-latest-small`) is downloaded automatically on first run.

---

## Dataset

[MovieLens Latest Small](https://grouplens.org/datasets/movielens/) — 100,836 ratings across 9,742 movies by 610 users. Auto-downloaded into `data/` (gitignored).
