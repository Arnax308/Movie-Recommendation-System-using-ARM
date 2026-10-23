# Movie Recommendation System using Association Rule Mining

A Big Data Course Project exploring whether **user taste segmentation** improves **Association Rule Mining (ARM)** recommendations compared to global rules, popularity baselines, and random-group controls.

---

## Project Structure

```
├── movie_recommender.ipynb   # Main notebook (self-contained walkthrough with pre-executed outputs)
├── main.py                   # CLI pipeline runner (alternative to notebook)
├── src/
│   ├── config.py             # All hyperparameters and paths in one place
│   ├── data_loader.py        # Dataset download and loading
│   ├── baskets.py            # Basket construction and temporal train/test split
│   ├── fpgrowth_mining.py    # FP-Growth & Apriori mining via mlxtend
│   ├── embeddings.py         # NMF user embeddings via scikit-learn
│   ├── clustering.py         # KMeans clustering with elbow/silhouette diagnostics
│   ├── recommender.py        # Popularity, Global ARM, and Cluster ARM recommenders
│   └── evaluation.py         # Hit Rate@K, Precision@K, comparison plots
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Libraries Used

All mining and ML algorithms use **standard industry libraries** — no custom algorithm implementations:

| Library | Purpose |
|:--------|:--------|
| `mlxtend` | FP-Growth, Apriori, Association Rules, TransactionEncoder |
| `scikit-learn` | NMF matrix factorization, KMeans clustering, silhouette analysis, StandardScaler |
| `pandas` / `numpy` | Data manipulation and numerical computation |
| `matplotlib` / `seaborn` | Visualization |
| `scipy` | Sparse matrix construction |

---

## Environment Setup

### WSL (Ubuntu 24.04) — Recommended

```bash
# Create virtual environment
python3 -m venv ~/.venvs/bigdata
source ~/.venvs/bigdata/bin/activate
pip install -r requirements.txt
```

### Running the Notebook

1. Open `movie_recommender.ipynb` in VS Code or JupyterLab.
2. Select kernel: **Python 3.12 (Big Data)** (or your venv Python).
3. All cells are pre-executed with embedded plots, tables, and metrics.

### Running via CLI

```bash
python main.py
```

---

## Pipeline Overview

```
MovieLens Ratings (ml-latest-small: 100K ratings, 610 users, 9.7K movies)
       │
       ▼
[1] Temporal Train/Test Split (80/20 per user) ──> Zero Data Leakage
       │
       ├───────────────────────────────────┐
       ▼                                   ▼
[2] Liked Baskets (Rating >= 4.0)   [4] User-Movie Sparse Matrix
       │                                   │
       ▼                                   ▼
[3] Global ARM (mlxtend FP-Growth)  [5] Latent User Embeddings (sklearn NMF, d=30)
  ├─ Runtime vs. Apriori benchmark         │
  └─ Lift Ranking & Popularity Filter      ▼
       │                           [6] User Taste Clustering (sklearn KMeans)
       │                             ├─ Silhouette & Elbow Diagnostics
       │                             └─ Multi-seed ARI Stability Check
       │                                   │
       ├───────────────────────────────────┘
       ▼
[7] Per-Cluster FP-Growth (Relative Support Scaling)
       │
       ▼
[8] Evaluation & Random-Groups Control (Hit Rate@10, Precision@10)
```

---

## Notebook Walkthrough (12 Sections)

1. **Research Question & System Architecture** — conceptual diagram and experimental design
2. **Environment & Imports** — standard imports (`mlxtend`, `sklearn`, `pandas`)
3. **Dataset Loading & EDA** — rating distributions, sparsity metrics (98.3%)
4. **Temporal Train/Test Split** — earliest 80% per user chronologically
5. **Basket Construction & One-Hot Encoding** — `TransactionEncoder` for liked movies (rating ≥ 4.0)
6. **Global ARM & Benchmark** — `fpgrowth` vs. `apriori` execution time comparison
7. **Mitigating Blockbuster Bias** — lift ranking + filtering top-100 popular consequents
8. **Latent User Embeddings** — `sklearn.decomposition.NMF(n_components=30)`
9. **User Segmentation & Diagnostics** — `sklearn.cluster.KMeans`, silhouette scores, multi-seed ARI stability
10. **Cluster Genre Taste Profiles** — genre distribution breakdown per cluster
11. **Per-Cluster Association Rule Mining** — `mlxtend.fpgrowth` with relative support thresholds
12. **Evaluation & Random-Groups Control** — side-by-side HR@10 and Prec@10 comparison

---

## Experimental Results

### Algorithm Runtime Benchmark
- **FP-Growth**: Fast tree-based mining without candidate generation
- **Apriori**: Demonstrates combinatorial explosion at lower support thresholds

### Blockbuster Filtering
- **Raw Rules**: ~179,000 rules generated
- **After Filtering**: ~96.5% removed (top-100 popular consequents)
- **Affinity Rules**: ~6,344 rules capturing genuine taste affinities

### Recommendation Performance (K=10)

| Method | Hit Rate@10 | Precision@10 | Description |
|:---|:---:|:---:|:---|
| **Popularity Baseline** | **0.3226** | **0.0578** | Top-100 unseen movies |
| **Global ARM** | **0.2855** | **0.0527** | Mined across all users |
| **Random-Groups Control** | **0.2855** | **0.0527** | Random clusters → global fallback |
| **Cluster-Wise ARM** | **0.2061** | **0.0506** | NMF-KMeans user clusters |

### Analysis

1. **Data Shrinkage Effect**: Dividing 607 users into clusters fragments statistical support; sparse high-lift rules drop below the threshold.
2. **Popularity Disconnect**: Test-set interactions heavily feature popular titles; filtering blockbuster consequents to isolate niche affinities reduces raw Hit Rate.
3. **Control Validation**: Random groups had no shared niche taste, causing all users to fall back to Global ARM (proving the experimental control works).
4. **Scaling to 25M**: On MovieLens 25M, clusters will contain tens of thousands of users, maintaining robust support for fine-grained niche rules.

---

## Dataset

- **MovieLens Latest Small** (`ml-latest-small`): 100,836 ratings across 9,742 movies by 610 users
- Auto-downloaded on first run from [GroupLens](https://grouplens.org/datasets/movielens/)
- Stored in `data/` (gitignored)
