import altair as alt
import pandas as pd
import streamlit as st
from sklearn.metrics import adjusted_rand_score

from src.spark_lab import clustering
from ui import common, style

MAX_K = len(common.SERIES)   # one distinct colour per cluster, never a generated extra hue
ACCENT = "#1baf7a"
ABOUT = {
    "K-Means": ("Centroids", "Assigns every user to the nearest of k centres, then moves each centre to the "
                "mean of its users, until nothing changes.", [("Shape", "round, similar size"), ("Assignment", "hard")]),
    "Bisecting K-Means": ("Top-down", "Starts with one cluster and keeps splitting the largest one in two "
                          "with K-Means until there are k.", [("Shape", "hierarchical splits"), ("Assignment", "hard")]),
    "Gaussian Mixture": ("Probabilistic", "Fits k overlapping Gaussian blobs with EM; each user gets a "
                         "probability of belonging to each.", [("Shape", "elliptical, any size"), ("Assignment", "soft → argmax")]),
}


def render():
    style.hero("Unsupervised learning · 3 algorithms", "Clustering users by taste",
               "Spark <b>ALS</b> learns a 20-number taste vector for every user from their ratings, and the users "
               "are grouped with one of three Spark MLlib clusterers. The <b>silhouette</b> score (−1 to 1) says "
               "how well separated the groups are.",
               chips=[(a, ABOUT[a][0], common.CLUSTERER_COLOR[a]) for a in clustering.CLUSTERERS]
               + [("Taste vector", "20 dims")], accent=ACCENT)
    style.grid([style.card(a, ABOUT[a][1], common.CLUSTERER_COLOR[a], tag=ABOUT[a][0], facts=ABOUT[a][2])
                for a in clustering.CLUSTERERS], min_width=260)

    user_X, pcs = common.taste_vectors()
    st.write("")
    tab_one, tab_compare, tab_sweep = st.tabs([":material/scatter_plot: Explore one clustering",
                                               ":material/compare_arrows: Compare the three algorithms",
                                               ":material/show_chart: Silhouette vs. k"])
    with tab_one:
        explore(user_X, pcs)
    with tab_compare:
        compare(user_X)
    with tab_sweep:
        sweep(user_X)


@st.cache_data(show_spinner=False)
def _cluster(algorithm, k):
    labels, sil, secs = clustering.cluster_users(common.taste_vectors()[0], algorithm, k)
    return labels, sil, secs


@st.cache_data(show_spinner=False)
def _genres(algorithm, k):
    labels, _, _ = _cluster(algorithm, k)
    d = common.movielens()
    return clustering.genre_log_ratio(common.spark(), d.ratings, d.movies, labels)


def explore(user_X, pcs):
    with st.container(border=True):
        c1, c2 = st.columns([3, 2])
        algorithm = c1.segmented_control("Algorithm", list(clustering.CLUSTERERS), default="K-Means")
        algorithm = algorithm or "K-Means"
        k = c2.slider("Number of clusters k", 2, MAX_K, 4)
    with st.spinner(f"Fitting {algorithm} with k = {k} on Spark ..."):
        labels, sil, secs = _cluster(algorithm, k)

    m1, m2, m3 = st.columns(3)
    m1.metric("Silhouette", "n/a (one cluster)" if pd.isna(sil) else f"{sil:.3f}")
    m2.metric("Clusters actually used", f"{labels.nunique()} of {k}")
    m3.metric("Fit + score time", f"{secs:.1f} s")

    df = pcs.join(labels.rename("cluster")).reset_index()
    df["cluster"] = "Cluster " + df["cluster"].astype(str)
    order = [f"Cluster {c}" for c in range(k)]
    scale = alt.Scale(domain=order, range=common.SERIES[:k])
    sizes = df.groupby("cluster").size().reindex(order, fill_value=0).rename("users").reset_index()

    left, right = st.columns([3, 2])
    with left, st.container(border=True):
        scatter = alt.Chart(df, title="Users on the first two principal components").mark_circle(
            size=36, opacity=0.8, stroke="white", strokeWidth=0.5).encode(
            x=alt.X("pc1:Q", title="PC 1"), y=alt.Y("pc2:Q", title="PC 2"),
            color=alt.Color("cluster:N", scale=scale, title=None, legend=alt.Legend(orient="bottom")),
            tooltip=[alt.Tooltip("userId:Q", title="user"), "cluster:N"])
        st.altair_chart(scatter.properties(height=380), use_container_width=True)
    with right, st.container(border=True):
        size_base = alt.Chart(sizes, title="Users per cluster").encode(
            x=alt.X("users:Q", title="Users"), y=alt.Y("cluster:N", sort=order, title=None),
            tooltip=["cluster", "users"])
        bars = size_base.mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4, size=18).encode(
            color=alt.Color("cluster:N", scale=scale, legend=None))
        labels_text = size_base.mark_text(align="left", dx=4, color="#52514e").encode(text="users:Q")
        st.altair_chart((bars + labels_text).properties(height=380), use_container_width=True)

    with st.spinner("Joining clusters with genres on Spark ..."):
        lr = _genres(algorithm, k)
    style.section("Who is in each cluster?", "the genres each group likes more than everyone else", accent=ACCENT)
    style.grid([persona(c, lr, sizes, k) for c in range(k)], min_width=200)
    st.caption("For each genre: how over- (blue) or under-represented (orange) it is among a cluster's "
               "liked movies, relative to all users. log₂ ratio: +1 = twice as common, −1 = half as common.")
    long = lr.reset_index().melt(id_vars="cluster", var_name="genre", value_name="log2 ratio")
    long["cluster"] = "Cluster " + long["cluster"].astype(str)
    long["shown"] = long["log2 ratio"].clip(-2, 2)
    base = alt.Chart(long).encode(
        x=alt.X("genre:N", sort=list(lr.columns), title=None, axis=alt.Axis(labelAngle=-40, labelOverlap=False)),
        y=alt.Y("cluster:N", sort=order, title=None))
    heat = base.mark_rect(stroke="white", strokeWidth=2).encode(
        color=alt.Color("shown:Q", title="log₂ ratio",
                        scale=alt.Scale(domain=[-2, 0, 2], range=common.DIVERGING, interpolate="rgb")),
        tooltip=["cluster", "genre", alt.Tooltip("log2 ratio:Q", format="+.2f")])
    text = base.mark_text(fontSize=10, color="#0b0b0b").encode(
        text=alt.condition(abs(alt.datum["log2 ratio"]) >= 0.5,
                           alt.Text("log2 ratio:Q", format="+.1f"), alt.value("")))
    with st.container(border=True):
        st.altair_chart((heat + text).properties(height=40 * k + 60), use_container_width=True)


def persona(c, lr, sizes, k):
    """A card naming the cluster after the genres it over-represents most."""
    users = int(sizes.users.iloc[c])
    share = users / max(int(sizes.users.sum()), 1)
    if c not in lr.index:
        return style.card(f"Cluster {c}", "No users were assigned here.", common.SERIES[c], tag="empty")
    row = lr.loc[c].sort_values(ascending=False)
    top = [g for g, v in row.items() if v > 0.1][:3]   # ignore near-zero noise
    low = [g for g, v in row.sort_values().items() if v < -0.1][:2]
    body = (f'<span class="lab-big">{users}</span> <span class="lab-muted">users · {share:.0%}</span>'
            + style.meter(share, common.SERIES[c]))
    facts = [("Likes more", ", ".join(top) or "nothing stands out"), ("Likes less", ", ".join(low) or "-")]
    return style.card(f"Cluster {c}", body, common.SERIES[c], tag=(top[0] + " fans") if top else None, facts=facts)


def compare(user_X):
    st.write("Fit all three algorithms with the same k and measure how much their groupings agree "
             "(**Adjusted Rand Index**: 1 = identical, 0 = no better than chance).")
    k = st.slider("k for the comparison", 2, MAX_K, 4, key="cmp_k")
    if not st.button("Compare", type="primary", icon=":material/compare_arrows:"):
        return
    rows, labels = [], {}
    with st.spinner("Fitting three clusterers on Spark ..."):
        for name in clustering.CLUSTERERS:
            lab, sil, secs = _cluster(name, k)
            labels[name] = lab
            rows.append(dict(algorithm=name, silhouette=sil, seconds=secs, clusters_used=lab.nunique(),
                             smallest_cluster=lab.value_counts().min() / len(lab)))
    res = pd.DataFrame(rows)
    best = res.loc[res.silhouette.fillna(-1).idxmax()]
    leaders = res[res.silhouette >= best.silhouette - 0.005].algorithm.tolist()   # within noise of the best
    headline = (f"{best.algorithm} separates users best at k = {k}" if len(leaders) == 1 else
                f"{' and '.join(leaders)} tie at k = {k}")
    style.callout(headline,
                  f"Best silhouette {best.silhouette:.3f}. Values near 0 mean user tastes form a continuum rather than "
                  "crisp groups, which is typical for rating data.", kind="win")
    left, right = st.columns(2)
    with left, st.container(border=True):
        st.altair_chart(common.metric_bars(res, "silhouette", f"Silhouette at k = {k}", "algorithm",
                                           common.CLUSTERER_COLOR, fmt=".3f"), use_container_width=True)
    with right, st.container(border=True):
        names = list(clustering.CLUSTERERS)
        ari = pd.DataFrame({a: {b: adjusted_rand_score(labels[a], labels[b]) for b in names} for a in names})
        st.markdown("**Agreement between algorithms (ARI)**")
        st.dataframe(ari.style.format("{:.3f}").background_gradient(cmap="Blues", vmin=0, vmax=1),
                     use_container_width=True)
    st.dataframe(res, hide_index=True, use_container_width=True, column_config={
        "silhouette": st.column_config.NumberColumn(format="%.3f"),
        "seconds": st.column_config.NumberColumn(format="%.1f"),
        "smallest_cluster": st.column_config.NumberColumn("smallest cluster share", format="%.2f")})
    st.caption("Times include Spark job start-up and are only roughly comparable; the first fit at a new k "
               "is slower than a cached repeat.")


def sweep(user_X):
    st.write("Silhouette for every k in a range, for all three algorithms. Each fit is a few Spark jobs, "
             "so a wide range takes a few minutes.")
    ks = st.slider("Range of k", 2, 10, (2, 6), key="sweep_k")
    if not st.button("Run sweep", type="primary", icon=":material/play_arrow:"):
        return
    rows = []
    bar = st.progress(0.0)
    grid = [(k, n) for k in range(ks[0], ks[1] + 1) for n in clustering.CLUSTERERS]
    for i, (k, name) in enumerate(grid):
        bar.progress(i / len(grid), text=f"{name}, k = {k}")
        lab, sil, secs = (_cluster(name, k) if k <= MAX_K
                          else clustering.cluster_users(common.taste_vectors()[0], name, k))
        rows.append(dict(algorithm=name, k=k, silhouette=sil, seconds=secs))
    bar.empty()
    res = pd.DataFrame(rows)
    base = alt.Chart(res).encode(
        x=alt.X("k:O", title="k", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("silhouette:Q", title="Silhouette (higher = better separated)"),
        color=alt.Color("algorithm:N", scale=common.color_scale(common.CLUSTERER_COLOR), title=None,
                        legend=alt.Legend(orient="bottom")),
        tooltip=["algorithm", "k", alt.Tooltip("silhouette:Q", format=".3f"), alt.Tooltip("seconds:Q", format=".1f")])
    zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color=common.MUTED).encode(y="y:Q")
    with st.container(border=True):
        st.altair_chart((zero + base.mark_line(strokeWidth=2) + base.mark_point(size=70, filled=True))
                        .properties(height=340), use_container_width=True)
    st.caption("Silhouette usually peaks at k = 2 on taste data: user tastes form a continuum, not crisp groups.")
