import altair as alt
import pandas as pd
import streamlit as st

from src.spark_lab import classification as clf
from ui import common, style

IMPURITY_COLOR = {"gini": common.SERIES[0], "entropy": common.SERIES[1]}
ACCENT = "#6250d6"
FEATURES = [
    ("User taste", "the user's smoothed average rating and like-rate, and how many movies they rated", "#2a78d6"),
    ("Movie appeal", "the movie's smoothed average rating and like-rate, and how many ratings it has", "#eb6834"),
    ("Movie facts", "release year and one flag per genre (Drama, Comedy, Sci-Fi, ...)", "#1baf7a"),
]


def render():
    td = common.tree_data()
    style.hero("Supervised learning · classification", "Decision tree: will this user like this movie?",
               "Each rating becomes one example, labelled <b>liked</b> if it is 4 stars or more. The user and "
               "movie statistics come from training data only (leave-one-out, smoothed), so nothing leaks from "
               "the examples being scored.",
               chips=[("Label", "rating ≥ 4"), ("Split", "70 / 15 / 15"), ("Features", len(td.feature_names)),
                      ("Model", "Spark MLlib DecisionTree")], accent=ACCENT)
    style.grid([style.card(name, text, color, tag="features") for name, text, color in FEATURES], min_width=260)
    st.write("")

    tab_train, tab_sweep, tab_compare = st.tabs([":material/park: Train a tree",
                                                 ":material/trending_up: Depth sweep (overfitting)",
                                                 ":material/leaderboard: Compare with other models"])
    with tab_train:
        train(td)
    with tab_sweep:
        sweep(td)
    with tab_compare:
        compare(td)


def train(td):
    with st.form("tree"):
        c1, c2 = st.columns([1, 2])
        impurity = c1.radio("Split criterion", ["gini", "entropy"], horizontal=True)
        depth = c2.slider("Maximum depth", 1, 15, 6,
                          help="Deeper trees fit the training data better and eventually overfit.")
        go = st.form_submit_button("Train", type="primary", icon=":material/play_arrow:")
    if go:
        with st.spinner(f"Training a depth-{depth} {impurity} tree on Spark ..."):
            model, scores, secs = clf.train_tree(td, impurity, depth)
        st.session_state["tree_result"] = dict(model=model, scores=scores, secs=secs, impurity=impurity, depth=depth)

    t = st.session_state.get("tree_result")
    if not t:
        style.callout("Train your first tree", "Pick a split criterion and depth, then press <b>Train</b>. "
                      "Depth 6 with Gini was the best setting in the notebook (test ROC-AUC 0.77).")
        return
    model, scores = t["model"], t["scores"]

    gap = scores["train"]["auc"] - scores["validation"]["auc"]
    verdict = (style.badge("good", "Generalises well") if gap < 0.03 else
               style.badge("warning", "Starting to overfit") if gap < 0.06 else
               style.badge("critical", "Overfitting"))
    st.html(f'<div class="lab-section" style="--accent:{ACCENT};align-items:center"><h3>'
            f'{t["impurity"].capitalize()} tree, max depth {t["depth"]}</h3>{verdict}</div>')
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Test ROC-AUC", f"{scores['test']['auc']:.3f}")
    m2.metric("Test accuracy", f"{scores['test']['accuracy']:.1%}")
    m3.metric("Train − validation AUC", f"{gap:+.3f}",
              help="A large positive gap means the tree memorises the training data (overfitting).")
    m4.metric("Nodes · training time", f"{model.numNodes:,} · {t['secs']:.1f} s")

    left, right = st.columns([1, 1])
    with left, st.container(border=True):
        sc = pd.DataFrame([dict(split=s, **v) for s, v in scores.items()])
        st.dataframe(sc, hide_index=True, use_container_width=True, column_config={
            "auc": st.column_config.NumberColumn("ROC-AUC", format="%.4f"),
            "accuracy": st.column_config.NumberColumn(format="%.4f"),
            "f1": st.column_config.NumberColumn("F1", format="%.4f")})
        imp = clf.importances(model, td.feature_names).head(10).rename("importance").reset_index()
        imp.columns = ["feature", "importance"]
        bars = alt.Chart(imp, title="Top 10 features by importance").mark_bar(
            color=common.SERIES[0], size=14, cornerRadiusTopRight=4, cornerRadiusBottomRight=4).encode(
            x=alt.X("importance:Q", title="Share of total impurity decrease"),
            y=alt.Y("feature:N", sort="-x", title=None, axis=alt.Axis(labelOverlap=False, labelLimit=200)),
            tooltip=["feature", alt.Tooltip("importance:Q", format=".3f")])
        st.altair_chart(bars.properties(height=300), use_container_width=True)
    with right, st.container(border=True):
        st.markdown("**Confusion matrix (test set)**")
        with st.spinner("Scoring the test set ..."):
            cm = clf.confusion(model, td.test)
        st.dataframe(cm, use_container_width=True)
    with right, st.container(border=True):
        predict_widget(td, model)

    with st.expander("Read the tree" + (" (large: try depth ≤ 4)" if t["depth"] > 4 else "")):
        st.code(clf.readable_tree(model, td.feature_names), language="text")


def predict_widget(td, model):
    st.markdown("**:material/psychology_alt: Ask the tree**")
    d = common.movielens()
    user = st.number_input("User id", 1, d.n_users, 1, step=1)
    candidates = popular_movies()
    picks = st.multiselect("Movies", list(candidates), default=list(candidates)[:5], format_func=common.title,
                           key="predict_movies")
    if not picks:
        return
    p = clf.predict_pairs(common.spark(), td, model, user, picks).reindex(picks)
    out = pd.DataFrame({"movie": [common.title(m) for m in picks], "P(liked)": p.values})
    st.dataframe(out.sort_values("P(liked)", ascending=False), hide_index=True, use_container_width=True,
                 column_config={"movie": st.column_config.TextColumn(width="medium"),
                                "P(liked)": st.column_config.ProgressColumn(format="%.2f", min_value=0, max_value=1,
                                                                            width="small")})


@st.cache_data(show_spinner=False)
def popular_movies(n=300):
    from pyspark.sql import functions as F
    rows = (common.movielens().ratings.groupBy("movieId").count().orderBy(F.desc("count"))
            .limit(n).collect())
    return [r["movieId"] for r in rows]


def sweep(td):
    st.write("Train Gini and entropy trees at several depths and compare training AUC with validation AUC. "
             "Where the two curves part, the tree has started to overfit.")
    depths = st.multiselect("Depths", list(range(1, 16)), default=[2, 4, 6, 8, 10, 12])
    if not st.button("Run sweep", type="primary", icon=":material/play_arrow:", key="dt_sweep"):
        return
    if not depths:
        st.warning("Pick at least one depth.")
        return
    with st.spinner(f"Training {2 * len(depths)} trees on Spark ..."):
        res = clf.depth_sweep(td, sorted(depths))
    long = res.melt(id_vars=["impurity", "depth", "nodes"], value_vars=["train_auc", "val_auc"],
                    var_name="split", value_name="auc")
    long["split"] = long.split.map({"train_auc": "train", "val_auc": "validation"})
    long["series"] = long.impurity + ": " + long.split
    x = alt.X("depth:Q", title="Maximum depth", axis=alt.Axis(values=sorted(depths), format="d"))
    y = alt.Y("auc:Q", title="ROC-AUC", scale=alt.Scale(zero=False))
    color = alt.Color("impurity:N", scale=common.color_scale(IMPURITY_COLOR), title=None,
                      legend=alt.Legend(orient="bottom"))
    tooltip = ["impurity", "split", "depth", alt.Tooltip("auc:Q", format=".4f"), "nodes"]
    lines = alt.Chart(long, title="ROC-AUC vs. depth (gap = overfitting)").mark_line(strokeWidth=2).encode(
        x=x, y=y, color=color, detail="series:N", tooltip=tooltip,
        strokeDash=alt.StrokeDash("split:N", title=None, sort=["validation", "train"],
                                  scale=alt.Scale(domain=["validation", "train"], range=[[1, 0], [5, 4]]),
                                  legend=alt.Legend(orient="bottom", symbolType="stroke", symbolSize=300)))
    points = alt.Chart(long).mark_point(size=60, filled=True).encode(x=x, y=y, color=color, tooltip=tooltip)
    best = res.loc[res.val_auc.idxmax()]
    style.callout(f"Best on validation: {best.impurity}, depth {int(best.depth)}",
                  f"Validation AUC {best.val_auc:.4f}. Past this depth the training curve keeps rising while "
                  "validation stalls or falls: the tree is memorising.", kind="win")
    with st.container(border=True):
        st.altair_chart((lines + points).properties(height=360), use_container_width=True)
    st.dataframe(res, hide_index=True, use_container_width=True, column_config={
        "seconds": st.column_config.NumberColumn(format="%.2f"),
        "train_auc": st.column_config.NumberColumn("train AUC", format="%.4f"),
        "val_auc": st.column_config.NumberColumn("validation AUC", format="%.4f")})


def compare(td):
    st.write("Fit a decision tree and three other Spark MLlib classifiers on the same features and score "
             "them once on the test set.")
    c1, c2 = st.columns([1, 2])
    impurity = c1.radio("Tree split criterion", ["gini", "entropy"], horizontal=True, key="cmp_imp")
    depth = c2.slider("Tree / forest depth", 2, 12, 6, key="cmp_depth")
    if not st.button("Compare", type="primary", icon=":material/compare_arrows:"):
        return
    with st.spinner("Training four models on Spark (GBT takes the longest) ..."):
        res = clf.compare_models(td, impurity, depth)
    res.insert(1, "short", ["Decision tree", "Random forest", "Gradient-boosted trees", "Logistic regression"])
    colors = dict(zip(res.short, common.SERIES))
    top = res.loc[res.test_auc.idxmax()]
    tree_auc = float(res.test_auc.iloc[0])
    style.callout(f"{top.short} scores highest: test AUC {top.test_auc:.3f}",
                  f"The single decision tree reaches {tree_auc:.3f}, within {top.test_auc - tree_auc:.3f}, and is the "
                  "only model here you can read as rules.", kind="win")
    with st.container(border=True):
        st.altair_chart(common.metric_bars(res, "test_auc", "Test ROC-AUC (0.5 = guessing, 1 = perfect)", "short",
                                           colors, fmt=".3f"), use_container_width=True)
    st.dataframe(res.drop(columns="short"), hide_index=True, use_container_width=True, column_config={
        "test_auc": st.column_config.NumberColumn("test AUC", format="%.4f"),
        "test_accuracy": st.column_config.NumberColumn("test accuracy", format="%.4f"),
        "test_f1": st.column_config.NumberColumn("test F1", format="%.4f"),
        "train_seconds": st.column_config.NumberColumn("training seconds", format="%.2f")})
