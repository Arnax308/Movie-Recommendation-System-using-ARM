import altair as alt
import pandas as pd
import streamlit as st
from pyspark.sql import functions as F

from ui import common, style


MODULES = [
    # key, title, icon, accent, tag, description
    ("itemsets", "Frequent itemsets", ":material/join_inner:", "#2a78d6", "4 algorithms",
     "Apriori, FP-Growth, ECLAT and DIC side by side: time, database scans and candidates, "
     "each verified against mlxtend."),
    ("recommend", "Rule recommender", ":material/movie:", "#eb6834", "live demo",
     "Pick movies you like and get suggestions from the mined association rules, with confidence and lift.",),
    ("clustering", "Clustering", ":material/bubble_chart:", "#1baf7a", "3 algorithms",
     "Group users by taste with K-Means, Bisecting K-Means or a Gaussian Mixture and see what each group likes.",),
    ("decision-tree", "Decision tree", ":material/account_tree:", "#6250d6", "+ 3 baselines",
     "Predict whether a user will like a movie. Tune depth and impurity, watch it overfit, compare with ensembles.",),
]


def render():
    d = common.movielens()
    style.hero(
        "PySpark algorithm comparison",
        "Big Data Algorithm Lab",
        "Run the syllabus algorithms live on <b>Apache Spark</b> with the MovieLens ratings: association rule "
        "mining, clustering and decision trees, side by side. The full write-up with every experiment is in "
        "<code>algorithm_comparison.ipynb</code>.",
        chips=[("Spark", common.spark().version), ("Ratings", f"{d.n_ratings:,}"), ("Users", f"{d.n_users:,}"),
               ("Movies", f"{d.n_movies:,}"), ("Baskets", f"{d.n_tx:,}")])

    style.section("Explore", "four modules, all running on the same Spark session")
    from ui.nav import PAGES   # imported here: nav imports this module
    cols = st.columns(len(MODULES))
    for col, (key, name, icon, accent, tag, text) in zip(cols, MODULES):
        with col.container(border=True, height="stretch"):
            st.html(f'<div style="display:flex;align-items:center;justify-content:space-between">'
                    f'<div style="width:40px;height:40px;border-radius:11px;display:grid;place-items:center;'
                    f'background:color-mix(in srgb,{accent} 13%,#fff);color:{accent}">'
                    f'{style.icon(icon.split("/")[1].strip(":"))}</div><span class="lab-tag">{tag}</span></div>'
                    f'<div style="font-size:1.12rem;font-weight:700;margin-top:10px;color:#1d1c1a">{name}</div>'
                    f'<div style="font-size:.9rem;line-height:1.5;color:#52514e;margin:4px 0 4px">{text}</div>')
            st.page_link(PAGES[key], label=f"Open {name.lower()}", icon=":material/arrow_forward:")

    style.section("The data as market baskets", "a user's basket = the movies they rated 4 stars or more")
    left, right = st.columns(2)
    with left, st.container(border=True):
        sizes = pd.DataFrame({"movies liked": d.basket_sizes})
        hist = alt.Chart(sizes, title="Basket size distribution").mark_bar(
            color=common.SERIES[0], cornerRadiusTopLeft=2, cornerRadiusTopRight=2).encode(
            x=alt.X("movies liked:Q", bin=alt.Bin(maxbins=40), title="Movies liked per user"),
            y=alt.Y("count():Q", title="Users"),
            tooltip=[alt.Tooltip("movies liked:Q", bin=alt.Bin(maxbins=40), title="Movies liked"),
                     alt.Tooltip("count():Q", title="Users")])
        st.altair_chart(hist.properties(height=300), use_container_width=True)
        med = int(pd.Series(d.basket_sizes).median())
        st.caption(f"Median basket: {med} movies. A few heavy raters like hundreds, which is what makes "
                   "low-support mining expensive.")
    with right, st.container(border=True):
        top = top_liked()
        bars = alt.Chart(top, title="10 most-liked movies").mark_bar(
            color=common.SERIES[0], cornerRadiusTopRight=4, cornerRadiusBottomRight=4, size=16).encode(
            x=alt.X("support:Q", title="Support (share of baskets)", axis=alt.Axis(format="%")),
            y=alt.Y("title:N", sort="-x", title=None, axis=alt.Axis(labelLimit=210, labelOverlap=False)),
            tooltip=["title:N", alt.Tooltip("support:Q", format=".1%"), alt.Tooltip("baskets:Q")])
        st.altair_chart(bars.properties(height=300), use_container_width=True)
        st.caption(f"Support = share of the {d.n_tx} baskets containing the movie. "
                   "Every frequent itemset is built from movies like these.")

    style.section("Why PySpark and not Pydoop?")
    style.grid([
        style.card("In-memory iterations", "Apriori and DIC re-read the data on every pass. Spark caches it in "
                   "memory; MapReduce (Pydoop) writes to disk between passes.", "#2a78d6"),
        style.card("Built-in references", "MLlib ships FP-Growth, K-Means, decision trees and more, so every "
                   "hand-written algorithm has a reference to check against.", "#1baf7a"),
        style.card("Runs anywhere", "PySpark installs with pip and runs in local mode on Windows. Pydoop "
                   "needs a Linux Hadoop installation.", "#eda100"),
    ])


@st.cache_data(show_spinner=False)
def top_liked():
    d = common.movielens()
    rows = (d.baskets_df.select(F.explode("items").alias("movieId")).groupBy("movieId").count()
            .orderBy(F.desc("count")).limit(10).collect())
    return pd.DataFrame([{"title": common.title(r["movieId"]), "baskets": r["count"],
                          "support": r["count"] / d.n_tx} for r in rows])
