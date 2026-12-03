"""Cached Spark resources, colours and chart helpers shared by every page."""
import altair as alt
import streamlit as st

from src.spark_lab import classification, clustering, itemsets, session

# One fixed colour per entity, in the same order as the notebook's charts.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
ALGO_COLOR = dict(zip(itemsets.ALGORITHMS, SERIES))
CLUSTERER_COLOR = dict(zip(clustering.CLUSTERERS, SERIES))
MUTED = "#a9a8a2"
DIVERGING = ["#eb6834", "#f0efec", "#2a78d6"]   # under-represented, neutral, over-represented


# --- cached Spark state (one per server process) ----------------------------------------------

@st.cache_resource(show_spinner="Starting Spark ...")
def spark():
    return session.get_spark()


@st.cache_resource(show_spinner="Loading MovieLens into Spark ...")
def movielens():
    return session.load_movielens(spark())


@st.cache_resource(show_spinner="Preparing the single-machine reference (mlxtend) ...")
def onehot():
    return itemsets.onehot_matrix([sorted(t) for t in movielens().transactions.collect()])


@st.cache_resource(show_spinner="Training ALS taste vectors for every user (about 20 s) ...")
def taste_vectors():
    return clustering.user_taste_vectors(movielens().ratings)


@st.cache_resource(show_spinner="Building decision-tree features (about 20 s) ...")
def tree_data():
    d = movielens()
    return classification.build_tree_data(d.ratings, d.movies)


@st.cache_data(show_spinner=False)
def fpgrowth_itemsets(min_support):
    """FP-Growth is the fast miner, so the recommender page uses it directly."""
    return itemsets.fpgrowth_spark(movielens().baskets_df, min_support, movielens().n_tx).itemsets


# --- formatting -------------------------------------------------------------------------------

def title(movie_id):
    return movielens().titles.get(movie_id, str(movie_id))


def split_title(movie_id):
    """'Matrix, The (1999)' -> ('The Matrix', '1999'): reads better on cards."""
    t, year = title(movie_id), ""
    if t.endswith(")") and t[-6:-5] == "(" and t[-5:-1].isdigit():
        t, year = t[:-7].rstrip(), t[-5:-1]
    for article in ("The", "A", "An"):
        if t.endswith(f", {article}"):
            t = f"{article} {t[:-len(article) - 2]}"
    return t, year


def itemset_label(items, sep=" + "):
    return sep.join(title(i) for i in items)


def color_scale(mapping):
    return alt.Scale(domain=list(mapping), range=list(mapping.values()))


def metric_bars(df, value, title_text, color_field, colors, fmt=",.2f", log=False):
    """Bar chart with one fixed colour per entity, value labels and a hover tooltip."""
    y = alt.Y(f"{value}:Q", title=None, scale=alt.Scale(type="symlog") if log else alt.Undefined)
    base = alt.Chart(df, title=title_text).encode(
        x=alt.X(f"{color_field}:N", title=None, sort=list(colors), axis=alt.Axis(labelAngle=0)),
        y=y,
        tooltip=[alt.Tooltip(f"{color_field}:N"), alt.Tooltip(f"{value}:Q", format=fmt)],
    )
    bars = base.mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, size=42).encode(
        color=alt.Color(f"{color_field}:N", scale=color_scale(colors), legend=None))
    labels = base.mark_text(dy=-7, fontSize=11, color="#52514e").encode(text=alt.Text(f"{value}:Q", format=fmt))
    return (bars + labels).properties(height=240)


def spark_note():
    d = movielens()
    st.caption(f"Spark {spark().version} in local mode · {session.NUM_PARTITIONS} partitions · "
               f"{d.n_tx} baskets from {d.n_ratings:,} ratings")


def runtime_caveat():
    st.caption("Times are wall-clock on this machine. On Windows each Spark task starts a fresh Python "
               "process, so times swing between runs. Scans and candidate counts are the stable comparison.")

