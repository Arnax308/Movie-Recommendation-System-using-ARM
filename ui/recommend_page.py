from html import escape

import pandas as pd
import streamlit as st

from src.spark_lab import itemsets
from ui import common, style


ACCENT = "#eb6834"


def render():
    style.hero("Association rules in action", "Rule recommender",
               "Pick a few movies you like. Every mined rule <b>liked A → also like B</b> whose left side you "
               "satisfy votes for B, and the strongest rule decides the ranking. Rules come from Spark "
               "FP-Growth, the fastest miner.", accent=ACCENT)

    with st.container(border=True):
        c1, c2 = st.columns(2)
        support = c1.slider("Minimum support for the rules", 0.07, 0.25, 0.10, 0.01,
                            help="Lower support finds rules about less popular movies, but takes longer.")
        conf = c2.slider("Minimum confidence", 0.3, 0.95, 0.5, 0.05)
        with st.spinner("Mining frequent itemsets with FP-Growth ..."):
            found, rules = single_consequent_rules(support, conf)
        in_rules = sorted({i for a in rules.antecedent for i in a}, key=common.title)
        liked = []
        if in_rules:
            defaults = [i for i in in_rules
                        if common.title(i).startswith(("Matrix, The", "Lord of the Rings: The Fellowship"))]
            liked = st.multiselect("Movies you like", in_rules, default=defaults[:2], format_func=common.title,
                                   help="Only movies that appear on the left side of at least one rule are listed.")
        st.caption(f"{len(found):,} frequent itemsets → {len(rules):,} single-movie rules at confidence ≥ {conf:.2f} "
                   f"· {len(in_rules)} movies can trigger a rule")

    if not in_rules:
        style.callout("No rules at these settings", "Lower the support or the confidence.", kind="warning")
        return
    if not liked:
        style.callout("Pick at least one movie", "Choose movies you like above to see what the rules suggest.")
        return

    liked_set = set(liked)
    fired = rules[rules.antecedent.apply(lambda a: set(a) <= liked_set)
                  & ~rules.consequent.apply(lambda c: c[0] in liked_set)]
    if fired.empty:
        style.callout("No rule matches this combination", "Try other movies or lower the thresholds.",
                      kind="warning")
        return

    fired = fired.assign(movie=fired.consequent.apply(lambda c: c[0]))
    recs = (fired.sort_values(["confidence", "lift"], ascending=False)
            .groupby("movie", as_index=False).first())
    votes = fired.groupby("movie").size().rename("rules")
    recs = recs.join(votes, on="movie").sort_values(["confidence", "lift"], ascending=False).head(15)
    recs["title"] = recs.movie.apply(common.title)
    recs["because you liked"] = recs.antecedent.apply(lambda a: common.itemset_label(a, ", "))

    style.section("Recommended for you", f"{len(recs)} movies from {len(fired)} matching rules", accent=ACCENT)
    style.grid([recommendation_card(rank, r) for rank, r in enumerate(recs.head(6).to_dict("records"), 1)],
               min_width=260)

    with st.expander(f"All {len(recs)} suggestions as a table", icon=":material/table_rows:"):
        st.dataframe(pd.DataFrame({"movie": recs.title, "because you liked": recs["because you liked"],
                                   "confidence": recs.confidence, "lift": recs.lift, "matching rules": recs.rules}),
                     hide_index=True, use_container_width=True, column_config={
                         "movie": st.column_config.TextColumn(width="medium"),
                         "because you liked": st.column_config.TextColumn(width="medium"),
                         "confidence": st.column_config.ProgressColumn(format="%.2f", min_value=0, max_value=1),
                         "lift": st.column_config.NumberColumn(format="%.2f")})
    st.caption("Confidence = share of users who liked the left side and also liked this movie. "
               "Lift = how much more likely that is than for a random user.")


def recommendation_card(rank, r):
    title, year = common.split_title(r["movie"])
    body = (f'<span class="lab-big">{r["confidence"]:.0%}</span> '
            f'<span class="lab-muted">confidence · lift {r["lift"]:.2f}</span>'
            + style.meter(r["confidence"], ACCENT)
            + f'<span class="lab-muted" style="display:block;margin-top:8px">Because you liked '
              f'<b style="color:#3d3c39">{escape(r["because you liked"])}</b></span>')
    return style.card(f"#{rank}  {title}", body, ACCENT, tag=year or None,
                      facts=[("Matching rules", r["rules"])])


@st.cache_data(show_spinner=False)
def single_consequent_rules(support, conf):
    found = common.fpgrowth_itemsets(support)
    rules = itemsets.rules_from_itemsets(found, common.movielens().n_tx, conf)
    return found, rules[rules.consequent.apply(len) == 1].reset_index(drop=True)
