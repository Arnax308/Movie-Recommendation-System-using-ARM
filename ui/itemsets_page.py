import altair as alt
import pandas as pd
import streamlit as st

from src.spark_lab import itemsets
from ui import common, style

EXPECTED = {"Apriori": "~10-30 s", "FP-Growth": "~1-2 s", "ECLAT": "~5-15 s", "DIC": "~30-170 s"}

ABOUT = {
    "Apriori": ("Level-wise", "Builds size-k candidates from frequent (k-1)-itemsets, prunes any with an "
                "infrequent subset, then counts the rest in one pass.",
                [("Search", "breadth-first"), ("Scans", "one per level"), ("Layout", "horizontal baskets")]),
    "FP-Growth": ("No candidates", "Compresses all baskets into a prefix tree, then grows patterns from "
                  "conditional trees. Spark MLlib runs it as parallel FP-Growth.",
                  [("Search", "pattern growth"), ("Scans", "2"), ("Layout", "FP-tree")]),
    "ECLAT": ("Vertical", "Stores, for each movie, the set of baskets containing it as a bitmap. Support of "
              "a bigger set = size of the AND of its bitmaps.",
              [("Search", "depth-first"), ("Scans", "1"), ("Layout", "tid bitmaps")]),
    "DIC": ("Dynamic", "Cuts the data into M blocks and starts counting a new candidate at any block "
            "boundary instead of waiting for the next full pass.",
            [("Search", "mid-scan starts"), ("Scans", "fewer than Apriori"), ("Layout", "4 itemset states")]),
}


def render():
    d = common.movielens()
    style.hero("Association rule mining · 4 algorithms", "Frequent itemset mining",
               "Find every set of movies liked together by at least <i>min support</i> of users. All four "
               "algorithms return the same itemsets but search for them very differently, so the interesting "
               "numbers are time, database scans and how many candidates each one has to count.",
               chips=[(a, ABOUT[a][0], common.ALGO_COLOR[a]) for a in itemsets.ALGORITHMS]
               + [("Baskets", f"{d.n_tx:,}")])
    style.grid([style.card(a, ABOUT[a][1], common.ALGO_COLOR[a], tag=ABOUT[a][0], facts=ABOUT[a][2])
                for a in itemsets.ALGORITHMS])

    style.section("Run the miners", "pick a support level and the algorithms to race")
    with st.form("mine"):
        c1, c2, c3 = st.columns([2, 3, 1.4])
        support = c1.slider("Minimum support", 0.07, 0.40, 0.15, 0.01,
                            help="Share of the 609 baskets an itemset must appear in. Lower = many more itemsets.")
        algos = c2.multiselect("Algorithms", itemsets.ALGORITHMS, default=itemsets.ALGORITHMS,
                               help="Typical times at support 0.10: " +
                                    ", ".join(f"{a} {t}" for a, t in EXPECTED.items()))
        blocks = c3.select_slider("DIC blocks (M)", [1, 2, 4, 8], value=4,
                                  help="More blocks: fewer full scans, but one Spark job per block.")
        verify = st.checkbox("Verify each result against the single-machine mlxtend FP-Growth", value=True)
        go = st.form_submit_button("Run on Spark", type="primary", icon=":material/play_arrow:")

    if go:
        if not algos:
            st.warning("Pick at least one algorithm.")
        else:
            run(support, algos, blocks, verify)

    last = st.session_state.get("mining")
    if not last:
        style.callout("Ready when you are", "Choose a support level and press <b>Run on Spark</b>. FP-Growth "
                      "and ECLAT finish in seconds; DIC is the slowest, which is one of the findings.")
        return
    show_results(last)
    show_history()


def run(support, algos, blocks, verify):
    d = common.movielens()
    ref = itemsets.mlxtend_reference(common.onehot(), support) if verify else None
    results = {}
    progress = st.progress(0.0, text="Starting ...")
    for i, name in enumerate(algos):
        progress.progress(i / len(algos), text=f"Running {name} on Spark ...")
        res = itemsets.run_miner(name, d, support, blocks)
        res.extra["verified"] = None if ref is None else res.itemsets == ref.itemsets
        results[name] = res
    progress.empty()
    st.session_state["mining"] = dict(support=support, results=results, reference=ref, blocks=blocks)
    hist = st.session_state.setdefault("mining_history", [])
    for name, res in results.items():
        hist.append(dict(algorithm=name, min_support=support, seconds=res.seconds, db_scans=res.db_scans,
                         candidates=res.candidates, itemsets=len(res.itemsets)))


def show_results(last):
    results, ref, support = last["results"], last["reference"], last["support"]
    any_res = next(iter(results.values()))
    d = common.movielens()

    style.section(f"Results at min support {support:.2f}", f"{len(results)} algorithm(s) on Spark")
    if len(results) > 1:
        ranked = sorted(results.items(), key=lambda kv: kv[1].seconds)
        (fast, rf), (slow, rs) = ranked[0], ranked[-1]
        fewest = min(results.items(), key=lambda kv: kv[1].db_scans)
        style.callout(f"{fast} was fastest: {rf.seconds:.2f} s",
                      f"{rs.seconds / max(rf.seconds, 1e-9):.1f}× faster than {slow} ({rs.seconds:.1f} s). "
                      f"Fewest passes over the data: <b>{fewest[0]}</b> with {fewest[1].db_scans:.2f} scans.",
                      kind="win")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Frequent itemsets", f"{len(any_res.itemsets):,}")
    m2.metric("Longest itemset", any_res.max_len)
    m3.metric("Min support count", f"{itemsets.min_count_for(support, d.n_tx)} of {d.n_tx}")
    if ref is None:
        m4.metric("Checked against mlxtend", "not checked")
    else:
        agree = all(r.extra["verified"] for r in results.values())
        m4.metric("Checked against mlxtend", "all agree" if agree else "MISMATCH")
        if not agree:
            st.error("At least one algorithm disagrees with the reference: " +
                     ", ".join(n for n, r in results.items() if not r.extra["verified"]))

    table = pd.DataFrame([dict(algorithm=n, seconds=r.seconds, db_scans=r.db_scans, candidates=r.candidates,
                               itemsets=len(r.itemsets), max_len=r.max_len,
                               matches_mlxtend="yes" if r.extra["verified"] else
                               ("not checked" if r.extra["verified"] is None else "NO"))
                          for n, r in results.items()])
    if ref is not None:
        table.loc[len(table)] = dict(algorithm="mlxtend (single node, reference)", seconds=ref.seconds,
                                     db_scans=ref.db_scans, candidates=0, itemsets=len(ref.itemsets),
                                     max_len=ref.max_len, matches_mlxtend="-")
    colors = {n: common.ALGO_COLOR[n] for n in results}
    spark_rows = table[table.algorithm.isin(results)]
    charts = [("seconds", "Wall time (s)", ",.2f"), ("db_scans", "Full database scans", ",.2f"),
              ("candidates", "Itemsets whose support was counted", ",")]
    for col, (field, label, fmt) in zip(st.columns(3), charts):
        with col.container(border=True):
            st.altair_chart(common.metric_bars(spark_rows, field, label, "algorithm", colors, fmt=fmt),
                            use_container_width=True)
    common.runtime_caveat()
    st.dataframe(table, hide_index=True, use_container_width=True, column_config={
        "seconds": st.column_config.NumberColumn("seconds", format="%.2f"),
        "db_scans": st.column_config.NumberColumn("DB scans", format="%.2f"),
        "candidates": st.column_config.NumberColumn("candidates counted", format="localized"),
        "max_len": "longest", "matches_mlxtend": "matches mlxtend"})

    if "Apriori" in results:
        with st.expander("Apriori level by level (one full scan per row)"):
            lvl = pd.DataFrame(results["Apriori"].extra["per_level"])
            lvl["pruned (infrequent)"] = lvl["candidates"] - lvl["frequent"]
            st.dataframe(lvl, hide_index=True)
    if "DIC" in results:
        r = results["DIC"]
        st.caption(f"DIC used {r.extra['block_steps']} block steps of M = {r.extra['n_blocks']} blocks "
                   f"= {r.db_scans:.2f} scans, i.e. {r.extra['block_steps']} Spark jobs.")

    style.section("Browse what was found", "itemsets and the rules they produce")
    tab_sets, tab_rules = st.tabs([":material/category: Itemsets", ":material/arrow_right_alt: Association rules"])
    with tab_sets:
        browse_itemsets(any_res.itemsets, d.n_tx)
    with tab_rules:
        browse_rules(any_res.itemsets, d.n_tx)


def browse_itemsets(found, n):
    if not found:
        st.info("No itemset reaches this support.")
        return
    c1, c2 = st.columns([1, 3])
    max_len = max(map(len, found))
    size = c1.selectbox("Itemset size", ["any"] + list(range(1, max_len + 1)), index=min(2, max_len))
    query = c2.text_input("Filter by movie title", placeholder="e.g. Matrix")
    rows = [(k, c) for k, c in found.items() if size == "any" or len(k) == size]
    df = pd.DataFrame({"movies": [common.itemset_label(k) for k, _ in rows],
                       "size": [len(k) for k, _ in rows],
                       "baskets": [c for _, c in rows],
                       "support": [c / n for _, c in rows]})
    if query:
        df = df[df.movies.str.contains(query, case=False, regex=False)]
    df = df.sort_values("support", ascending=False)
    st.caption(f"{len(df):,} itemsets")
    st.dataframe(df, hide_index=True, use_container_width=True, height=380, column_config={
        "movies": st.column_config.TextColumn(width="large"),
        "support": st.column_config.ProgressColumn("support", format="%.3f", min_value=0,
                                                   max_value=float(df.support.max()) if len(df) else 1.0)})


def browse_rules(found, n):
    c1, c2, c3 = st.columns(3)
    conf = c1.slider("Minimum confidence", 0.3, 1.0, 0.6, 0.05)
    min_lift = c2.slider("Minimum lift", 1.0, 3.0, 1.2, 0.1,
                         help="Lift > 1: liking the antecedent makes the consequent more likely than average.")
    single = c3.toggle("Single-movie consequents only", value=True)
    rules = itemsets.rules_from_itemsets(found, n, conf)
    if rules.empty:
        st.info("No rules at this confidence. Lower the confidence or the support.")
        return
    rules = rules[rules.lift >= min_lift]
    if single:
        rules = rules[rules.consequent.apply(len) == 1]
    rules = rules.sort_values(["lift", "confidence"], ascending=False)
    view = pd.DataFrame({"if a user liked": rules.antecedent.apply(common.itemset_label),
                         "they also like": rules.consequent.apply(common.itemset_label),
                         "support": rules.support, "confidence": rules.confidence, "lift": rules.lift})
    st.caption(f"{len(view):,} rules, strongest lift first")
    st.dataframe(view, hide_index=True, use_container_width=True, height=380, column_config={
        "if a user liked": st.column_config.TextColumn(width="medium"),
        "they also like": st.column_config.TextColumn(width="medium"),
        "support": st.column_config.NumberColumn(format="%.3f"),
        "confidence": st.column_config.NumberColumn(format="%.2f"),
        "lift": st.column_config.NumberColumn(format="%.2f")})


def show_history():
    hist = pd.DataFrame(st.session_state.get("mining_history", []))
    if hist.empty or hist.min_support.nunique() < 2:
        st.caption("Run again at other support levels to build a runtime-vs-support comparison here.")
        return
    style.section("Your runs", "runtime vs. minimum support, one point per run")
    hist = hist.groupby(["algorithm", "min_support"], as_index=False).last()   # latest run per point
    colors = {a: common.ALGO_COLOR[a] for a in itemsets.ALGORITHMS if a in set(hist.algorithm)}
    base = alt.Chart(hist).encode(
        x=alt.X("min_support:Q", title="Minimum support (lower = harder)", scale=alt.Scale(reverse=True)),
        y=alt.Y("seconds:Q", title="Wall time, seconds (log scale)", scale=alt.Scale(type="log")),
        color=alt.Color("algorithm:N", scale=common.color_scale(colors), title=None,
                        legend=alt.Legend(orient="bottom")),
        tooltip=["algorithm", "min_support", alt.Tooltip("seconds:Q", format=".2f"),
                 alt.Tooltip("db_scans:Q", format=".2f", title="DB scans"),
                 alt.Tooltip("candidates:Q", format=","), alt.Tooltip("itemsets:Q", format=",")])
    chart = base.mark_line(strokeWidth=2) + base.mark_point(size=70, filled=True)
    with st.container(border=True):
        st.altair_chart(chart.properties(height=320), use_container_width=True)
    if st.button("Clear run history", icon=":material/delete:"):
        st.session_state["mining_history"] = []
        st.rerun()
