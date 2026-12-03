"""Page registry, shared by app.py (navigation) and the overview page (links)."""
import streamlit as st

from ui import classification_page, clustering_page, itemsets_page, overview_page, recommend_page

PAGES = {
    "overview": st.Page(overview_page.render, title="Overview", icon=":material/space_dashboard:",
                        url_path="overview", default=True),
    "itemsets": st.Page(itemsets_page.render, title="Frequent itemsets", icon=":material/join_inner:",
                        url_path="itemsets"),
    "recommend": st.Page(recommend_page.render, title="Rule recommender", icon=":material/movie:",
                         url_path="recommend"),
    "clustering": st.Page(clustering_page.render, title="Clustering", icon=":material/bubble_chart:",
                          url_path="clustering"),
    "decision-tree": st.Page(classification_page.render, title="Decision tree", icon=":material/account_tree:",
                             url_path="decision-tree"),
}

SECTIONS = {
    "Start": [PAGES["overview"]],
    "Association rules": [PAGES["itemsets"], PAGES["recommend"]],
    "Machine learning": [PAGES["clustering"], PAGES["decision-tree"]],
}
