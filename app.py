"""Big Data Algorithm Lab: an interactive front end for the PySpark algorithm comparison.

Run with:  streamlit run app.py
"""
from pathlib import Path

import streamlit as st

from src.spark_lab import session
from ui import common, style
from ui.nav import SECTIONS

ASSETS = Path(__file__).parent / "ui" / "assets"

st.set_page_config(page_title="Big Data Algorithm Lab", page_icon=str(ASSETS / "mark.svg"), layout="wide")
page = st.navigation(SECTIONS)
style.inject()
st.logo(str(ASSETS / "logo.svg"), size="large", icon_image=str(ASSETS / "mark.svg"))

page.run()

# Drawn after the page so the main area shows its own loading state first.
with st.sidebar:
    d = common.movielens()
    st.html(f"""<div class="lab-side"><div class="live"><i></i>Spark running</div><br>
        <b>Apache Spark {common.spark().version}</b> · local mode<br>
        {session.NUM_PARTITIONS} partitions · seed {session.SEED}<br>
        <b>MovieLens</b> · {d.n_ratings:,} ratings<br>
        {d.n_users:,} users · {d.n_movies:,} movies</div>""")
    st.caption("Results are cached per setting, so repeat runs are instant.")
