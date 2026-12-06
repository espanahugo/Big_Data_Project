"""Mission Control and an overview of the loaded NASA catalog."""

import base64
from pathlib import Path

import plotly.express as px
import streamlit as st

from exolab_web.catalog import CatalogUnavailable, catalog_summary, load_catalog
from exolab_web.ui import ASSETS

RESULTS = Path(__file__).resolve().parents[1] / "results"


def _navigate(destination):
    st.session_state.workspace = destination


@st.cache_data(show_spinner=False)
def _hero_image():
    image = ASSETS / "exoplanet.webp"
    if image.is_file():
        data = base64.b64encode(image.read_bytes()).decode("ascii")
        return f'<img src="data:image/webp;base64,{data}" alt="">'
    return ""


def _catalog_overview():
    st.subheader("Catalog overview")
    try:
        summary = catalog_summary()
        catalog = load_catalog()
    except CatalogUnavailable:
        st.info("The local NASA catalog is unavailable. Run `python setup_exolab.py --skip-rag` to prepare it, or explore the saved research results and synthetic light curves.")
        return

    metrics = st.columns(4)
    metrics[0].metric("Catalog planets", f"{summary['unique_planets']:,}")
    metrics[1].metric("Host stars", f"{catalog['hostname'].nunique():,}")
    metrics[2].metric("Discovery methods", f"{catalog['discoverymethod'].nunique():,}")
    metrics[3].metric("Missing mass estimates", f"{summary['missing_masses']:,}")
    st.caption("Local DuckDB snapshot · NASA Exoplanet Archive Planetary Systems, default records")

    yearly = catalog["disc_year"].dropna().astype(int).value_counts().sort_index().rename_axis("year").reset_index(name="planets")
    if not yearly.empty:
        with st.container(border=True):
            st.markdown("### Discoveries by year")
            fig = px.area(
                yearly, x="year", y="planets", template="exolab",
                labels={"year": "Discovery year", "planets": "Catalog planets"}, height=285,
            )
            fig.update_traces(line_color="#91B5FF", fillcolor="rgba(108,150,249,0.22)")
            fig.update_yaxes(rangemode="tozero")
            st.plotly_chart(fig, theme=None, config={"displaylogo": False})


def render():
    st.html(
        f'<section class="exo-hero">{_hero_image()}'
        '<div><div class="exo-eyebrow">Mission Control</div><h1>ExoLab AI</h1>'
        '<p>Explore confirmed exoplanets, analyze stellar light curves, and investigate '
        'the evidence behind a transit candidate.</p></div></section>'
    )
    features = (
        ("Exoplanet Explorer", "Search the NASA catalog and compare planetary properties.", "Explore catalog"),
        ("Transit Laboratory", "Analyze NASA photometry, a synthetic example, or your own light curve.", "Open transit lab"),
        ("AI Research Assistant", "Ask the Gemma agent to query the catalog and retrieve scientific sources.", "Open assistant"),
    )
    for column, (title, description, button) in zip(st.columns(3), features):
        with column, st.container(border=True):
            st.markdown(f"### {title}")
            st.write(description)
            st.button(button, on_click=_navigate, args=(title,), width="stretch")

    _catalog_overview()

    with st.container(border=True):
        figure, context = st.columns([1.7, 1])
        with figure:
            st.image(
                str(RESULTS / "figures" / "validation" / "Kepler-10_Kepler_Kepler_Quarter_02_heldout_validation.png"),
                caption="Saved project figure · Kepler-10, Quarter 2", width="stretch",
            )
        with context:
            st.subheader("Can a transit repeat on unseen data?")
            st.write("The Kepler-10 validation fits a period on the first part of the light curve, then checks the predicted transit windows on held-out observations.")
            st.button("View research results", on_click=_navigate, args=("Research Results",))
