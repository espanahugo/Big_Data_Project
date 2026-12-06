"""Streamlit entry point for the ExoLab AI research workspace."""

from importlib import import_module

import streamlit as st

from exolab_web.ui import configure_ui

PAGES = {
    "Mission Control": "home",
    "AI Research Assistant": "assistant",
    "Exoplanet Explorer": "catalog",
    "Transit Laboratory": "transit",
    "Research Results": "research",
    "About / Methodology": "about",
}


def main():
    st.set_page_config(page_title="ExoLab AI", page_icon="◉", layout="wide")
    configure_ui()
    with st.sidebar:
        st.html(
            '<div class="exo-brand"><span class="exo-brand-mark" aria-hidden="true">◉</span>'
            '<div>ExoLab AI<small>Exoplanet research</small></div></div>'
        )
        page = st.radio("Workspace", list(PAGES), key="workspace")
        st.markdown("---")
        st.caption("Group 14 · Big Data & Physics")
        st.markdown("[Project repository ↗](https://github.com/espanahugo/Big_Data_Project)")
    module = import_module(f"exolab_web.{PAGES[page]}")
    module.render()


if __name__ == "__main__":
    main()
