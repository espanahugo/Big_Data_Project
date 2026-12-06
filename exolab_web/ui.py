"""Shared visual styling and layout primitives."""

from html import escape
from pathlib import Path

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

ASSETS = Path(__file__).with_name("assets")


def configure_ui():
    pio.templates["exolab"] = go.layout.Template(
        layout=go.Layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#0E182B",
            font={"family": "Inter, system-ui, sans-serif", "color": "#DCE7FA"},
            colorway=["#91B5FF", "#B69AFF", "#69D8D1", "#FFC68E", "#F69BB4"],
            xaxis={"gridcolor": "#25354E", "zerolinecolor": "#334665", "automargin": True},
            yaxis={"gridcolor": "#25354E", "zerolinecolor": "#334665", "automargin": True},
            margin={"l": 16, "r": 20, "t": 35, "b": 12},
            hoverlabel={"bgcolor": "#16233A", "font_color": "#EEF4FF"},
        )
    )
    st.html(ASSETS / "styles.css")


def page_intro(eyebrow: str, title: str, description: str):
    st.html(
        '<header class="exo-page-intro">'
        f'<div class="exo-eyebrow">{escape(eyebrow)}</div>'
        f'<h1>{escape(title)}</h1><p>{escape(description)}</p></header>'
    )
