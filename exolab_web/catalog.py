"""Browse the local NASA Planetary Systems snapshot stored by ExoLab."""

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import database
from exolab_web.ui import page_intro


class CatalogUnavailable(RuntimeError):
    """The local archive snapshot could not be used by the web app."""


_REQUIRED_COLUMNS = {
    "pl_name", "hostname", "discoverymethod", "disc_year", "pl_orbper",
    "pl_rade", "pl_bmasse", "pl_bmassprov", "pl_orbsmax", "st_mass", "st_rad",
}
_MEASUREMENTS = {
    "pl_orbper": "Orbital period",
    "pl_rade": "Planet radius",
    "pl_bmasse": "Catalog mass",
    "pl_orbsmax": "Semi-major axis",
    "st_mass": "Stellar mass",
    "st_rad": "Stellar radius",
}
_BLUE = "#70a6ff"
_VIOLET = "#a693ff"
_TEAL = "#56d8cc"


def _database_signature() -> tuple[Path, int, int]:
    path = database.DB_PATH
    try:
        info = path.stat()
    except FileNotFoundError as exc:
        raise CatalogUnavailable("The local NASA catalog has not been built yet.") from exc
    except OSError as exc:
        raise CatalogUnavailable("The local NASA catalog cannot be opened.") from exc
    return path, info.st_mtime_ns, info.st_size


@st.cache_data(show_spinner=False, max_entries=4)
def _read_catalog(signature: tuple[Path, int, int]) -> pd.DataFrame:
    planets = database.load_catalog()
    if not _REQUIRED_COLUMNS.issubset(planets.columns):
        raise CatalogUnavailable("The local catalog is missing the expected NASA columns.")
    if planets.empty:
        raise CatalogUnavailable("The local NASA catalog contains no records.")
    return planets


@st.cache_data(show_spinner=False, max_entries=4)
def _read_summary(signature: tuple[Path, int, int]) -> dict[str, int]:
    return database.get_catalog_summary()


def load_catalog() -> pd.DataFrame:
    """Read the existing DuckDB table and invalidate the cache after a rebuild."""
    try:
        return _read_catalog(_database_signature())
    except (OSError, duckdb.Error) as exc:
        raise CatalogUnavailable("The local DuckDB catalog cannot be read.") from exc


def catalog_summary() -> dict[str, int]:
    """Return the counts produced by the existing DuckDB catalog query."""
    try:
        return _read_summary(_database_signature())
    except (OSError, duckdb.Error) as exc:
        raise CatalogUnavailable("The local DuckDB catalog cannot be read.") from exc


def _density(planets: pd.DataFrame) -> pd.Series:
    """Match the scientific tools' mass-provenance rule and Earth density."""
    mass = planets["pl_bmasse"]
    radius = planets["pl_rade"]
    usable = (
        planets["pl_bmassprov"].eq("Mass")
        & mass.gt(0) & radius.gt(0)
        & np.isfinite(mass) & np.isfinite(radius)
    )
    return 5.51 * mass.where(usable) / radius.where(usable).pow(3)


def _filter(planets: pd.DataFrame) -> pd.DataFrame:
    search_col, method_col = st.columns(2)
    search = search_col.text_input(
        "Search planets or host stars", placeholder="e.g. Kepler-10", max_chars=120,
        help="Enter a full planet or host name to match it exactly, or search for part of a name.",
    ).strip()
    methods = sorted(planets["discoverymethod"].dropna().unique())
    selected_methods = method_col.multiselect("Discovery method", methods, placeholder="All methods")
    years = _year_filter(planets)
    if search:
        name = planets["pl_name"].str.casefold()
        host = planets["hostname"].str.casefold()
        term = search.casefold()
        matches = name.eq(term) | host.eq(term)
        if not matches.any():
            matches = name.str.contains(term, regex=False, na=False) | host.str.contains(term, regex=False, na=False)
        planets = planets.loc[matches]
    if selected_methods:
        planets = planets.loc[planets["discoverymethod"].isin(selected_methods)]
    if years is not None:
        planets = planets.loc[planets["disc_year"].between(*years)]
    return planets


def _year_filter(planets: pd.DataFrame) -> tuple[int, int] | None:
    years = planets["disc_year"].dropna().astype(int)
    if years.nunique() < 2:
        return None
    earliest, latest = int(years.min()), int(years.max())
    chosen = st.slider(
        "Discovery years", min_value=earliest, max_value=latest, value=(earliest, latest),
        help="A narrower range excludes entries whose discovery year is unavailable.",
    )
    return None if chosen == (earliest, latest) else chosen


def _chart(fig: go.Figure, *, key: str, height: int = 315) -> None:
    fig.update_layout(
        template="exolab", height=height, margin=dict(l=12, r=14, t=16, b=14),
    )
    st.plotly_chart(fig, width="stretch", key=key, config={"displaylogo": False})


def _discoveries(planets: pd.DataFrame) -> None:
    method_col, year_col = st.columns(2)
    with method_col:
        st.subheader("Discovery methods", anchor=False)
        methods = planets["discoverymethod"].fillna("Unspecified").value_counts().sort_values()
        fig = go.Figure(go.Bar(
            x=methods.values, y=methods.index, orientation="h", marker_color=_VIOLET,
            hovertemplate="%{y}<br>%{x:,} planets<extra></extra>",
        ))
        fig.update_xaxes(title="Catalog entries", rangemode="tozero")
        fig.update_yaxes(automargin=True)
        _chart(fig, key="catalog_methods")
    with year_col:
        st.subheader("Discoveries by year", anchor=False)
        years = planets["disc_year"].dropna().astype(int).value_counts().sort_index()
        if years.empty:
            st.info("No discovery years are available for this selection.")
        else:
            fig = go.Figure(go.Bar(
                x=years.index, y=years.values, marker_color=_BLUE,
                hovertemplate="%{x:.0f}<br>%{y:,} planets<extra></extra>",
            ))
            fig.update_xaxes(title="Discovery year", tickformat="d")
            fig.update_yaxes(title="Catalog entries", rangemode="tozero")
            _chart(fig, key="catalog_years")


def _histogram(series: pd.Series, unit: str, *, key: str, color: str) -> None:
    positive = series.loc[series.gt(0) & np.isfinite(series)].to_numpy(dtype=float)
    if len(positive) == 0:
        st.info("No positive measurements are available for this selection.")
        return
    counts, edges = np.histogram(np.log10(positive), bins=min(28, max(5, len(positive))))
    fig = go.Figure(go.Bar(
        x=(edges[:-1] + edges[1:]) / 2,
        y=counts,
        width=np.diff(edges) * 0.92,
        marker_color=color,
        customdata=10 ** np.column_stack((edges[:-1], edges[1:])),
        hovertemplate=f"%{{customdata[0]:.3g}} to %{{customdata[1]:.3g}} {unit}<br>"
        "%{y:,} planets<extra></extra>",
    ))
    fig.update_xaxes(title=f"log₁₀ of value in {unit}")
    fig.update_yaxes(title="Catalog entries", rangemode="tozero")
    _chart(fig, key=key)


def _measurements(planets: pd.DataFrame) -> None:
    radius_col, mass_col = st.columns(2)
    with radius_col:
        st.subheader("Planet radius", anchor=False)
        _histogram(planets["pl_rade"], "R⊕", key="catalog_radii", color=_BLUE)
    with mass_col:
        st.subheader("Catalog mass", anchor=False)
        _histogram(planets["pl_bmasse"], "M⊕", key="catalog_masses", color=_VIOLET)
    st.caption(
        "Distributions use positive values in logarithmic bins. Catalog mass includes "
        "measured masses, minimum masses, and model estimates where supplied by NASA."
    )
    st.subheader("Missing measurements", anchor=False)
    missing = planets[list(_MEASUREMENTS)].isna().sum().rename(index=_MEASUREMENTS)
    fig = go.Figure(go.Bar(
        x=missing.values / len(planets) * 100, y=missing.index, orientation="h",
        customdata=missing.values, marker_color=_TEAL,
        hovertemplate="%{y}<br>%{customdata:,} missing (%{x:.1f}%)<extra></extra>",
    ))
    fig.update_xaxes(title="Share of selected entries missing this value", range=[0, 100], ticksuffix="%")
    fig.update_yaxes(autorange="reversed", automargin=True)
    _chart(fig, key="catalog_missing", height=272)


def _densities(planets: pd.DataFrame, density: pd.Series) -> None:
    st.subheader("Compare bulk densities", anchor=False)
    st.caption(
        "Derived as 5.51 × mass in M⊕ ÷ (radius in R⊕)³. These point estimates use positive "
        "radii and masses with NASA provenance ‘Mass’ and omit measurement uncertainties."
    )
    eligible = planets.assign(density_g_cm3=density).dropna(subset=["density_g_cm3", "pl_name"])
    if eligible.empty:
        st.info("This selection has no entries with measurements eligible for a density estimate.")
        return
    st.caption(f"{len(eligible):,} entries in this selection have usable measurements. Earth is shown for reference.")
    ordered = eligible.sort_values("pl_name", key=lambda names: names.str.casefold())
    defaults = [name for name in ("55 Cnc e", "Kepler-10 b", "Kepler-22 b") if name in ordered["pl_name"].values]
    if not defaults:
        defaults = ordered["pl_name"].head(3).tolist()
    selected = st.multiselect(
        "Planets to compare", ordered["pl_name"].tolist(), default=defaults,
        max_selections=8, key="catalog_density_planets",
    )
    comparison = ordered.loc[ordered["pl_name"].isin(selected)].sort_values("density_g_cm3")
    if comparison.empty:
        st.info("Select one or more planets to compare their densities with Earth.")
        return
    fig = go.Figure(go.Bar(
        x=comparison["density_g_cm3"], y=comparison["pl_name"],
        orientation="h", marker_color=_TEAL,
        hovertemplate="%{y}<br>%{x:,.3f} g/cm³<extra></extra>",
    ))
    fig.add_vline(x=5.51, line_color="#d7dfef", line_dash="dash", annotation_text="Earth")
    fig.update_xaxes(title="Bulk density (g/cm³)", range=[0, max(5.51, comparison["density_g_cm3"].max()) * 1.15])
    fig.update_yaxes(automargin=True)
    _chart(fig, key="catalog_density", height=max(245, len(comparison) * 38 + 85))


def _number(value: object, unit: str = "", *, significant: int = 5) -> str:
    if pd.isna(value):
        return "Unavailable"
    return f"{value:.{significant}g}{' ' + unit if unit else ''}"


def _measurement(planet: pd.Series, field: str, unit: str) -> str:
    central = _number(planet[field], unit)
    upper = planet.get(f"{field}err1")
    lower = planet.get(f"{field}err2")
    if pd.isna(planet[field]) or (pd.isna(upper) and pd.isna(lower)):
        return central
    bounds = []
    if not pd.isna(upper):
        bounds.append(f"+{abs(upper):.3g}")
    if not pd.isna(lower):
        bounds.append(f"−{abs(lower):.3g}")
    return f"{central} ({' / '.join(bounds)} {unit})"


def _profile(planets: pd.DataFrame, density: pd.Series) -> None:
    names = sorted(planets["pl_name"].dropna().unique(), key=str.casefold)
    selected = st.selectbox("Planet", names, placeholder="Select a catalog planet", index=0 if names else None)
    if selected is None:
        st.info("Select a planet to inspect its available catalog properties.")
        return
    planet = planets.loc[planets["pl_name"].eq(selected)].iloc[0]
    st.subheader(selected, anchor=False)
    st.caption("NASA Exoplanet Archive · Planetary Systems default row")
    transit_flag = {0: "No", 1: "Yes"}.get(planet.get("tran_flag"))
    rows = [
        ("Host star", planet["hostname"]),
        ("Discovery method", planet["discoverymethod"]),
        ("Discovery year", _number(planet["disc_year"])),
        ("Recorded transit flag", transit_flag),
        ("Orbital period", _measurement(planet, "pl_orbper", "days")),
        ("Semi-major axis", _number(planet["pl_orbsmax"], "AU")),
        ("Planet radius", _measurement(planet, "pl_rade", "R⊕")),
        ("Catalog mass", _number(planet["pl_bmasse"], "M⊕")),
        ("Mass provenance", planet["pl_bmassprov"]),
        ("Derived bulk density", _number(density.loc[planet.name], "g/cm³", significant=4)),
        ("Stellar radius", _number(planet["st_rad"], "R☉")),
        ("Stellar mass", _number(planet["st_mass"], "M☉")),
    ]
    properties = pd.DataFrame(rows, columns=["Property", "Value"]).fillna("Unavailable")
    st.dataframe(properties, width="stretch", height="content", hide_index=True)


def render() -> None:
    page_intro(
        "NASA CATALOG", "Exoplanet Explorer",
        "Search confirmed planets, compare discovery trends, and inspect the measurements behind each catalog entry.",
    )
    try:
        planets = load_catalog()
    except CatalogUnavailable as exc:
        st.warning(str(exc))
        st.markdown("Run the catalog setup from the repository root, then reload this page.")
        st.code("python setup_exolab.py --skip-rag", language="bash")
        return

    st.caption("Data source · Local DuckDB snapshot of the NASA Exoplanet Archive Planetary Systems table")
    filtered = _filter(planets)
    if filtered.empty:
        st.info("No catalog entries match your search and filters.")
        return

    density = _density(filtered)
    entries, hosts, usable = st.columns(3)
    entries.metric("Matching entries", f"{len(filtered):,}")
    hosts.metric("Host stars", f"{filtered['hostname'].nunique():,}")
    usable.metric("Density estimates", f"{density.count():,}")

    discoveries, measurements, comparisons, profile = st.tabs(
        ["Discoveries", "Measurements", "Density", "Planet profile"],
    )
    with discoveries:
        _discoveries(filtered)
    with measurements:
        _measurements(filtered)
    with comparisons:
        _densities(filtered, density)
    with profile:
        _profile(filtered, density)
    st.caption("Catalog counts and distributions depend on the snapshot and reflect observational selection effects.")
