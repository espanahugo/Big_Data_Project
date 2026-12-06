"""Visualize the evaluation artifacts committed under results/."""

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from exolab_web.ui import page_intro

RESULTS = Path(__file__).resolve().parents[1] / "results"
CONFIGURATIONS = {
    "baseline": "Gemma only",
    "rag_only": "Gemma + RAG",
    "agent": "Full ExoLab AI",
}
CONFIG_COLORS = ["#708aac", "#ad92ff", "#57b9ff"]
QUERY_COLUMNS = ["lookup_seconds", "count_valid_seconds", "top10_density_seconds"]


def chart_layout(figure: go.Figure, height: int = 310) -> go.Figure:
    figure.update_layout(template="exolab", height=height, margin=dict(l=12, r=12, t=16, b=24))
    return figure


def comparison_chart(values, labels, axis_title, maximum=None) -> go.Figure:
    figure = go.Figure(
        go.Bar(
            x=list(CONFIGURATIONS.values()),
            y=values,
            marker_color=CONFIG_COLORS,
            text=labels,
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{x}<br>%{text}<extra></extra>",
        )
    )
    figure.update_xaxes(tickangle=0)
    if maximum is not None:
        figure.update_yaxes(range=[0, maximum], title=axis_title)
    else:
        figure.update_yaxes(rangemode="tozero", title=axis_title)
    return chart_layout(figure)


def show_agent_evaluation(metrics: dict) -> None:
    counts = metrics["questions"]
    st.markdown(
        f"Each configuration answered the same **{counts['total']} prompts**. The "
        f"evaluation used **{counts['numeric']} catalog questions** and "
        f"**{counts['documentation']} documentation questions**. All three used Gemma, "
        "and the full agent could call the scientific tools."
    )
    accuracy = [metrics["numeric"][kind] for kind in CONFIGURATIONS]
    documentation = [metrics["documentation_review"][kind] for kind in CONFIGURATIONS]
    latency = [metrics["latency_seconds"][kind] for kind in CONFIGURATIONS]

    left, right = st.columns(2)
    with left.container(border=True):
        st.subheader("Numerical accuracy")
        st.plotly_chart(comparison_chart(
            [item["accuracy"] * 100 for item in accuracy],
            [f"{item['correct']}/{item['completed']}" for item in accuracy],
            "Correct answers (%)",
            maximum=108,
        ), theme=None)
        st.caption(
            "Answers were compared with reference values from the same DuckDB snapshot. "
            "The allowed absolute error was the larger of 0.005 or 1% of the reference value."
        )
    with right.container(border=True):
        st.subheader("Scientific explanation scores")
        st.plotly_chart(comparison_chart(
            [item["mean_score_0_to_2"] for item in documentation],
            [f"{item['mean_score_0_to_2']:.1f} / 2" for item in documentation],
            "Mean human score",
            maximum=2.2,
        ), theme=None)
        st.caption("Human reviewers scored the five documentation answers per configuration on a 0–2 scale.")

    with st.container(border=True):
        st.subheader("Response latency")
        figure = go.Figure()
        for field, label, color in [("median", "Median", "#57b9ff"), ("mean", "Mean", "#ad92ff")]:
            figure.add_bar(
                x=list(CONFIGURATIONS.values()),
                y=[item[field] for item in latency],
                name=label,
                marker_color=color,
                hovertemplate="%{x}<br>%{y:.3f} s<extra>%{fullData.name}</extra>",
            )
        figure.update_layout(barmode="group", legend=dict(orientation="h", y=1.05))
        figure.update_yaxes(title="Latency (seconds)", rangemode="tozero")
        st.plotly_chart(chart_layout(figure), theme=None)
        st.caption(
            f"{counts['total']} timed responses per configuration in the saved run. "
            "Latency depends on hardware, model settings, and workload."
        )
    st.caption(
        "These results describe a small, project-specific test suite. Numeric scores reflect "
        "access to the catalog as well as the ability to extract and report values."
    )


def show_retrieval(metrics: dict, reviews: pd.DataFrame) -> None:
    retrieval = metrics["rag_retrieval"]
    relevance, matches = st.columns(2)
    relevance.metric("Mean passage relevance", f"{retrieval['mean_passage_relevance_0_to_2']:.3f} / 2")
    matches.metric(
        "Reference URL in first three results",
        f"{retrieval['reference_url_in_top3']} / {retrieval['questions_with_retrieval']}",
    )
    st.markdown(
        f"Human reviewers scored **{retrieval['human_scored_passages']} passages** across "
        f"**{retrieval['questions_with_retrieval']} documentation questions**. An exact "
        "URL match measures whether the expected source appeared. Verifying a claim "
        "requires checking the supporting text."
    )
    ranks = [1, 2, 3]
    scores = reviews[[f"source_{rank}_relevance_0_2" for rank in ranks]]
    topics = reviews["id"].str.removeprefix("doc_").str.replace("_", " ").str.capitalize()
    figure = go.Figure(go.Heatmap(
        x=[f"Result {rank}" for rank in ranks],
        y=topics,
        z=scores.to_numpy(),
        text=scores.to_numpy(),
        texttemplate="%{text}",
        textfont=dict(color="white"),
        colorscale=[[0, "#172639"], [0.5, "#47417c"], [1, "#156291"]],
        zmin=0,
        zmax=2,
        xgap=3,
        ygap=3,
        showscale=False,
        hovertemplate="%{y}<br>%{x} · %{z}/2<extra></extra>",
    ))
    figure.update_yaxes(autorange="reversed")
    st.plotly_chart(chart_layout(figure), theme=None)
    with st.expander("Inspect scored passages"):
        question = st.selectbox("Documentation question", reviews["question"])
        row = reviews.loc[reviews["question"] == question].iloc[0]
        st.link_button("Open expected reference", row["reference_url"])
        for rank in ranks:
            score = row[f"source_{rank}_relevance_0_2"]
            st.markdown(f"**Result {rank} · {score}/2**")
            st.markdown(row[f"source_{rank}_passage"])
            st.link_button(f"Open source {rank}", row[f"source_{rank}_url"])


def benchmark_chart(rows: pd.DataFrame, field: str, unit: str, title: str) -> go.Figure:
    figure = go.Figure()
    for engine, label, color in [("pandas", "Pandas", "#ad92ff"), ("duckdb", "DuckDB", "#57b9ff")]:
        series = rows.loc[rows["engine"] == engine].sort_values("rows")
        figure.add_scatter(
            x=series["rows"],
            y=series[field],
            name=label,
            mode="lines+markers",
            line=dict(color=color, width=3),
            marker=dict(size=8),
            hovertemplate=f"%{{x:,.0f}} rows<br>%{{y:,.3f}} {unit}<extra>%{{fullData.name}}</extra>",
        )
    row_counts = sorted(rows["rows"].unique())
    figure.update_xaxes(
        type="log", tickvals=row_counts, ticktext=[f"{rows:,}" for rows in row_counts], title="Dataset rows"
    )
    figure.update_yaxes(title=title, rangemode="tozero")
    figure.update_layout(legend=dict(orientation="h", y=1.05))
    return chart_layout(figure)


def show_benchmark(rows: pd.DataFrame) -> None:
    original_rows = rows["rows"].min()
    repeat_sizes = " and ".join(f"{size:,}" for size in sorted(rows["rows"].unique())[1:])
    st.markdown(
        f"The benchmark used the **{original_rows:,}-row NASA catalog snapshot** and "
        f"synthetic replications at **{repeat_sizes} rows**. "
        "Pandas loaded CSV into memory and DuckDB opened a persistent table."
    )
    plotted = rows.assign(warm_query_ms=rows[QUERY_COLUMNS].sum(axis=1) * 1_000)
    left, right = st.columns(2)
    with left.container(border=True):
        st.subheader("Warm query time")
        st.plotly_chart(benchmark_chart(plotted, "warm_query_ms", "ms", "Query time (ms)"), theme=None)
        st.caption("Sum of median times for catalog lookup, valid-data count, and top-ten density.")
    with right.container(border=True):
        st.subheader("Peak process memory")
        st.plotly_chart(benchmark_chart(plotted, "peak_rss_mib", "MiB", "Peak RSS (MiB)"), theme=None)
        st.caption("Peak resident memory (RSS) was sampled in separate workers for each engine and size.")
    with st.expander("Benchmark measurements"):
        st.dataframe(rows, hide_index=True, column_config={
            "rows": "Rows",
            "engine": "Engine",
            "csv_mib": "CSV (MiB)",
            "db_import_seconds": "DuckDB import (s)",
            "open_seconds": "Open/load (s)",
            "lookup_seconds": "Lookup (s)",
            "count_valid_seconds": "Valid count (s)",
            "top10_density_seconds": "Density query (s)",
            "peak_rss_mib": "Peak RSS (MiB)",
            "extra_peak_rss_mib": "Incremental peak RSS (MiB)",
        })
    st.caption(
        "Warm timings exclude initial table construction and CSV loading. These measurements "
        "describe single-machine workloads. The larger sizes repeat catalog rows."
    )


def show_kepler_diagnostics() -> None:
    st.subheader("Kepler-10 · Quarter 2")
    st.markdown(
        "These saved plots come from one Kepler observing quarter. The full-series Box Least Squares "
        "search identified a **0.837735-day** candidate period. The chronological test fit a "
        "**0.8379395-day** period on the first 60% of observations and compared the fixed "
        "prediction with the remaining 40%."
    )
    search, validation = st.columns(2)
    for column, title, relative_path, caption in (
        (search, "Full-series transit search", "bls/Kepler-10_Kepler_Kepler_Quarter_02_bls.png",
         "Detrended photometry, BLS depth signal-to-noise by trial period, and phase-folded flux."),
        (validation, "Held-out validation", "validation/Kepler-10_Kepler_Kepler_Quarter_02_heldout_validation.png",
         "Chronological split, training-only BLS, and held-out flux relative to predicted mid-transits."),
    ):
        with column.container(border=True):
            st.markdown(f"**{title}**")
            image = RESULTS / "figures" / relative_path
            if image.is_file():
                st.image(str(image), caption=caption, width="stretch")
            else:
                st.info("The saved diagnostic figure is missing from this checkout.")
    st.caption(
        "This checks repeatability within one quarter of one target. Planet confirmation requires "
        "follow-up that can address stellar, instrumental, and other astrophysical explanations."
    )


def render() -> None:
    page_intro(
        "Evaluation & benchmarks",
        "Research Results",
        "Explore the project's saved model evaluation, database benchmark, and Kepler-10 transit diagnostics.",
    )
    try:
        metrics_path = RESULTS / "evaluation" / "metrics.json"
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        reviews = pd.read_csv(RESULTS / "evaluation" / "rag_retrieval_review.csv")
        benchmark = pd.read_csv(RESULTS / "benchmark" / "results.csv")
    except (OSError, ValueError):
        st.warning("The saved evaluation or benchmark files could not be read from this checkout.")
        show_kepler_diagnostics()
        return

    agent_tab, retrieval_tab, benchmark_tab, kepler_tab = st.tabs([
        "Model evaluation", "Source retrieval", "Database performance", "Kepler-10 diagnostics"
    ])
    with agent_tab:
        show_agent_evaluation(metrics)
    with retrieval_tab:
        show_retrieval(metrics, reviews)
    with benchmark_tab:
        show_benchmark(benchmark)
    with kepler_tab:
        show_kepler_diagnostics()
