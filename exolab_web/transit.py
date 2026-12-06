"""Streamlit workbench for MAST photometry and independent light curves."""

import json
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from exolab_web.transit_data import (
    MAX_MEASUREMENTS,
    MAX_UPLOAD_MIB,
    ROOT,
    SAMPLES,
    UPLOAD_SUFFIXES,
    ObservationIssue,
    analyze_sample,
    analyze_uploaded_curve,
    available_nasa_segments,
    cached_nasa_segments,
    run_nasa_analysis,
    validate_target,
)
from exolab_web.ui import page_intro

_STATUS_LABELS = {
    "promising_periodic_dimming_candidate": "Promising periodic dimming candidate",
    "weak_or_ambiguous_periodic_dimming": "Weak or ambiguous periodic dimming",
    "requires_eclipsing_binary_vetting": "Eclipsing-binary vetting needed",
    "insufficient_covered_transits": "Insufficient covered transits",
    "insufficient_timespan_for_periodic_search": "Insufficient time span for a period search",
}


def _figure(x_label, y_label):
    return go.Figure(layout=go.Layout(
        template="exolab",
        height=365,
        xaxis_title=x_label,
        yaxis_title=y_label,
        legend={"orientation": "h", "y": 1.03, "x": 0},
        margin={"t": 45, "b": 35},
    ))


def _plot(figure, key):
    st.plotly_chart(figure, key=key, width="stretch", config={"displaylogo": False})


def _points(x, y, name, color, size=4, opacity=0.65):
    trace = go.Scattergl if len(x) > 10_000 else go.Scatter
    return trace(x=x, y=y, mode="markers", name=name,
                 marker={"color": color, "size": size, "opacity": opacity})


def _observation_charts(data):
    chart_names = ["Light curve", "BLS periodogram", "Folded transit"] if "periods" in data else ["Light curve"]
    charts = st.tabs(chart_names)
    with charts[0]:
        light_curve = _figure("Time since first observation (days)", "Relative flux − 1 (ppm)")
        time_origin = data["raw_time"][0]
        light_curve.add_trace(_points(data["raw_time"] - time_origin, (data["raw_flux"] - 1) * 1e6,
                                      "Normalized input", "#A1B5D2", opacity=0.40))
        light_curve.add_trace(_points(data["time"] - time_origin, (data["flux"] - 1) * 1e6,
                                      "Used in analysis", "#91B5FF"))
        _plot(light_curve, "transit_timeline")
    if len(charts) == 1:
        return

    with charts[1]:
        periodogram = _figure("Trial period (days)", "BLS depth signal-to-noise")
        periodogram.add_scattergl(x=data["periods"], y=data["power"], mode="lines",
                                  name="BLS power", line={"color": "#91B5FF", "width": 1.5})
        periodogram.update_xaxes(type="log")
        periodogram.add_vline(x=data["period"], line_dash="dash", line_color="#B69AFF")
        _plot(periodogram, "transit_bls")
        st.caption("The marked peak is the highest-scoring trial period. Nearby peaks can be aliases.")

    with charts[2]:
        period, epoch, duration = (data[key] for key in ("period", "epoch", "duration"))
        half_width = min(period * 0.35, 3 * duration)
        offsets = (data["time"] - epoch + period / 2) % period - period / 2
        near = np.abs(offsets) <= half_width
        hours = offsets[near] * 24
        ppm = (data["flux"][near] - 1) * 1e6
        folded = _figure("Time from fitted mid-transit (hours)", "Relative flux − 1 (ppm)")
        folded.add_trace(_points(hours, ppm, "Individual observations", "#91B5FF", opacity=0.45))
        edges = np.linspace(-half_width * 24, half_width * 24, 41)
        counts = np.histogram(hours, bins=edges)[0]
        sums = np.histogram(hours, bins=edges, weights=ppm)[0]
        centers = (edges[:-1] + edges[1:]) / 2
        occupied = counts > 0
        folded.add_scatter(x=centers[occupied], y=sums[occupied] / counts[occupied],
                           mode="markers", name="Bin mean", marker={"color": "#69D8D1", "size": 7})
        folded.add_vrect(x0=-duration * 12, x1=duration * 12, fillcolor="#B69AFF",
                         opacity=0.15, line_width=0, layer="below")
        _plot(folded, "transit_folded")
        st.caption("The shaded interval marks the duration of the fitted BLS box.")


def _metric_values(values):
    for column, (label, value, units, format_code) in zip(st.columns(len(values)), values):
        formatted = f"{value:{format_code}}{units}" if value is not None else "Unavailable"
        column.metric(label, formatted)


def _heldout(result):
    st.subheader("Held-out validation")
    validation = result.get("validation")
    if validation is None:
        st.info(result["validation_issue"])
        return
    summary = validation["summary"]
    st.caption(
        f"The fit used the first 60% of the light curve ({summary['n_training_observations']:,} usable points). "
        f"It was evaluated on the last 40% ({summary['n_heldout_observations']:,} usable points) with its ephemeris fixed."
    )
    _metric_values([
        ("Training-only period", summary["trained_period_days"], " d", ".6f"),
        ("Held-out mean depth", summary["heldout_observed_mean_depth_ppm"], " ppm", ",.1f"),
        ("Predicted events covered", summary["predicted_transit_events_with_at_least_2_observations"], "", ",d"),
        ("MSE reduction vs constant flux", summary["heldout_fractional_mse_improvement"], "", "+.1%"),
    ])
    st.caption("The depth uncertainty assumes independent residuals.")
    with st.expander("Held-out diagnostics"):
        st.image(validation["diagnostic_plot"], width="stretch")


def _candidate_properties(summary):
    ratio = summary.get("radius_ratio_planet_to_star_approx")
    if ratio is not None:
        st.subheader("Conditional physical estimates")
        _metric_values([
            ("Radius ratio Rₚ/R★", ratio, "", ".4f"),
            ("Candidate radius", summary.get("planet_radius_earth_approx"), " R⊕", ".3f"),
            ("Approximate orbital distance", summary.get("orbital_distance_au_approx"), " AU", ".4f"),
        ])
        st.markdown(
            "The small-planet approximation gives $R_p/R_\\star \\approx \\sqrt{\\delta}$. "
            "An absolute radius requires a stellar radius, and an orbital distance requires a stellar mass. "
            "These estimates assume the dimming is a transit and omit propagated uncertainties."
        )
    vetting = summary.get("candidate_vetting")
    if vetting:
        with st.expander("Candidate vetting"):
            _metric_values([
                ("Events with data", vetting["transit_events_with_observations"], "", ",d"),
                ("Median event depth", vetting["median_event_depth_ppm"], " ppm", ",.1f"),
                ("Odd/even depth difference", vetting["odd_even_relative_depth_difference"], "", ".1%"),
            ])
            st.caption("The odd/even diagnostic is exploratory. A marked difference can indicate an eclipsing binary.")


def _show_result(result, label):
    summary = result["summary"]
    nasa = "mission" in summary
    st.divider()
    st.subheader(label, anchor=False)
    if nasa:
        st.caption(f"{result['source']} · PDCSAP median-normalized flux · BJD TDB timestamps")
        fields = ("candidate_period_days", "candidate_transit_depth_ppm", "candidate_transit_duration_hours", "bls_depth_snr")
        values = [summary.get(field) for field in fields]
        status = "BLS periodic dimming candidate"
    else:
        st.caption(result["source"])
        fields = ("orbital_period_days", "transit_depth_ppm", "transit_duration_hours", "approximate_white_noise_snr")
        values = [summary.get(field) for field in fields]
        best_fit = summary.get("diagnostic_best_bls_fit")
        if best_fit:
            values = [best_fit.get(field) for field in ("period_days", "depth_ppm", "duration_hours", "approximate_snr")]
        status = _STATUS_LABELS[summary["status"]]
    if summary.get("diagnostic_best_bls_fit"):
        st.warning(f"**{status}.** The numbers below describe a diagnostic fit only.")
    else:
        st.markdown(f"**{status}**")
    _metric_values([
        ("Fitted period", values[0], " d", ".6f"),
        ("Transit depth", values[1], " ppm", ",.1f"),
        ("Fitted duration", values[2], " h", ".2f"),
        ("BLS depth SNR" if nasa else "White-noise SNR (approx.)", values[3], "", ".2f"),
    ])
    count = summary.get("n_used_after_preprocessing", summary.get("observation_count"))
    baseline = summary.get("observation_baseline_days", summary.get("baseline_days"))
    st.caption(f"{count:,} measurements used · {baseline:,.2f} day baseline")
    _observation_charts(result["plot_data"])
    if nasa:
        _heldout(result)
    else:
        _candidate_properties(summary)
    with st.expander("Preprocessing and diagnostic figure"):
        preprocessing = summary.get("preprocessing", "")
        if isinstance(preprocessing, str):
            st.write(preprocessing)
        else:
            st.json(preprocessing, expanded=False)
        st.image(result["diagnostic_plot"], width="stretch")
    downloads = st.columns(2)
    downloadable = {"source": result["source"], "analysis": summary}
    if "validation" in result:
        downloadable["heldout_validation"] = result["validation"]["summary"]
    elif "validation_issue" in result:
        downloadable["heldout_validation_issue"] = result["validation_issue"]
    downloads[0].download_button("Download analysis JSON", json.dumps(downloadable, indent=2),
                                 "exolab-analysis.json", "application/json", on_click="ignore")
    downloads[1].download_button("Download diagnostic PNG", result["diagnostic_plot"],
                                 "exolab-diagnostics.png", "image/png", on_click="ignore")


def _nasa():
    st.subheader("NASA observations", anchor=False)
    st.write("Find processed Kepler or TESS photometry in NASA MAST and search for recurring dimming in one observing segment.")
    columns = st.columns([1.7, 1])
    target = columns[0].text_input("Stellar host or catalog identifier", "Kepler-10", max_chars=60).strip()
    mission = columns[1].selectbox("Mission", ["Kepler", "TESS"])
    query = (target, mission)
    if st.button("Find available observations", key="transit_nasa_lookup", type="primary"):
        with st.spinner("Searching NASA MAST for public light curves…"):
            try:
                segments = available_nasa_segments(target, mission)
                st.session_state["transit_nasa_lookup_result"] = (query, segments, None)
            except ObservationIssue as error:
                st.session_state["transit_nasa_lookup_result"] = (query, [], str(error))
            except ImportError:
                st.error("Install the project’s scientific dependencies to query NASA MAST.")
    cached = cached_nasa_segments(target, mission)
    lookup = st.session_state.get("transit_nasa_lookup_result")
    available = []
    if lookup and lookup[0] == query:
        available, issue = lookup[1:]
        if issue:
            st.warning(issue)
        elif not available:
            st.info("MAST returned no supported light-curve products for this target and mission.")
    segments = sorted(set(cached) | set(available))
    if not segments:
        with st.expander("Published Kepler-10 example"):
            st.caption("Precomputed NASA photometry analysis from the project’s Kepler Quarter 2 experiment.")
            st.image(ROOT / "results" / "figures" / "bls" / "Kepler-10_Kepler_Kepler_Quarter_02_bls.png", width="stretch")
        return
    segment_name = "Quarter" if mission == "Kepler" else "Sector"
    segment = st.selectbox(segment_name, segments, format_func=lambda value: f"{segment_name} {value:02d}")
    if segment in cached:
        st.caption("This segment is available in the server’s local photometry cache.")
    observation = (target, mission, segment)
    if st.button("Run transit analysis", key="transit_run_nasa", type="primary"):
        st.session_state.pop("transit_nasa_result", None)
        with st.spinner("Running BLS and checking fixed predictions on held-out data…"):
            try:
                validate_target(target)
                st.session_state["transit_nasa_result"] = (observation, run_nasa_analysis(*observation))
            except ObservationIssue as error:
                st.error(str(error))
            except ImportError:
                st.error("Install the project’s scientific dependencies to analyze NASA light curves.")
    saved = st.session_state.get("transit_nasa_result")
    if saved and saved[0] == observation:
        _show_result(saved[1], f"{target} · {mission} {segment_name} {segment:02d}")


def _form_options(sample):
    columns = st.columns(2)
    radius = columns[0].number_input("Stellar radius (solar radii)", min_value=0.001, value=None, step=0.05,
                                     placeholder="Optional")
    mass = columns[1].number_input("Stellar mass (solar masses)", min_value=0.001, value=None, step=0.05,
                                    placeholder="Optional")
    with st.expander("Time and period settings"):
        time_unit = "days" if sample else st.selectbox("Table time unit", ["days", "hours"],
                                                       help="Recognized FITS timestamps are handled in days.")
        left, right = st.columns(2)
        minimum = left.number_input("Minimum period (days)", min_value=0.20, value=0.40, step=0.1)
        maximum = right.number_input("Maximum period (days)", min_value=0.21, value=20.0, step=1.0)
    return dict(stellar_radius_solar=radius, stellar_mass_solar=mass, time_unit=time_unit,
                min_period_days=minimum, max_period_days=maximum)


def _independent(sample=False):
    mode = "sample" if sample else "upload"
    if sample:
        st.subheader("Synthetic examples", anchor=False)
        st.write("Run the same pipeline on a simulated light curve from the repository. This workflow works without MAST or Ollama.")
    else:
        st.subheader("Analyze your own star", anchor=False)
        st.write("Upload a light curve with time and flux or magnitude columns. An uncertainty column is optional. "
                 "FITS must be a recognized one-dimensional light-curve product.")
        st.caption(f"Up to {MAX_UPLOAD_MIB} MiB and {MAX_MEASUREMENTS:,} measurements. "
                   "The temporary on-disk upload is removed after analysis.")
    with st.form(f"transit_{mode}_form"):
        if sample:
            selected = st.selectbox("Sample light curve", SAMPLES.keys())
        else:
            upload = st.file_uploader("Upload a light curve", type=sorted(suffix[1:] for suffix in UPLOAD_SUFFIXES))
        options = _form_options(sample)
        submit = st.form_submit_button("Run sample analysis" if sample else "Analyze light curve",
                                       type="primary", key=f"transit_run_{mode}")
    result_key = f"transit_{mode}_result"
    if submit:
        st.session_state.pop(result_key, None)
        if not sample and upload is None:
            st.info("Choose a light-curve file to start an analysis.")
            return
        if options["min_period_days"] >= options["max_period_days"]:
            st.warning("The maximum period must be greater than the minimum period.")
            return
        with st.spinner("Preparing photometry and searching trial periods…"):
            try:
                if sample:
                    result = analyze_sample(selected, **options)
                    result["source"] = "Simulated light curve · bundled repository example"
                    result_title = selected
                else:
                    result = analyze_uploaded_curve(upload.name, upload.getbuffer(), **options)
                    result["source"] = "User-provided photometry · analyzed in this session"
                    result_title = f"Uploaded {Path(upload.name).suffix[1:].upper()} light curve"
                st.session_state[result_key] = (result, result_title)
            except ObservationIssue as error:
                st.error(str(error))
            except ImportError:
                st.error("Install the project’s scientific dependencies to analyze light curves.")
    saved = st.session_state.get(result_key)
    if saved:
        _show_result(*saved)


def render():
    page_intro("Photometry & signal analysis", "Transit Laboratory",
               "Find recurring stellar dimming with Box Least Squares and inspect the evidence behind each candidate.")
    mode = st.radio("Observation workflow", ["NASA observations", "Analyze your own star", "Synthetic examples"],
                    horizontal=True, key="transit_workflow", label_visibility="collapsed")
    if mode == "NASA observations":
        _nasa()
    else:
        _independent(sample=mode == "Synthetic examples")
    st.info("A transit-like signal needs follow-up observations. Stellar variability, eclipsing binaries, blending, "
            "sampling aliases, and instrumental effects can mimic a transit. Light curves alone provide neither "
            "a planetary mass nor a calibrated probability of detection.")
