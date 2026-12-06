"""ExoLab AI: search locally saved NASA light curves for transit candidates with BLS.

Example:
    python transit_analysis.py --target Kepler-10 --mission Kepler --segment 2

This is a search for candidate periodic dimmings, NOT planet confirmation.
"""

import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Save plots without opening a GUI window.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import lightkurve as lk
from astropy.timeseries import BoxLeastSquares

PROJECT_DIR = Path(__file__).resolve().parent
LIGHTCURVE_DIR = PROJECT_DIR / "data" / "lightcurves"
RESULT_DIR = PROJECT_DIR / "data" / "bls_results"


def _segment_number(value: str | int | None) -> int | None:
    """Accept 2, '2', 'Quarter 2', 'Q2', 'Sector 2', or None."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("Segment must be a number, not a boolean.")
    if isinstance(value, int):
        number = value
    elif isinstance(value, str):
        match = re.fullmatch(
            r"(?:quarter|sector|q|s)?\s*0*(\d+)", value.strip(), flags=re.I
        )
        if match is None:
            raise ValueError("Segment must be an integer such as 2 or 'Quarter 2'.")
        number = int(match.group(1))
    else:
        raise ValueError("Segment must be an integer, string, or None.")
    if number < 0:
        raise ValueError("Segment cannot be negative.")
    return number


def _find_observation(target: str, mission: str, segment: int | None) -> tuple[Path, dict]:
    """Find the exact existing Parquet observation using its download metadata."""
    if not LIGHTCURVE_DIR.is_dir():
        raise FileNotFoundError(
            "No downloaded light curves found. Use download_nasa_light_curve first."
        )

    matches = []
    for metadata_file in sorted(LIGHTCURVE_DIR.glob("*.json")):
        try:
            metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(metadata, dict):
            continue
        if str(metadata.get("target", "")).casefold() != target.casefold():
            continue
        if str(metadata.get("mission", "")).casefold() != mission.casefold():
            continue

        label = str(metadata.get("observing_segment", ""))
        found = re.search(r"(?:quarter|sector)\s*0*(\d+)\b", label, flags=re.I)
        recorded_segment = int(found.group(1)) if found else None
        if segment is not None and recorded_segment != segment:
            continue

        # A paired Parquet file also works when the cache was moved from
        # another machine and the absolute path in its metadata is stale.
        parquet = metadata_file.with_suffix(".parquet")
        if not parquet.is_file():
            parquet = Path(str(metadata.get("parquet_file", "")))
        parquet = parquet.resolve()
        if parquet.is_relative_to(LIGHTCURVE_DIR.resolve()) and parquet.is_file():
            matches.append((parquet, metadata))

    if not matches:
        raise FileNotFoundError(
            f"No saved {mission} light curve for {target!r}"
            + (f" in segment {segment}" if segment is not None else "")
            + ". Download that exact observation first using download_nasa_light_curve."
        )
    if len(matches) != 1:
        labels = [x[1].get("observing_segment", "unknown") for x in matches]
        raise ValueError(
            "Multiple matching observations were found: " + ", ".join(labels)
            + ". Specify the observing segment explicitly."
        )
    return matches[0]


def analyze_transits(
    target: str,
    mission: str = "Kepler",
    segment: str | int | None = None,
    min_period_days: float = 0.4,
    max_period_days: float = 20.0,
    *,
    include_plot_data: bool = False,
) -> dict:
    """Run BLS on a previously downloaded, locally saved light curve.

    Returns a compact JSON-ready summary by default. Plot data can be included
    in the in-memory result for interactive presentation.
    """
    target = target.strip()
    if not target:
        raise ValueError("Target star name cannot be empty.")
    mission = mission.strip().upper()
    if mission not in {"KEPLER", "TESS"}:
        raise ValueError("Mission must be Kepler or TESS.")
    mission = "Kepler" if mission == "KEPLER" else "TESS"
    segment = _segment_number(segment)

    min_period_days = float(min_period_days)
    max_period_days = float(max_period_days)
    if not (np.isfinite(min_period_days) and np.isfinite(max_period_days)):
        raise ValueError("Period limits must be finite numbers.")
    if min_period_days < 0.4 or max_period_days <= min_period_days:
        raise ValueError("Require 0.4 <= min_period_days < max_period_days.")

    parquet_path, metadata = _find_observation(target, mission, segment)
    df = pd.read_parquet(parquet_path)
    needed = {"time_bjd_tdb", "relative_flux", "relative_flux_err"}
    if not needed.issubset(df.columns):
        raise ValueError(f"Parquet is missing required columns: {needed - set(df.columns)}")

    time = df["time_bjd_tdb"].to_numpy(dtype=float)
    flux = df["relative_flux"].to_numpy(dtype=float)
    err = df["relative_flux_err"].to_numpy(dtype=float)
    good = np.isfinite(time) & np.isfinite(flux) & (flux > 0)
    time, flux, err = time[good], flux[good], err[good]
    if len(time) < 200:
        raise ValueError("At least 200 finite photometric measurements are required.")
    order = np.argsort(time)
    time, flux, err = time[order], flux[order], err[order]
    if np.any(np.diff(time) <= 0):
        raise ValueError("Observation times must be unique and strictly increasing.")

    baseline = float(time[-1] - time[0])
    # Restrict to periods with at least 3 nominal cycles over the observed span.
    max_period_days = min(max_period_days, baseline / 3.0)
    if max_period_days <= min_period_days:
        raise ValueError("Observation span is too short for the requested period range.")

    # Lightkurve's Savitzky-Golay flattening reduces broad stellar/instrumental trends.
    # Reject large *upward* outliers but retain downward points that could be transits.
    has_errors = bool(np.all(np.isfinite(err) & (err > 0)))
    lc = lk.LightCurve(
        time=time,
        flux=flux,
        flux_err=err if has_errors else None,
    )
    lc = lc.remove_outliers(sigma_lower=10, sigma_upper=5)
    flattened = lc.flatten(window_length=201, polyorder=2,
                           break_tolerance=5, niters=3, sigma=3)

    fit_time = np.asarray(flattened.time.value, dtype=float)
    fit_flux = np.asarray(flattened.flux.value, dtype=float)
    fit_err = np.asarray(flattened.flux_err.value, dtype=float)
    valid = np.isfinite(fit_time) & np.isfinite(fit_flux) & (fit_flux > 0)
    fit_time, fit_flux, fit_err = fit_time[valid], fit_flux[valid], fit_err[valid]
    if len(fit_time) < 200:
        raise ValueError("Too few usable observations after preprocessing.")

    # The error array is optional. No invented error bars are substituted.
    use_errors = bool(np.all(np.isfinite(fit_err) & (fit_err > 0)))
    bls = BoxLeastSquares(
        fit_time,
        fit_flux,
        dy=fit_err if use_errors else None,
    )

    durations = np.array([0.04, 0.06, 0.08, 0.10, 0.12, 0.15])
    # The longest trial transit must be shorter than the shortest trial period.
    if min_period_days <= float(durations.max()):
        raise ValueError("Minimum trial period must exceed maximum transit duration.")

    periodogram = bls.autopower(
        durations,
        minimum_period=min_period_days,
        maximum_period=max_period_days,
        minimum_n_transit=3,
        objective="snr",
        oversample=10,
        frequency_factor=8.0,  # Faster/coarser than Astropy default; suitable initial scan.
    )
    scores = np.asarray(periodogram.power, dtype=float)
    if not np.isfinite(scores).any():
        raise RuntimeError("BLS did not produce a finite periodogram.")
    best_idx = int(np.nanargmax(scores))
    period = float(periodogram.period[best_idx])
    epoch = float(periodogram.transit_time[best_idx])
    duration = float(periodogram.duration[best_idx])
    depth = float(periodogram.depth[best_idx])
    snr = float(periodogram.depth_snr[best_idx])

    # Phase fold around the candidate mid-transit at phase zero.
    phase_days = ((fit_time - epoch + 0.5 * period) % period) - 0.5 * period
    zoom_days = min(0.35 * period, 3.0 * duration)
    in_zoom = np.abs(phase_days) <= zoom_days
    bins = np.linspace(-zoom_days, zoom_days, 41)
    centers = (bins[:-1] + bins[1:]) / 2
    bin_ids = np.digitize(phase_days[in_zoom], bins) - 1
    bin_flux = np.array([
        np.mean(fit_flux[in_zoom][bin_ids == i])
        if np.any(bin_ids == i) else np.nan
        for i in range(len(centers))
    ])

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    stem = parquet_path.stem
    diagnostic_file = RESULT_DIR / f"{stem}_bls.png"
    result_file = RESULT_DIR / f"{stem}_bls.json"

    fig, axes = plt.subplots(3, 1, figsize=(11, 11))
    axes[0].plot(time - time[0], (flux - 1) * 1e6, ".", ms=1.5,
                 alpha=0.5, label="Downloaded normalized flux")
    axes[0].plot(fit_time - time[0], (fit_flux - 1) * 1e6,
                 ".", ms=1.5, alpha=0.65, label="Flattened flux")
    axes[0].set_xlabel("Time since first observation (days)")
    axes[0].set_ylabel("Relative flux - 1 (ppm)")
    axes[0].legend(loc="best")
    axes[0].set_title(f"{target} — {metadata['observing_segment']}")

    axes[1].plot(np.asarray(periodogram.period), scores, lw=0.8)
    axes[1].axvline(period, color="crimson", lw=1.2, ls="--",
                    label=f"Candidate P = {period:.6f} days")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("Trial orbital period (days, log scale)")
    axes[1].set_ylabel("BLS depth signal-to-noise")
    axes[1].legend(loc="best")

    axes[2].plot(phase_days[in_zoom] * 24,
                 (fit_flux[in_zoom] - 1) * 1e6,
                 ".", ms=2.0, alpha=0.2, label="Individual measurements")
    axes[2].plot(centers * 24, (bin_flux - 1) * 1e6, "o-", ms=3,
                 color="black", lw=1.0, label="Phase-binned mean")
    axes[2].axvspan(-duration * 12, duration * 12,
                    color="crimson", alpha=0.12, label="BLS trial duration")
    axes[2].axvline(0, color="crimson", lw=1.0, ls="--")
    axes[2].set_xlabel("Time from candidate transit midpoint (hours)")
    axes[2].set_ylabel("Relative flux - 1 (ppm)")
    axes[2].legend(loc="best")
    axes[2].set_title("Folded light curve (candidate period)")
    fig.tight_layout()
    fig.savefig(diagnostic_file, dpi=160)
    plt.close(fig)

    summary = {
        "target": target,
        "mission": mission,
        "observing_segment": metadata["observing_segment"],
        "n_input_observations": int(len(time)),
        "n_used_after_preprocessing": int(len(fit_time)),
        "observation_baseline_days": round(baseline, 5),
        "period_search_range_days": [round(min_period_days, 5),
                                      round(max_period_days, 5)],
        "candidate_period_days": round(period, 8),
        "candidate_transit_duration_hours": round(duration * 24, 4),
        "candidate_transit_depth_ppm": round(depth * 1e6, 3),
        "candidate_epoch_bjd_tdb": round(epoch, 6),
        "bls_depth_snr": round(snr, 3),
        "preprocessing": "Lightkurve sigma clipping (10 sigma down, 5 sigma up) and Savitzky-Golay flattening, window_length=201 cadences",
        "uncertainties_used": use_errors,
        "bls_frequency_factor": 8.0,
        "input_parquet": str(parquet_path),
        "diagnostic_plot": str(diagnostic_file),
        "results_json": str(result_file),
        "interpretation": "Periodicity candidate only; not confirmation of an exoplanet. Validate aliases, systematics, significance and consistency with additional observations.",
    }
    result_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if include_plot_data:
        summary["plot_data"] = {
            "time": fit_time,
            "flux": fit_flux,
            "raw_time": time,
            "raw_flux": flux,
            "periods": np.asarray(periodogram.period, dtype=float),
            "power": scores,
            "period": period,
            "epoch": epoch,
            "duration": duration,
        }
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run BLS transit search on an existing ExoLab light curve"
    )
    parser.add_argument("--target", required=True)
    parser.add_argument("--mission", choices=["Kepler", "TESS"], default="Kepler")
    parser.add_argument("--segment", default=None,
                        help="Kepler quarter / TESS sector, e.g. 2 or 'Quarter 2'")
    parser.add_argument("--min-period", type=float, default=0.4)
    parser.add_argument("--max-period", type=float, default=20.0)
    args = parser.parse_args()

    result = analyze_transits(
        target=args.target,
        mission=args.mission,
        segment=args.segment,
        min_period_days=args.min_period,
        max_period_days=args.max_period,
    )
    print(json.dumps(result, indent=2))
