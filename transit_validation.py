"""ExoLab AI: out-of-sample validation of a BLS transit ephemeris.

Example:
  python transit_validation.py --target Kepler-10 --mission Kepler --segment 2

The first 60% of observations are used to select a BLS period/epoch/depth.
The last 40% are evaluated only after those parameters are fixed. The
hold-out data are never searched for a better orbital period.

Requires the existing transit_analysis.py and a locally saved Parquet
light curve from lightcurves.py.
"""

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import lightkurve as lk
from astropy.timeseries import BoxLeastSquares

from transit_analysis import _find_observation, _segment_number

PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "data" / "validation_results"
DURATIONS_DAYS = np.array([0.04, 0.06, 0.08, 0.10, 0.12, 0.15])


def _preprocess(time: np.ndarray, flux: np.ndarray,
                error: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Use fixed preprocessing settings on ONE chronological subset only.

    Each subset is normalized/detrended independently, so the validation
    subset cannot influence training's fitted ephemeris or trend estimate.
    """
    good = np.isfinite(time) & np.isfinite(flux) & (flux > 0)
    time, flux, error = time[good], flux[good], error[good]
    if len(time) < 200:
        raise ValueError("Each subset needs at least 200 usable measurements.")

    # The original downloaded file was globally normalized. Re-normalizing
    # each subset independently cancels the original global scaling factor.
    median = float(np.median(flux))
    if not np.isfinite(median) or median <= 0:
        raise ValueError("Invalid median flux.")
    flux = flux / median
    error = error / median

    has_errors = bool(np.all(np.isfinite(error) & (error > 0)))
    lc = lk.LightCurve(time=time, flux=flux,
                       flux_err=error if has_errors else None)
    lc = lc.remove_outliers(sigma_lower=10, sigma_upper=5)

    # Fixed window length, not selected using validation performance.
    window = min(201, len(lc) if len(lc) % 2 else len(lc) - 1)
    if window < 11:
        raise ValueError("Not enough measurements for detrending.")
    lc = lc.flatten(window_length=window, polyorder=2,
                    break_tolerance=5, niters=3, sigma=3)

    t = np.asarray(lc.time.value, dtype=float)
    f = np.asarray(lc.flux.value, dtype=float)
    if has_errors:
        e = np.asarray(lc.flux_err.value, dtype=float)
        good = np.isfinite(t) & np.isfinite(f) & np.isfinite(e) & (e > 0)
        t, f, e = t[good], f[good], e[good]
    else:
        good = np.isfinite(t) & np.isfinite(f)
        t, f = t[good], f[good]
        e = None
    if len(t) < 200:
        raise ValueError("Too few measurements after preprocessing.")
    return t, f, e


def _phases(time: np.ndarray, period: float, epoch: float) -> np.ndarray:
    """Signed time from nearest predicted transit center, in days."""
    return ((time - epoch + 0.5 * period) % period) - 0.5 * period


def _bin_folded(phase: np.ndarray, flux: np.ndarray,
                zoom: float, count: int = 41) -> tuple[np.ndarray, np.ndarray]:
    edges = np.linspace(-zoom, zoom, count)
    centers = (edges[:-1] + edges[1:]) / 2
    indices = np.digitize(phase, edges) - 1
    means = np.array([
        float(np.mean(flux[indices == i])) if np.any(indices == i) else np.nan
        for i in range(len(centers))
    ])
    return centers, means


def validate_transit_predictions(
    target: str,
    mission: str = "Kepler",
    segment: str | int | None = None,
    train_fraction: float = 0.60,
    min_period_days: float = 0.4,
    max_period_days: float = 20.0,
) -> dict:
    """Train a BLS ephemeris on early data and evaluate later observations.

    BLS period, epoch, and depth are determined exclusively from training
    observations. The held-out data are used only for evaluation and plots.
    """
    target = target.strip()
    if not target:
        raise ValueError("Target cannot be empty.")
    mission = mission.strip().upper()
    if mission not in {"KEPLER", "TESS"}:
        raise ValueError("Mission must be Kepler or TESS.")
    mission = "Kepler" if mission == "KEPLER" else "TESS"
    segment = _segment_number(segment)
    train_fraction = float(train_fraction)
    if not 0.5 <= train_fraction <= 0.8:
        raise ValueError("train_fraction must be between 0.50 and 0.80.")
    min_period_days = float(min_period_days)
    max_period_days = float(max_period_days)
    if not (np.isfinite(min_period_days) and np.isfinite(max_period_days)):
        raise ValueError("Period bounds must be finite.")
    if min_period_days < 0.4 or max_period_days <= min_period_days:
        raise ValueError("Require 0.4 <= min_period_days < max_period_days.")

    parquet_path, metadata = _find_observation(target, mission, segment)
    df = pd.read_parquet(parquet_path)
    required = {"time_bjd_tdb", "relative_flux", "relative_flux_err"}
    if not required.issubset(df.columns):
        raise ValueError(f"Missing Parquet columns: {required - set(df.columns)}")
    df = df.sort_values("time_bjd_tdb").reset_index(drop=True)
    times = df["time_bjd_tdb"].to_numpy(dtype=float)
    fluxes = df["relative_flux"].to_numpy(dtype=float)
    errors = df["relative_flux_err"].to_numpy(dtype=float)
    valid = np.isfinite(times) & np.isfinite(fluxes) & (fluxes > 0)
    times, fluxes, errors = times[valid], fluxes[valid], errors[valid]
    if len(times) < 500:
        raise ValueError("Need at least 500 observations for a meaningful split.")
    if np.any(np.diff(times) <= 0):
        raise ValueError("Observation times must be strictly increasing and unique.")

    cut = int(len(times) * train_fraction)
    t_train, f_train, e_train = _preprocess(
        times[:cut], fluxes[:cut], errors[:cut]
    )
    t_test, f_test, e_test = _preprocess(
        times[cut:], fluxes[cut:], errors[cut:]
    )
    training_baseline = float(t_train[-1] - t_train[0])
    maximum = min(max_period_days, training_baseline / 3.0)
    if maximum <= min_period_days:
        raise ValueError("Training observation span is too short for this period range.")

    # IMPORTANT: BLS sees ONLY t_train/f_train/e_train.
    bls = BoxLeastSquares(t_train, f_train, dy=e_train)
    pg = bls.autopower(
        DURATIONS_DAYS,
        minimum_period=min_period_days,
        maximum_period=maximum,
        minimum_n_transit=3,
        objective="snr",
        oversample=10,
        frequency_factor=8.0,
    )
    scores = np.asarray(pg.power, dtype=float)
    if not np.isfinite(scores).any():
        raise RuntimeError("No finite BLS periodogram on training data.")
    idx = int(np.nanargmax(scores))
    coarse_period = float(pg.period[idx])

    # Refine the best *training* period locally; never optimize on test data.
    spacing = 8.0 * float(DURATIONS_DAYS.min()) * coarse_period**2 / training_baseline**2
    left = max(min_period_days, coarse_period - 10 * spacing)
    right = min(maximum, coarse_period + 10 * spacing)
    if left < right:
        fine_periods = np.linspace(left, right, 601)
        refined = bls.power(fine_periods, DURATIONS_DAYS,
                            objective="snr", oversample=10)
        fine_scores = np.asarray(refined.power, dtype=float)
        if np.isfinite(fine_scores).any():
            pg_best = refined
            best = int(np.nanargmax(fine_scores))
        else:
            pg_best, best = pg, idx
    else:
        pg_best, best = pg, idx

    period = float(pg_best.period[best])
    epoch = float(pg_best.transit_time[best])
    duration = float(pg_best.duration[best])
    train_depth = float(pg_best.depth[best])
    train_snr = float(pg_best.depth_snr[best])

    # Predict the later transit events using fixed training parameters.
    n_first = int(math.ceil((t_test[0] - epoch) / period))
    n_last = int(math.floor((t_test[-1] - epoch) / period))
    predicted_centers = epoch + np.arange(n_first, n_last + 1) * period
    phase = _phases(t_test, period, epoch)
    transit_mask = np.abs(phase) <= duration / 2.0
    outside = ~transit_mask
    in_count = int(np.count_nonzero(transit_mask))
    out_count = int(np.count_nonzero(outside))
    if in_count < 5 or out_count < 20:
        raise ValueError("Insufficient observed points inside/outside predicted transits.")

    # Count only predicted events actually covered by at least two data points.
    covered = sum(
        int(np.count_nonzero(np.abs(t_test - center) <= duration / 2) >= 2)
        for center in predicted_centers
    )

    # Observed depth is an EVALUATION metric, not fed back to the BLS fit.
    observed_depth = float(np.mean(f_test[outside]) - np.mean(f_test[transit_mask]))
    observed_depth_se = float(np.sqrt(
        np.var(f_test[transit_mask], ddof=1) / in_count
        + np.var(f_test[outside], ddof=1) / out_count
    ))
    validation_depth_snr = (
        observed_depth / observed_depth_se if observed_depth_se > 0 else float("nan")
    )

    # Compare the fixed training-box forecast against a constant-flux baseline.
    box_forecast = np.ones_like(f_test)
    box_forecast[transit_mask] -= train_depth
    constant_forecast = np.ones_like(f_test)
    mse_constant = float(np.mean((f_test - constant_forecast)**2))
    mse_box = float(np.mean((f_test - box_forecast)**2))
    fractional_mse_improvement = (
        1.0 - mse_box / mse_constant if mse_constant > 0 else float("nan")
    )

    # Predefined negative-control phase shift, NOT another BLS optimization.
    control_phase = _phases(t_test, period, epoch + period / 2.0)
    control_mask = np.abs(control_phase) <= duration / 2.0
    control_depth = float(
        np.mean(f_test[~control_mask]) - np.mean(f_test[control_mask])
    ) if np.any(control_mask) and np.any(~control_mask) else float("nan")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = parquet_path.stem
    png_path = OUTPUT_DIR / f"{stem}_heldout_validation.png"
    json_path = OUTPUT_DIR / f"{stem}_heldout_validation.json"

    fig, axes = plt.subplots(3, 1, figsize=(11, 11))
    axes[0].plot(t_train - times[0], (f_train - 1) * 1e6,
                 ".", ms=2, alpha=0.40, label=f"Training (first {train_fraction:.0%})")
    axes[0].plot(t_test - times[0], (f_test - 1) * 1e6,
                 ".", ms=2, alpha=0.55, label=f"Held-out (last {1-train_fraction:.0%})")
    axes[0].axvline(times[cut] - times[0], color="black", ls="--", lw=1)
    axes[0].set_title(f"{target} — {metadata['observing_segment']}: chronological split")
    axes[0].set_xlabel("Time since first observation (days)")
    axes[0].set_ylabel("Detrended flux − 1 (ppm)")
    axes[0].legend(loc="best")

    axes[1].plot(np.asarray(pg.period, dtype=float), scores, lw=0.8)
    axes[1].axvline(period, color="crimson", ls="--", lw=1.3,
                    label=f"Training-only P = {period:.7f} days")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("Trial period (days, log scale)")
    axes[1].set_ylabel("Training BLS depth SNR")
    axes[1].legend(loc="best")

    zoom = min(0.35 * period, 3 * duration)
    centers, bins = _bin_folded(phase, f_test, zoom)
    in_zoom = np.abs(phase) <= zoom
    axes[2].plot(phase[in_zoom] * 24, (f_test[in_zoom] - 1) * 1e6,
                 ".", ms=2.5, alpha=0.25, label="Held-out measurements")
    axes[2].plot(centers * 24, (bins - 1) * 1e6,
                 "o-", color="black", ms=3.5, lw=1, label="Held-out binned mean")
    axes[2].plot([-zoom*24, -duration*12, -duration*12,
                  duration*12, duration*12, zoom*24],
                 [0, 0, -train_depth*1e6, -train_depth*1e6, 0, 0],
                 color="crimson", lw=1.8, label="Fixed training prediction")
    axes[2].axvline(0, color="gray", ls=":", lw=1)
    axes[2].set_xlabel("Hours from predicted mid-transit (no test refitting)")
    axes[2].set_ylabel("Detrended flux − 1 (ppm)")
    axes[2].set_title("Held-out phase-folded observations vs training prediction")
    axes[2].legend(loc="best")
    fig.tight_layout()
    fig.savefig(png_path, dpi=160)
    plt.close(fig)

    def rounded(value: float, n: int = 3):
        return round(float(value), n) if np.isfinite(value) else None

    summary = {
        "target": target,
        "mission": mission,
        "observing_segment": metadata["observing_segment"],
        "train_fraction": train_fraction,
        "n_training_observations": int(len(t_train)),
        "n_heldout_observations": int(len(t_test)),
        "training_baseline_days": rounded(training_baseline, 3),
        "heldout_baseline_days": rounded(t_test[-1] - t_test[0], 3),
        "trained_period_days": rounded(period, 8),
        "trained_epoch_bjd_tdb": rounded(epoch, 6),
        "trained_duration_hours": rounded(duration * 24, 4),
        "trained_transit_depth_ppm": rounded(train_depth * 1e6, 3),
        "training_bls_depth_snr": rounded(train_snr, 3),
        "predicted_transit_events_in_heldout_span": int(len(predicted_centers)),
        "predicted_transit_events_with_at_least_2_observations": int(covered),
        "heldout_points_inside_predicted_transits": in_count,
        "heldout_observed_mean_depth_ppm": rounded(observed_depth * 1e6, 3),
        "heldout_depth_standard_error_ppm_approx": rounded(observed_depth_se * 1e6, 3),
        "heldout_depth_snr_approx": rounded(validation_depth_snr, 3),
        "heldout_phase_shift_control_depth_ppm": rounded(control_depth * 1e6, 3),
        "heldout_constant_flux_mse_ppm2": rounded(mse_constant * 1e12, 3),
        "heldout_fixed_transit_model_mse_ppm2": rounded(mse_box * 1e12, 3),
        "heldout_fractional_mse_improvement": rounded(fractional_mse_improvement, 5),
        "preprocessing": "Each chronological subset independently median-normalized, 10/5 sigma outlier clipping, fixed 201-cadence Savitzky-Golay flattening",
        "important_limitations": (
            "This is an out-of-sample periodic-dimming test, not planetary confirmation. "
            "Depth standard errors assume independent residuals; correlated noise can make SNR optimistic. "
            "The fitted ephemeris is not updated using held-out data; the validation plot is descriptive."
        ),
        "source_parquet": str(parquet_path),
        "diagnostic_plot": str(png_path),
        "results_json": str(json_path),
    }
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate BLS on chronologically held-out light-curve data")
    parser.add_argument("--target", required=True)
    parser.add_argument("--mission", choices=["Kepler", "TESS"], default="Kepler")
    parser.add_argument("--segment", default=None, help="Quarter or sector, e.g. 2 or 'Quarter 2'")
    parser.add_argument("--train-fraction", type=float, default=0.6)
    parser.add_argument("--min-period", type=float, default=0.4)
    parser.add_argument("--max-period", type=float, default=20.0)
    args = parser.parse_args()
    print(json.dumps(validate_transit_predictions(
        target=args.target, mission=args.mission, segment=args.segment,
        train_fraction=args.train_fraction,
        min_period_days=args.min_period, max_period_days=args.max_period,
    ), indent=2))
