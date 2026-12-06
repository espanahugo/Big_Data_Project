
"""ExoLab AI — characterize candidate transits from local light curves.

Works with observations of unknown stars, not only NASA catalog targets.

Accepted formats:
    CSV:     time,flux,flux_err
    CSV:     time,magnitude,mag_err
    Parquet: time_bjd_tdb,relative_flux,relative_flux_err
    FITS:    compatible Kepler/TESS light-curve products

User files belong in:
    data/user_observations/

Results are written to:
    data/candidate_results/

The program cannot confirm an exoplanet or measure its mass from
transit photometry alone.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
CUSTOM = ROOT / "data" / "user_observations"
NASA = ROOT / "data" / "lightcurves"
RESULTS = ROOT / "data" / "candidate_results"

ALLOWED_EXTENSIONS = {
    ".csv",
    ".parquet",
    ".fits",
    ".fit",
    ".fts",
}


# ==========================================
# STEP 1: LOCATE THE OBSERVATION FILE
# ==========================================

def _within(path: Path, folder: Path) -> bool:
    return path == folder or folder in path.parents


def resolve_light_curve(file_name: str, *, observation_dir: Path | None = None) -> Path:
    """Restrict file access to designated observation directories."""

    entry = Path(file_name)

    if not file_name.strip():
        raise ValueError(
            "Supply a CSV, Parquet, or FITS filename."
        )

    roots = (
        [observation_dir.resolve()] if observation_dir is not None
        else [CUSTOM.resolve(), NASA.resolve()]
    )

    if entry.is_absolute():
        options = [entry.resolve()]

    elif entry.parent == Path("."):
        options = [
            (folder / entry).resolve()
            for folder in roots
        ]

    else:
        options = [(ROOT / entry).resolve()]

    options = [
        p
        for p in options
        if any(_within(p, r) for r in roots)
        and p.is_file()
    ]

    if not options:
        raise FileNotFoundError(
            f"Light curve {file_name!r} not found in "
            "data/user_observations/ or data/lightcurves/. "
            "Supply original measurements, not a PNG plot."
        )

    if len(options) > 1:
        raise ValueError(
            "File name is ambiguous; include the data/ subdirectory."
        )

    path = options[0]

    if path.suffix.lower() not in ALLOWED_EXTENSIONS:
        raise ValueError(
            "Only CSV, Parquet, or compatible light-curve FITS files "
            "are accepted."
        )

    if path.stat().st_size > 150 * 1024 * 1024:
        raise ValueError(
            "Input exceeds 150 MiB. "
            "Divide it into smaller observation sets."
        )

    return path


# ==========================================
# STEP 2: LOAD MEASUREMENTS
# ==========================================

def _read_table(path: Path, max_measurements: int | None = None) -> pd.DataFrame:
    """Read a supported light-curve file."""

    if path.suffix.lower() == ".csv":
        rows = None if max_measurements is None else max_measurements + 1
        return pd.read_csv(path, nrows=rows)

    if path.suffix.lower() == ".parquet":
        if max_measurements is not None:
            from pyarrow.parquet import read_metadata

            if read_metadata(path).num_rows > max_measurements:
                raise ValueError(f"Input exceeds {max_measurements:,} measurements.")
        return pd.read_parquet(path)

    import lightkurve as lk

    lc = lk.read(str(path))

    if not hasattr(lc, "time") or not hasattr(lc, "flux"):
        raise ValueError(
            "FITS file is not a recognized 1D light-curve product."
        )

    flux = np.asarray(lc.flux.value, dtype=float)

    if flux.ndim != 1:
        raise ValueError(
            "FITS contains images or pixels rather than 1D flux."
        )

    try:
        time = np.asarray(lc.time.tdb.jd, dtype=float)
    except Exception:
        time = np.asarray(lc.time.value, dtype=float)

    if lc.flux_err is not None:
        err = np.asarray(lc.flux_err.value, dtype=float)
    else:
        err = np.full(len(flux), np.nan)

    return pd.DataFrame({
        "time": time,
        "flux": flux,
        "flux_err": err,
    })


def load_measurements(
    file_name: str,
    time_unit: str = "days",
    *,
    observation_dir: Path | None = None,
    max_measurements: int | None = None,
) -> tuple[Path, np.ndarray, np.ndarray, np.ndarray]:
    """Load time, normalized flux, and normalized uncertainties."""

    path = resolve_light_curve(file_name, observation_dir=observation_dir)
    df = _read_table(path, max_measurements)
    if max_measurements is not None and len(df) > max_measurements:
        raise ValueError(f"Input exceeds {max_measurements:,} measurements.")

    cols = {
        str(c).strip().lower(): c
        for c in df.columns
    }

    time_names = (
        "time_bjd_tdb",
        "time",
        "jd",
        "bjd",
        "mjd",
        "time_days",
        "time_hours",
    )

    flux_names = (
        "relative_flux",
        "flux",
        "normalized_flux",
        "brightness",
        "intensity",
    )

    mag_names = (
        "magnitude",
        "mag",
        "differential_magnitude",
        "delta_mag",
    )

    tcol = next(
        (cols[k] for k in time_names if k in cols),
        None,
    )

    fcol = next(
        (cols[k] for k in flux_names if k in cols),
        None,
    )

    mcol = next(
        (cols[k] for k in mag_names if k in cols),
        None,
    )

    if tcol is None or (fcol is None and mcol is None):
        raise ValueError(
            f"Missing time or brightness column. "
            f"Found {list(df.columns)}. "
            "Expected time,flux[,flux_err] "
            "or time,magnitude[,mag_err]."
        )

    time = pd.to_numeric(
        df[tcol],
        errors="coerce",
    ).to_numpy(dtype=float)

    if fcol is not None:
        flux = pd.to_numeric(
            df[fcol],
            errors="coerce",
        ).to_numpy(dtype=float)

        error_names = (
            "relative_flux_err",
            "flux_err",
            "flux_error",
            "error",
            "uncertainty",
        )

        ecol = next(
            (cols[k] for k in error_names if k in cols),
            None,
        )

        if ecol is not None:
            err = pd.to_numeric(
                df[ecol],
                errors="coerce",
            ).to_numpy(dtype=float)
        else:
            err = np.full(len(time), np.nan)

    else:
        magnitude = pd.to_numeric(
            df[mcol],
            errors="coerce",
        ).to_numpy(dtype=float)

        # Convert astronomical magnitudes to relative flux.
        flux = 10.0 ** (
            -0.4 * (magnitude - np.nanmedian(magnitude))
        )

        error_names = (
            "mag_err",
            "magnitude_err",
            "magnitude_error",
        )

        ecol = next(
            (cols[k] for k in error_names if k in cols),
            None,
        )

        if ecol is None:
            err = np.full(len(time), np.nan)
        else:
            mag_err = pd.to_numeric(
                df[ecol],
                errors="coerce",
            ).to_numpy(dtype=float)

            err = (
                np.log(10.0) / 2.5
            ) * flux * mag_err

    if time_unit not in ("days", "hours"):
        raise ValueError(
            "time_unit must be 'days' or 'hours'."
        )

    if (
        str(tcol).strip().lower() == "time_hours"
        or time_unit == "hours"
    ):
        time = time / 24.0

    valid = (
        np.isfinite(time)
        & np.isfinite(flux)
        & (flux > 0)
    )

    time = time[valid]
    flux = flux[valid]
    err = err[valid]

    if len(time) < 60:
        raise ValueError(
            "At least 60 valid measurements are required."
        )

    order = np.argsort(time)

    time = time[order]
    flux = flux[order]
    err = err[order]

    if np.any(np.diff(time) <= 0):
        raise ValueError(
            "Time stamps must be unique. "
            "Combine duplicate observations before analysis."
        )

    median_flux = float(np.median(flux))

    return (
        path,
        time,
        flux / median_flux,
        err / median_flux,
    )


# ==========================================
# STEP 3: AUTOMATIC PREPROCESSING
# ==========================================

def _baseline_drift_diagnostic(time, flux):
    """Detect baseline drift without treating transits as trends.

    This is a heuristic preprocessing decision, not a
    statistical test of planetary existence.
    """

    dt = np.diff(time)

    close = dt[
        dt <= max(0.03, 5 * np.median(dt))
    ]

    if len(close):
        median_cadence = float(np.median(close))
    else:
        median_cadence = float(np.median(dt))

    differences = np.diff(flux)[
        dt <= max(0.03, 5 * median_cadence)
    ]

    if len(differences) >= 30:
        point_noise = (
            1.4826
            * np.median(
                np.abs(
                    differences - np.median(differences)
                )
            )
            / np.sqrt(2.0)
        )
    else:
        point_noise = (
            1.4826
            * np.median(
                np.abs(flux - np.median(flux))
            )
        )

    point_noise = max(
        float(point_noise),
        1e-8,
    )

    # Estimate the unobscured baseline using the upper
    # quartile of successive observing blocks.
    block_len = max(
        20,
        min(50, len(time) // 20),
    )

    levels = []

    for left in range(
        0,
        len(flux) - block_len + 1,
        block_len,
    ):
        block = flux[left:left + block_len]

        levels.append(
            float(np.quantile(block, 0.75))
        )

    if len(levels) < 5:
        return False, 0.0, point_noise

    baseline_variation = float(
        np.percentile(levels, 90)
        - np.percentile(levels, 10)
    )

    needs_detrending = (
        baseline_variation > 3.0 * point_noise
    )

    return (
        bool(needs_detrending),
        baseline_variation,
        point_noise,
    )


def _preprocess(
    time,
    flux,
    err,
    detrend: str,
):
    """Preserve stable observations; detrend drifting baselines."""

    # Remove extreme positive spikes while preserving
    # downward, transit-like events.
    center = np.median(flux)

    mad = (
        1.4826
        * np.median(np.abs(flux - center))
    )

    if mad > 0:
        good = flux < center + 8 * mad

        time = time[good]
        flux = flux[good]
        err = err[good]

    if detrend not in (
        "none",
        "flatten",
        "auto",
    ):
        raise ValueError(
            "detrend must be none, flatten, or auto."
        )

    if detrend == "none":
        return (
            time,
            flux,
            err,
            "none (explicit)",
        )

    needs_detrending, baseline_change, local_noise = (
        _baseline_drift_diagnostic(time, flux)
    )

    if detrend == "auto" and not needs_detrending:
        description = (
            "auto: no detrending "
            "(stable baseline; "
            f"baseline variation ~{baseline_change * 1e6:.0f} ppm, "
            f"point noise ~{local_noise * 1e6:.0f} ppm)"
        )

        return time, flux, err, description

    import lightkurve as lk

    cadence = float(
        np.median(np.diff(time))
    )

    window = max(
        101,
        int(math.ceil(0.5 / cadence)),
    )

    window = min(
        window,
        len(time) - 1,
    )

    if window % 2 == 0:
        window -= 1

    if window < 11:
        return (
            time,
            flux,
            err,
            "none (insufficient data for flattening)",
        )

    use_err = bool(
        np.all(
            np.isfinite(err) & (err > 0)
        )
    )

    # Exclude unusually deep measurements from
    # the estimated baseline fit.
    lower_bound = float(
        np.median(flux) - 3.0 * local_noise
    )

    transit_mask = flux < lower_bound

    lc = lk.LightCurve(
        time=time,
        flux=flux,
        flux_err=err if use_err else None,
    )

    flat = lc.flatten(
        window_length=window,
        polyorder=2,
        break_tolerance=5,
        niters=3,
        sigma=3,
        mask=transit_mask,
    )

    if detrend == "auto":
        label = (
            "auto: transit-masked flatten"
            f"(window_length={window})"
        )
    else:
        label = (
            "explicit: transit-masked flatten"
            f"(window_length={window})"
        )

    return (
        np.asarray(flat.time.value, dtype=float),
        np.asarray(flat.flux.value, dtype=float),
        np.asarray(flat.flux_err.value, dtype=float),
        label,
    )


# ==========================================
# STEP 4: BASIC CANDIDATE VETTING
# ==========================================

def _event_vetting(
    time,
    flux,
    period,
    epoch,
    duration,
):
    """Evaluate basic signal consistency.

    These checks do not provide a calibrated
    false-positive probability.
    """

    n = np.rint(
        (time - epoch) / period
    ).astype(int)

    window = (
        np.abs(
            time - (epoch + n * period)
        ) < duration / 2
    )

    local_baseline = (
        np.abs(
            time - (epoch + n * period)
        ) < 2.5 * duration
    )

    depths = []

    for i in np.unique(n):
        indices = n == i

        inside = indices & window

        outside = (
            indices
            & local_baseline
            & (~window)
        )

        if inside.sum() >= 2 and outside.sum() >= 2:
            depth = float(
                np.median(flux[outside])
                - np.median(flux[inside])
            )

            depths.append(
                (int(i), depth)
            )

    odd = np.array(
        [d for i, d in depths if i % 2],
        dtype=float,
    )

    even = np.array(
        [d for i, d in depths if not i % 2],
        dtype=float,
    )

    odd_even_relative_difference = None

    if len(odd) >= 2 and len(even) >= 2:
        avg = (
            float(np.mean(odd))
            + float(np.mean(even))
        ) / 2

        if avg > 0:
            odd_even_relative_difference = (
                abs(
                    float(
                        np.mean(odd) - np.mean(even)
                    )
                ) / avg
            )

    # Look for a possible secondary eclipse at phase 0.5.
    secondary_phase = (
        (
            time
            - epoch
            - 0.5 * period
            + 0.5 * period
        ) % period
    ) - 0.5 * period

    secondary_inside = (
        np.abs(secondary_phase) < duration / 2
    )

    if (
        secondary_inside.sum() >= 5
        and (~secondary_inside).sum() >= 20
    ):
        secondary_depth = float(
            np.median(flux[~secondary_inside])
            - np.median(flux[secondary_inside])
        )
    else:
        secondary_depth = None

    return {
        "transit_events_with_observations": len(depths),

        "median_event_depth_ppm": (
            round(
                float(
                    np.median(
                        [d for _, d in depths]
                    )
                ) * 1e6,
                2,
            )
            if depths
            else None
        ),

        "odd_even_relative_depth_difference": (
            round(
                odd_even_relative_difference,
                3,
            )
            if odd_even_relative_difference is not None
            else None
        ),

        "secondary_eclipse_depth_ppm_exploratory": (
            round(
                secondary_depth * 1e6,
                2,
            )
            if secondary_depth is not None
            else None
        ),
    }


# ==========================================
# STEP 5: BLS AND PLANETARY PROPERTIES
# ==========================================

def characterize_candidate(
    file_name: str,
    stellar_radius_solar: float | None = None,
    stellar_mass_solar: float | None = None,
    min_period_days: float = 0.4,
    max_period_days: float = 20.0,
    time_unit: str = "days",
    detrend: str = "auto",
    *,
    observation_dir: Path | None = None,
    output_dir: Path | None = None,
    include_plot_data: bool = False,
    max_measurements: int | None = None,
    max_trial_periods: int | None = None,
) -> dict:
    """Search for periodic transit-like signals in a light curve."""

    from astropy.timeseries import BoxLeastSquares
    from astropy.constants import R_sun, R_earth

    path, time_raw, flux_raw, err_raw = (
        load_measurements(
            file_name,
            time_unit,
            observation_dir=observation_dir,
            max_measurements=max_measurements,
        )
    )

    t, y, dy, preprocessing = _preprocess(
        time_raw,
        flux_raw,
        err_raw,
        detrend,
    )

    good = (
        np.isfinite(t)
        & np.isfinite(y)
        & (y > 0)
    )

    t = t[good]
    y = y[good]
    dy = dy[good]

    if len(t) < 60:
        raise ValueError(
            "Insufficient usable data after preprocessing."
        )

    baseline = float(
        t.max() - t.min()
    )

    min_period_days = float(min_period_days)
    max_period_days = float(max_period_days)

    if (
        min_period_days < 0.2
        or max_period_days <= min_period_days
    ):
        raise ValueError(
            "Require 0.2 <= min_period_days < max_period_days."
        )

    for name, value in (
        ("stellar_radius_solar", stellar_radius_solar),
        ("stellar_mass_solar", stellar_mass_solar),
    ):
        if value is not None:
            if (
                not math.isfinite(float(value))
                or float(value) <= 0
            ):
                raise ValueError(
                    f"{name} must be a positive finite number."
                )

    result_dir = RESULTS if output_dir is None else output_dir
    result_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    result_plot = (
        result_dir / f"{path.stem}_characterization.png"
    )

    result_json = (
        result_dir / f"{path.stem}_characterization.json"
    )

    summary = {
        "input_file": str(path),
        "observation_count": int(len(t)),
        "baseline_days": round(baseline, 5),
        "preprocessing": preprocessing,
        "planet_probability": None,
        "planet_mass_earth": None,
        "planet_confirmation": False,
        "diagnostic_plot": str(result_plot),
        "results_json": str(result_json),
    }

    # Require enough coverage to search for a repeated signal.
    fit_max = min(
        max_period_days,
        baseline / 3.0,
    )

    candidate = None
    periodogram = None

    if fit_max <= min_period_days:
        summary.update({
            "status": "insufficient_timespan_for_periodic_search",
            "orbital_period_days": None,
            "transit_depth_ppm": None,
            "transit_duration_hours": None,
            "planet_radius_earth": None,
            "interpretation": (
                "Not enough temporal coverage to test "
                "at least three orbital cycles. "
                "A single dip cannot determine a unique "
                "orbital period or confirm a planet."
            ),
        })

    else:
        median_cadence = float(
            np.median(np.diff(t))
        )

        shortest_duration = max(
            0.015,
            1.5 * median_cadence,
        )

        longest_duration = min(
            0.20,
            min_period_days * 0.35,
        )

        if shortest_duration >= longest_duration:
            raise ValueError(
                "Sampling cadence is too coarse relative "
                "to the requested orbital period."
            )

        durations = np.linspace(
            shortest_duration,
            longest_duration,
            10,
        )

        if max_trial_periods is not None:
            # Match the spacing used by Astropy autopower with the current
            # minimum duration and frequency factor.
            frequency_step = 8.0 * shortest_duration / baseline**2
            trial_count = 1 + round(
                (1 / min_period_days - 1 / fit_max) / frequency_step
            )
            if trial_count > max_trial_periods:
                raise ValueError(
                    "This time span and period range require too many trial periods. "
                    "Narrow the search bounds or use a shorter set of observations."
                )

        use_errors = bool(
            np.all(
                np.isfinite(dy) & (dy > 0)
            )
        )

        bls = BoxLeastSquares(
            t,
            y,
            dy=dy if use_errors else None,
        )

        periodogram = bls.autopower(
            durations,
            minimum_period=min_period_days,
            maximum_period=fit_max,
            minimum_n_transit=3,
            objective="snr",
            oversample=10,
            frequency_factor=8.0,
        )

        powers = np.asarray(
            periodogram.power,
            dtype=float,
        )

        if not np.isfinite(powers).any():
            raise ValueError(
                "BLS could not find a finite candidate period."
            )

        k = int(np.nanargmax(powers))

        period = float(
            periodogram.period[k]
        )

        epoch = float(
            periodogram.transit_time[k]
        )

        duration = float(
            periodogram.duration[k]
        )

        depth = float(
            periodogram.depth[k]
        )

        if depth < 0 or not np.isfinite(depth):
            raise ValueError(
                "BLS returned a nonphysical candidate depth."
            )

        phase = (
            (t - epoch + period / 2) % period
        ) - period / 2

        in_transit = (
            np.abs(phase) < duration / 2
        )

        out_transit = (
            np.abs(phase) > duration
        )

        if (
            in_transit.sum() < 3
            or out_transit.sum() < 20
        ):
            raise ValueError(
                "Insufficient data points inside or "
                "outside the candidate transit."
            )

        residual_scatter = float(
            np.std(
                y[out_transit],
                ddof=1,
            )
        )

        if residual_scatter > 0:
            approx_snr = (
                depth
                * math.sqrt(
                    int(in_transit.sum())
                )
                / residual_scatter
            )
        else:
            approx_snr = None

        vetting = _event_vetting(
            t,
            y,
            period,
            epoch,
            duration,
        )

        event_count = (
            vetting["transit_events_with_observations"]
        )

        odd_even = vetting[
            "odd_even_relative_depth_difference"
        ]

        suspicious = (
            odd_even is not None
            and odd_even > 0.5
        )

        if event_count < 3:
            status = "insufficient_covered_transits"

        elif suspicious:
            status = "requires_eclipsing_binary_vetting"

        elif (
            approx_snr is not None
            and approx_snr >= 7
        ):
            status = "promising_periodic_dimming_candidate"

        else:
            status = "weak_or_ambiguous_periodic_dimming"

        # Simplified small-planet transit geometry.
        radius_ratio = (
            math.sqrt(depth)
            if depth > 0
            else None
        )

        if (
            stellar_radius_solar is not None
            and radius_ratio is not None
        ):
            radius_earth = (
                float(stellar_radius_solar)
                * float((R_sun / R_earth).value)
                * radius_ratio
            )
        else:
            radius_earth = None

        # Approximate Kepler's third law.
        if stellar_mass_solar is not None:
            semimajor_au = (
                float(stellar_mass_solar)
                * (period / 365.25) ** 2
            ) ** (1 / 3)
        else:
            semimajor_au = None

        summary.update({
            "status": status,
            "orbital_period_days": round(period, 8),
            "transit_epoch_input_time_days": round(epoch, 7),
            "transit_duration_hours": round(
                duration * 24,
                4,
            ),
            "transit_depth_ppm": round(
                depth * 1e6,
                3,
            ),
            "radius_ratio_planet_to_star_approx": (
                round(radius_ratio, 6)
                if radius_ratio is not None
                else None
            ),
            "stellar_radius_solar_provided": (
                stellar_radius_solar
            ),
            "planet_radius_earth_approx": (
                round(radius_earth, 4)
                if radius_earth is not None
                else None
            ),
            "stellar_mass_solar_provided": (
                stellar_mass_solar
            ),
            "orbital_distance_au_approx": (
                round(semimajor_au, 6)
                if semimajor_au is not None
                else None
            ),
            "approximate_white_noise_snr": (
                round(approx_snr, 2)
                if approx_snr is not None
                else None
            ),
            "number_points_in_transit": int(
                in_transit.sum()
            ),
            "number_points_outside_transit": int(
                out_transit.sum()
            ),
            "candidate_vetting": vetting,
            "interpretation": (
                "A periodic dimming consistent with a transit "
                "is not a confirmed exoplanet. "
                "BLS SNR is not the probability of being a planet. "
                "Eclipsing binaries, stellar variability, "
                "instrumental artifacts, atmospheric effects, "
                "and period aliases may produce similar signals. "
                "Radius uses a simplified transit-depth relation "
                "and requires a supplied stellar radius. "
                "Mass is not measured by transit photometry. "
                "No calibrated planet probability is provided."
            ),
        })

        # Do not report planetary properties when the
        # detection is too weak or potentially unreliable.
        if status != "promising_periodic_dimming_candidate":

            # Keep the best BLS fit for diagnostic purposes.
            summary["diagnostic_best_bls_fit"] = {
                "period_days": round(period, 8),
                "depth_ppm": round(depth * 1e6, 3),
                "duration_hours": round(duration * 24, 4),
                "approximate_snr": (
                    round(approx_snr, 2)
                    if approx_snr is not None
                    else None
                ),
            }

            # Do not present a weak signal as a planet.
            summary["orbital_period_days"] = None
            summary["planet_radius_earth_approx"] = None
            summary["orbital_distance_au_approx"] = None
            summary["radius_ratio_planet_to_star_approx"] = None

            summary["interpretation"] = (
                "No convincing planetary transit was detected. "
                "The best-fitting BLS signal is weak, ambiguous, "
                "or failed candidate-vetting checks. "
                "Its fitted parameters are provided only as "
                "diagnostics and must NOT be interpreted as "
                "properties of an actual planet. "
                "Additional observations may help determine "
                "whether a genuine transit signal is present."
            )

        candidate = (
            period,
            epoch,
            duration,
            depth,
            phase,
        )

    # ==========================================
    # STEP 6: SAVE DIAGNOSTIC PLOTS
    # ==========================================

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(10, 10),
    )

    axes[0].plot(
        t - t.min(),
        (y - 1) * 1e6,
        ".",
        ms=2,
        alpha=0.6,
    )

    axes[0].set(
        title=f"Candidate analysis: {path.name}",
        xlabel="Days since observation start",
        ylabel="Relative flux - 1 (ppm)",
    )

    if candidate is not None:
        (
            period,
            epoch,
            duration,
            depth,
            phase,
        ) = candidate

        axes[1].plot(
            np.asarray(periodogram.period),
            np.asarray(periodogram.power),
            lw=0.9,
        )

        axes[1].axvline(
            period,
            color="crimson",
            ls="--",
            label=f"P = {period:.6f} d",
        )

        axes[1].set_xscale("log")
        axes[1].legend()

        axes[1].set(
            xlabel="Period tested (days)",
            ylabel="BLS score",
        )

        zoom = (
            np.abs(phase)
            < min(
                period * 0.3,
                3 * duration,
            )
        )

        axes[2].plot(
            phase[zoom] * 24,
            (y[zoom] - 1) * 1e6,
            ".",
            alpha=0.4,
            ms=3,
        )

        axes[2].axvspan(
            -duration * 12,
            duration * 12,
            alpha=0.15,
            color="crimson",
        )

        axes[2].set(
            xlabel="Hours relative to predicted transit",
            ylabel="Relative flux - 1 (ppm)",
        )

    else:
        for ax in axes[1:]:
            ax.text(
                0.5,
                0.5,
                "Period search not possible from this time span",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )

            ax.set_xticks([])
            ax.set_yticks([])

    fig.tight_layout()

    fig.savefig(
        result_plot,
        dpi=150,
    )

    plt.close(fig)

    result_json.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    if include_plot_data:
        summary["plot_data"] = {
            "time": t,
            "flux": y,
            "raw_time": time_raw,
            "raw_flux": flux_raw,
        }
        if candidate is not None:
            period, epoch, duration, _, _ = candidate
            summary["plot_data"].update({
                "periods": np.asarray(periodogram.period, dtype=float),
                "power": np.asarray(periodogram.power, dtype=float),
                "period": period,
                "epoch": epoch,
                "duration": duration,
            })
    return summary


# ==========================================
# STEP 7: OPTIONAL COMMAND-LINE INTERFACE
# ==========================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Analyze a custom local light curve "
            "for possible planetary transits."
        )
    )

    parser.add_argument(
        "--file",
        required=True,
        dest="file_name",
    )

    parser.add_argument(
        "--time-unit",
        choices=["days", "hours"],
        default="days",
    )

    parser.add_argument(
        "--detrend",
        choices=["auto", "none", "flatten"],
        default="auto",
    )

    parser.add_argument(
        "--stellar-radius-solar",
        type=float,
        default=None,
    )

    parser.add_argument(
        "--stellar-mass-solar",
        type=float,
        default=None,
    )

    parser.add_argument(
        "--min-period-days",
        type=float,
        default=0.4,
    )

    parser.add_argument(
        "--max-period-days",
        type=float,
        default=20.0,
    )

    args = parser.parse_args()

    output = characterize_candidate(
        **vars(args)
    )

    print(
        json.dumps(
            output,
            indent=2,
        )
    )
