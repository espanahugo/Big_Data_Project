"""Download one public Kepler or TESS stellar light curve from NASA MAST."""

import argparse
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import lightkurve as lk
import matplotlib
matplotlib.use("Agg")  # Allow plot generation without a desktop display.
from matplotlib.figure import Figure
import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent
LIGHTCURVE_DIR = PROJECT_DIR / "data" / "lightcurves"
FITS_CACHE = PROJECT_DIR / "data" / "mast_cache"


def _safe_name(value: str) -> str:
    """Produce a safe, short filename component."""
    return re.sub(r"[^A-Za-z0-9_-]+", "_", value).strip("_")[:60]


def search_light_curves(target: str, mission: str = "Kepler", segment: int | None = None):
    """Find the pipeline products supported by ExoLab's downloader."""
    target = target.strip()
    if not target:
        raise ValueError("The target star name cannot be empty.")
    if mission not in ("Kepler", "TESS"):
        raise ValueError("mission must be 'Kepler' or 'TESS'.")
    if segment is not None and (not isinstance(segment, int) or segment < 0):
        raise ValueError("segment must be a non-negative integer or None.")

    options = {
        "mission": mission,
        "author": "Kepler" if mission == "Kepler" else "SPOC",
    }
    if mission == "Kepler":
        options["exptime"] = 1800  # Kepler long cadence (~30 minutes).
        if segment is not None:
            options["quarter"] = segment
    elif segment is not None:
        options["sector"] = segment

    return lk.search_lightcurve(target, **options)


def retrieve_light_curve(target: str, mission: str = "Kepler", segment: int | None = None) -> dict:
    """Retrieve ONE processed light-curve product, save Parquet and a plot.

    target: stellar host name or catalog identifier, e.g. 'Kepler-10'.
    mission: 'Kepler' or 'TESS'.
    segment: Kepler quarter or TESS sector; None selects first available product.
    """
    target = target.strip()
    found = search_light_curves(target, mission, segment)
    if len(found) == 0:
        raise ValueError(
            f"No {mission} light curves found for {target!r}"
            + (f" in segment {segment}." if segment is not None else ".")
        )

    LIGHTCURVE_DIR.mkdir(parents=True, exist_ok=True)
    FITS_CACHE.mkdir(parents=True, exist_ok=True)
    observation_label = str(found[0].table["mission"][0])
    lc = found[0].download(
        download_dir=str(FITS_CACHE),
        quality_bitmask="default",
        flux_column="pdcsap_flux",
    )
    if lc is None:
        raise RuntimeError("MAST returned no light-curve data.")

    # Astropy's TDB Julian Date makes Kepler/TESS time coordinates comparable.
    time_bjd_tdb = np.asarray(lc.time.tdb.jd, dtype=float)
    flux = np.asarray(lc.flux.value, dtype=float)
    flux_err = np.asarray(lc.flux_err.value, dtype=float)

    valid = np.isfinite(time_bjd_tdb) & np.isfinite(flux)
    time_bjd_tdb, flux, flux_err = (
        time_bjd_tdb[valid], flux[valid], flux_err[valid]
    )
    if len(flux) == 0:
        raise ValueError("The downloaded product contains no finite flux measurements.")

    median_flux = float(np.median(flux))
    if not np.isfinite(median_flux) or median_flux <= 0:
        raise ValueError("Cannot normalize a light curve with non-positive median flux.")

    data = pd.DataFrame({
        "time_bjd_tdb": time_bjd_tdb,
        "relative_flux": flux / median_flux,
        "relative_flux_err": flux_err / median_flux,
    }).sort_values("time_bjd_tdb").reset_index(drop=True)

    basename = "_".join([
        _safe_name(target), _safe_name(mission), _safe_name(observation_label)
    ])
    parquet_path = LIGHTCURVE_DIR / f"{basename}.parquet"
    plot_path = LIGHTCURVE_DIR / f"{basename}.png"
    metadata_path = LIGHTCURVE_DIR / f"{basename}.json"

    fig = Figure(figsize=(10, 4))
    ax = fig.subplots()
    ax.plot(
        data["time_bjd_tdb"] - data["time_bjd_tdb"].iloc[0],
        data["relative_flux"], ".", markersize=1.8,
    )
    ax.set_xlabel("Time since first observation (days)")
    ax.set_ylabel("Relative stellar flux")
    ax.set_title(f"{target} — {observation_label}")
    fig.tight_layout()

    summary = {
        "target": target,
        "mission": mission,
        "observing_segment": observation_label,
        "n_observations": int(len(data)),
        "time_span_days": round(float(data["time_bjd_tdb"].iloc[-1]
                                      - data["time_bjd_tdb"].iloc[0]), 3),
        "flux_type": "PDCSAP (pipeline-corrected), normalized by median",
        "time_coordinate": "BJD_TDB (days)",
        "source_archive": "NASA MAST via Lightkurve",
        "parquet_file": str(parquet_path),
        "plot_file": str(plot_path),
        "metadata_file": str(metadata_path),
    }
    # Prepare the complete artifacts before replacing any cached files.
    with TemporaryDirectory(prefix=".observation-", dir=LIGHTCURVE_DIR) as temporary:
        stage = Path(temporary)
        data.to_parquet(stage / parquet_path.name, index=False)
        fig.savefig(stage / plot_path.name, dpi=160)
        (stage / metadata_path.name).write_text(json.dumps(summary, indent=2), encoding="utf-8")
        for destination in (parquet_path, plot_path, metadata_path):
            (stage / destination.name).replace(destination)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download a NASA stellar light curve")
    parser.add_argument("--target", default="Kepler-10")
    parser.add_argument("--mission", choices=["Kepler", "TESS"], default="Kepler")
    parser.add_argument("--segment", type=int, default=None,
                        help="Kepler quarter or TESS sector (default: first found)")
    args = parser.parse_args()
    result = retrieve_light_curve(args.target, args.mission, args.segment)
    print(json.dumps(result, indent=2))
