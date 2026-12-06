"""Run the existing transit pipelines with web-safe inputs and outputs."""

import json
import logging
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

ROOT = Path(__file__).resolve().parents[1]
MAX_UPLOAD_MIB = 10
MAX_MEASUREMENTS = 50_000
UPLOAD_SUFFIXES = {".csv", ".parquet", ".fits", ".fit", ".fts"}
SAMPLES = {
    "Synthetic unknown star": "synthetic_unknown_star.csv",
    "Synthetic star 2": "synthetic_star_2.csv",
    "Synthetic star 3": "synthetic_star_3.csv",
}
_SEGMENT = re.compile(r"\b(?:quarter|sector)\s+(\d+)\b", re.I)
_PATH_KEYS = {
    "input_file", "input_parquet", "source_parquet", "diagnostic_plot", "results_json",
}
ANALYSIS_LOCK = Lock()
MAST_DOWNLOAD_LOCK = Lock()
_LOG = logging.getLogger(__name__)


class ObservationIssue(ValueError):
    """An explanation suitable for the application page."""


def _analysis_message(error):
    message = str(error)
    if message.startswith("Missing time or brightness column"):
        return "Include a time column and either a flux or magnitude column."
    if message.startswith((
        "At least 60", "Time stamps must be unique", "Insufficient usable data",
        "Sampling cadence is too coarse", "BLS could not find a finite candidate period",
        "Insufficient data points", "Input exceeds", "This time span and period range",
        "At least 200", "Observation times must be unique", "Observation span is too short",
        "Each subset needs", "Need at least 500", "Training observation span is too short",
        "Insufficient observed points",
    )):
        return message
    return "The light curve could not be analyzed. Check its format, time units, and period bounds."


def _public_result(result):
    plot_path = Path(result["diagnostic_plot"])
    return {
        "summary": {key: value for key, value in result.items() if key not in _PATH_KEYS | {"plot_data"}},
        "diagnostic_plot": plot_path.read_bytes(),
        "plot_data": result.get("plot_data"),
    }


def analyze_uploaded_curve(file_name, content, stellar_radius_solar=None,
                           stellar_mass_solar=None, time_unit="days",
                           min_period_days=0.4, max_period_days=20.0):
    """Analyze a single observation in an isolated, automatically removed directory."""
    from candidate_characterization import characterize_candidate

    if not file_name or any(char in file_name for char in ("/", "\\", "\0")):
        raise ObservationIssue("Choose a single light-curve file.")
    suffix = Path(file_name).suffix.lower()
    if suffix not in UPLOAD_SUFFIXES:
        raise ObservationIssue("Choose a CSV, Parquet, or compatible light-curve FITS file.")
    if not content or len(content) > MAX_UPLOAD_MIB * 1024**2:
        raise ObservationIssue(f"Choose a nonempty file up to {MAX_UPLOAD_MIB} MiB.")
    if suffix in {".fits", ".fit", ".fts"}:
        time_unit = "days"

    try:
        with TemporaryDirectory(prefix="exolab-observation-") as temporary:
            observation_dir = Path(temporary)
            path = observation_dir / f"observation{suffix}"
            path.write_bytes(content)
            with ANALYSIS_LOCK:
                result = characterize_candidate(
                    path.name,
                    stellar_radius_solar=stellar_radius_solar,
                    stellar_mass_solar=stellar_mass_solar,
                    min_period_days=min_period_days,
                    max_period_days=max_period_days,
                    time_unit=time_unit,
                    observation_dir=observation_dir,
                    output_dir=observation_dir,
                    include_plot_data=True,
                    max_measurements=MAX_MEASUREMENTS,
                    max_trial_periods=150_000,
                )
            return _public_result(result)
    except (ValueError, RuntimeError) as error:
        raise ObservationIssue(_analysis_message(error)) from error
    except Exception as error:
        _LOG.warning("Upload analysis failed (%s)", type(error).__name__)
        raise ObservationIssue("The file could not be read as a light curve.") from error


def analyze_sample(sample, **options):
    name = SAMPLES[sample]
    return analyze_uploaded_curve(name, (ROOT / "examples" / name).read_bytes(), **options)


def validate_target(target):
    target = target.strip()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 .+'_-]{0,59}", target):
        raise ObservationIssue("Enter a stellar host name or catalog identifier such as Kepler-10 or TIC 261136679.")
    return target


def cached_nasa_segments(target, mission):
    """Read segment labels for observations already available on this server."""
    folder = ROOT / "data" / "lightcurves"
    segments = set()
    for sidecar in folder.glob("*.json"):
        try:
            metadata = json.loads(sidecar.read_text(encoding="utf-8"))
            if not isinstance(metadata, dict):
                continue
        except (OSError, ValueError):
            continue
        if str(metadata.get("target", "")).casefold() != target.casefold():
            continue
        if str(metadata.get("mission", "")).casefold() != mission.casefold():
            continue
        match = _SEGMENT.search(str(metadata.get("observing_segment", "")))
        parquet = sidecar.with_suffix(".parquet").resolve()
        if match and parquet.is_file() and parquet.is_relative_to(folder.resolve()):
            segments.add(int(match[1]))
    return sorted(segments)


def available_nasa_segments(target, mission):
    """Return the quarters or sectors for the same products used by ExoLab."""
    from lightcurves import search_light_curves

    target = validate_target(target)
    try:
        found = search_light_curves(target, mission)
    except Exception as error:
        _LOG.warning("MAST lookup failed (%s)", type(error).__name__)
        raise ObservationIssue("NASA MAST is unavailable. Try again later or use a cached observation.") from error
    if len(found) == 0:
        return []
    return sorted({int(match[1]) for label in found.table["mission"]
                   if (match := _SEGMENT.search(str(label)))})


def run_nasa_analysis(target, mission, segment):
    """Retrieve or reuse the requested observing segment and run both pipelines."""
    from lightcurves import retrieve_light_curve
    from transit_analysis import analyze_transits
    from transit_validation import validate_transit_predictions

    target = validate_target(target)
    with MAST_DOWNLOAD_LOCK:
        cached = segment in cached_nasa_segments(target, mission)
        if not cached:
            try:
                retrieve_light_curve(target, mission, segment)
            except Exception as error:
                _LOG.warning("MAST download failed (%s)", type(error).__name__)
                raise ObservationIssue(
                    "Could not download that observing segment from NASA MAST. Check the connection and try again."
                ) from error
    with ANALYSIS_LOCK:
        try:
            result = _public_result(analyze_transits(target, mission, segment, include_plot_data=True))
        except (ValueError, RuntimeError) as error:
            raise ObservationIssue(_analysis_message(error)) from error
        except Exception as error:
            _LOG.warning("NASA BLS analysis failed (%s)", type(error).__name__)
            raise ObservationIssue("The cached photometry could not be analyzed.") from error

        try:
            result["validation"] = _public_result(validate_transit_predictions(target, mission, segment))
        except ValueError as error:
            result["validation_issue"] = _analysis_message(error)
        except Exception as error:
            _LOG.warning("Held-out analysis failed (%s)", type(error).__name__)
            result["validation_issue"] = "The held-out pipeline could not evaluate this observation."
        result["source"] = "Cached NASA photometry" if cached else "Downloaded NASA photometry"
    return result
