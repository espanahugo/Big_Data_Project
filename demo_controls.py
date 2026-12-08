"""Create reproducible positive and negative synthetic stellar light curves.

This extracts the original notebook's fixed-seed observation generator into a
small reusable helper. No synthetic data are presented as actual NASA data.
"""
from pathlib import Path

import numpy as np
import pandas as pd


def generate_demo_controls(directory: str | Path, seed: int = 20261130) -> dict:
    """Generate an injected-transit and a noise-only light curve (same times)."""
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    # Irregular nightly observations with gaps in a realistic ground-based cadence.
    time_blocks = []
    for day in range(80):
        if rng.random() > 0.80:
            continue
        start = 0.14 + rng.uniform(-0.02, 0.02)
        cadence_times = day + start + np.linspace(0, 0.40, 55)
        time_blocks.append(
            cadence_times + rng.normal(0, 0.00025, len(cadence_times))
        )
    obs_time = np.sort(np.concatenate(time_blocks))

    injection = {
        "orbital_period_days": 2.36,
        "transit_depth_ppm": 12000.0,
        "duration_hours": 3.0,
        "epoch_days": 0.34,
        "stellar_radius_solar": 0.9,
        "stellar_mass_solar": 0.9,
    }
    phase = (
        (obs_time - injection["epoch_days"] + injection["orbital_period_days"]/2)
        % injection["orbital_period_days"] - injection["orbital_period_days"]/2
    )
    in_transit = np.abs(phase) < injection["duration_hours"] / 48

    noise_level = 0.0014
    positive_flux = 1.0 + rng.normal(0, noise_level, obs_time.size)
    positive_flux[in_transit] -= injection["transit_depth_ppm"] * 1e-6
    negative_flux = 1.0 + rng.normal(0, noise_level, obs_time.size)

    paths = {}
    for key, name, flux in (
        ("positive", "demo_positive_transit.csv", positive_flux),
        ("negative", "demo_noise_control.csv", negative_flux),
    ):
        destination = folder / name
        pd.DataFrame({
            "time": obs_time,
            "flux": flux,
            "flux_err": np.full(obs_time.size, noise_level),
        }).to_csv(destination, index=False)
        paths[key] = destination

    return {
        "seed": seed,
        "injection": injection,
        "positive_file": str(paths["positive"]),
        "negative_file": str(paths["negative"]),
        "n_observations_per_star": len(obs_time),
    }
