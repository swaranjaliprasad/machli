"""
Synthetic telemetry generator (Component 1).

Produces telemetry with the SAME columns as the real serial logs by running the longitudinal
simulator in sim/auv_sim.py with randomised missions / gains / plant constants / elevator
dither (excitation).  Used to (a) build training data before real logs exist, (b) unit-test
the parser, (c) create fault-injection datasets.
"""
from __future__ import annotations

import random
from pathlib import Path
from typing import List, Optional

import pandas as pd

import config as C
from sim.auv_sim import (ControllerGains, Fault, PlantParams, random_mission, random_plant,
                         simulate)


def dataframe_to_serial_text(df: pd.DataFrame) -> str:
    """Render a telemetry DataFrame as the recommended firmware `DATA,...` lines (for parser tests)."""
    lines = ["AUV simulator boot", "Step 0 started: Warm-up"]
    for r in df.itertuples(index=False):
        lines.append(
            f"DATA,{r.timestamp_ms},{r.state},{r.mission_step},{r.depth_m:.4f},{r.target_depth_m:.3f},"
            f"{r.pitch_deg:.3f},{r.pitch_rate_dps:.3f},{r.tail_hz:.2f},{r.tail_amp_deg:.1f},"
            f"{r.turn_bias_deg:.1f},{r.tail_cmd_deg:.2f},{r.elev_cmd_deg:.2f}"
        )
    return "\n".join(lines) + "\n"


def generate_runs(
    n_runs: int,
    seed: int = 0,
    deep_prob: float = 0.1,
    dither_std_deg: float = 4.0,
    randomize_gains: bool = True,
    randomize_plant: bool = True,
    include_nominal_first: bool = True,
    id_prefix: str = "sim",
    out_dir: Optional[Path] = None,
) -> pd.DataFrame:
    """Return one DataFrame with `n_runs` runs (optionally also write one CSV per run)."""
    rng = random.Random(seed)
    frames: List[pd.DataFrame] = []
    for i in range(n_runs):
        run_id = f"{id_prefix}{i:04d}"
        if include_nominal_first and i == 0:
            mission, gains, plant, dither = list(C.MISSION), ControllerGains(), PlantParams(), 0.0
        else:
            mission = random_mission(rng, deep_prob)
            gains = ControllerGains(
                kz=rng.uniform(20, 90), kp=rng.uniform(1.0, 4.0),
                kd=rng.uniform(0.3, 1.6), theta_max=rng.uniform(8, 18),
            ) if randomize_gains else ControllerGains()
            plant = random_plant(rng) if randomize_plant else PlantParams()
            dither = dither_std_deg
        df = simulate(mission=mission, gains=gains, plant=plant, seed=rng.randrange(10**9),
                      dither_std_deg=dither, run_id=run_id)
        frames.append(df)
        if out_dir is not None:
            Path(out_dir).mkdir(parents=True, exist_ok=True)
            df.to_csv(Path(out_dir) / f"{run_id}.csv", index=False)
    return pd.concat(frames, ignore_index=True)


def random_fault(rng: random.Random, kind: Optional[str] = None, t_total: float = 60.0) -> Fault:
    kind = kind or rng.choice(["gyro_drift", "sensor_freeze", "adc_spike", "elev_stall"])
    t0 = rng.uniform(C.WAIT_S + 12.0, C.WAIT_S + 38.0)
    dur = rng.uniform(6.0, 14.0)
    if kind == "gyro_drift":
        return Fault(kind, t0, t0 + dur, magnitude=rng.choice([-1, 1]) * rng.uniform(4.0, 8.0))
    if kind == "sensor_freeze":
        return Fault(kind, t0, t0 + dur, channel=rng.choice(["imu", "depth"]))
    if kind == "adc_spike":
        return Fault(kind, t0, t0 + dur, magnitude=rng.uniform(0.15, 0.35))
    return Fault("elev_stall", t0, t0 + dur)
