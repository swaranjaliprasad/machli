"""
Fault injection (Component 4).

Two levels:
  * LOG-LEVEL  (inject_* below): corrupt a nominal telemetry DataFrame in place of a copy -
    works on REAL serial logs too.  Covers sensor faults only (gyro drift, freeze, spikes).
  * SIM-LEVEL  (make_fault_dataset): faults are applied inside the simulator, so the closed-loop
    effect is physical (frozen IMU -> controller reacts to a stale value, stalled elevator ->
    commands no longer move the vehicle).  Covers the actuator-stall fault as well.
Every injector writes fault_label:  0 NOMINAL, 1 SENSOR_ANOMALY, 2 ACTUATOR_MISMATCH.
"""
from __future__ import annotations

import random
from typing import List, Tuple

import numpy as np
import pandas as pd

import config as C
from ingestion.mock_generator import random_fault
from sim.auv_sim import ControllerGains, PlantParams, random_mission, random_plant, simulate


def _ensure_label(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if C.FAULT_COLUMN not in df.columns:
        df[C.FAULT_COLUMN] = 0
    return df


def _mask(df: pd.DataFrame, t0: float, t1: float) -> np.ndarray:
    return ((df["elapsed_s"] >= t0) & (df["elapsed_s"] < t1)).to_numpy()


def inject_gyro_drift(df: pd.DataFrame, t0: float, t1: float, final_bias_dps: float) -> pd.DataFrame:
    """Linearly growing gyro bias; the integrated pitch drifts with it (comp. filter leaks 2 %)."""
    df = _ensure_label(df)
    m = _mask(df, t0, t1)
    ramp = np.clip((df["elapsed_s"].to_numpy() - t0) / max(1e-6, t1 - t0), 0, 1)
    bias = final_bias_dps * ramp * m
    df["pitch_rate_dps"] = df["pitch_rate_dps"] + bias
    # steady-state pitch error of the 98/2 filter for a constant bias b is ~ b * 0.98 deg
    df["pitch_deg"] = df["pitch_deg"] + 0.98 * bias
    df.loc[m, C.FAULT_COLUMN] = 1
    return df


def inject_sensor_freeze(df: pd.DataFrame, t0: float, t1: float, channel: str = "imu") -> pd.DataFrame:
    df = _ensure_label(df)
    m = _mask(df, t0, t1)
    if not m.any():
        return df
    first = np.argmax(m)
    cols = ["pitch_deg", "pitch_rate_dps"] if channel == "imu" else ["depth_m"]
    for c in cols:
        df.loc[m, c] = df[c].iloc[first]
    df.loc[m, C.FAULT_COLUMN] = 1
    return df


def inject_adc_spikes(df: pd.DataFrame, t0: float, t1: float, size_m: float = 0.2,
                      prob: float = 0.15, seed: int = 0) -> pd.DataFrame:
    df = _ensure_label(df)
    rng = np.random.default_rng(seed)
    m = _mask(df, t0, t1)
    spikes = rng.choice([-1.0, 1.0], size=len(df)) * size_m * (rng.random(len(df)) < prob)
    df["depth_m"] = np.clip(df["depth_m"] + spikes * m, 0.0, C.MAX_DEPTH_M)
    df.loc[m, C.FAULT_COLUMN] = 1
    return df


# --------------------------------------------------------------------------- sim-level dataset
def make_fault_dataset(n_nominal: int, n_faulty: int, seed: int = 0, id_prefix: str = "f"
                       ) -> pd.DataFrame:
    """Nominal runs + runs each containing exactly one injected fault (types cycled evenly)."""
    rng = random.Random(seed)
    kinds = ["gyro_drift", "sensor_freeze", "adc_spike", "elev_stall"]
    frames: List[pd.DataFrame] = []

    def run(i: int, fault=None):
        mission = random_mission(rng, 0.0) if i % 3 else list(C.MISSION)
        gains = ControllerGains(kz=rng.uniform(30, 80), kp=rng.uniform(1.5, 3.5),
                                kd=rng.uniform(0.5, 1.4), theta_max=rng.uniform(10, 18))
        return simulate(mission=mission, gains=gains, plant=random_plant(rng), seed=rng.randrange(10**9),
                        faults=[fault] if fault else [], dither_std_deg=3.0,
                        run_id=f"{id_prefix}{len(frames):04d}")

    for i in range(n_nominal):
        frames.append(run(i))
    for j in range(n_faulty):
        frames.append(run(j, random_fault(rng, kind=kinds[j % len(kinds)])))
    out = pd.concat(frames, ignore_index=True)
    out["fault_kind"] = ""
    return out
