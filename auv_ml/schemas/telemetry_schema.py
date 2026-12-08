"""Telemetry sample definition + validation (Component 1)."""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict, fields
from typing import List

import pandas as pd

import config as C


@dataclass
class TelemetrySample:
    run_id: str
    timestamp_ms: int
    mission_step: int          # 0..4 during RUNNING, -1 when WAITING/DONE/ABORT before/after steps
    state: str                 # WAITING | RUNNING | ABORT | DONE
    depth_m: float
    target_depth_m: float
    pitch_deg: float
    pitch_rate_dps: float
    tail_hz: float
    tail_amp_deg: float
    turn_bias_deg: float
    tail_cmd_deg: float
    elev_cmd_deg: float

    @property
    def elapsed_s(self) -> float:
        return self.timestamp_ms / 1000.0

    def validate(self) -> List[str]:
        """Return a list of problems (empty list == valid)."""
        errs = []
        if self.state not in C.STATES:
            errs.append(f"unknown state {self.state!r}")
        numeric = [
            "depth_m", "target_depth_m", "pitch_deg", "pitch_rate_dps", "tail_hz",
            "tail_amp_deg", "turn_bias_deg", "tail_cmd_deg", "elev_cmd_deg",
        ]
        for name in numeric:
            v = getattr(self, name)
            if v is None or not math.isfinite(v):
                errs.append(f"{name} is not finite")
        if self.timestamp_ms < 0:
            errs.append("negative timestamp")
        if math.isfinite(self.depth_m) and not (-0.2 <= self.depth_m <= C.MAX_DEPTH_M + 0.2):
            errs.append(f"depth_m out of range: {self.depth_m}")
        if math.isfinite(self.pitch_deg) and abs(self.pitch_deg) > 90.5:
            errs.append(f"pitch_deg out of range: {self.pitch_deg}")
        return errs

    def to_row(self) -> dict:
        d = asdict(self)
        d["elapsed_s"] = self.elapsed_s
        return d


def validate_dataframe(df: pd.DataFrame, require_no_nan: bool = True) -> List[str]:
    """Schema check for a whole telemetry DataFrame. Returns list of problems."""
    errs: List[str] = []
    missing = [c for c in C.TELEMETRY_COLUMNS if c not in df.columns]
    if missing:
        errs.append(f"missing columns: {missing}")
        return errs
    if require_no_nan:
        nan_cols = [c for c in C.TELEMETRY_COLUMNS if df[c].isna().any()]
        if nan_cols:
            errs.append(f"NaNs in columns: {nan_cols}")
    bad_state = ~df["state"].isin(C.STATES)
    if bad_state.any():
        errs.append(f"{int(bad_state.sum())} rows with unknown state")
    # timestamps must be non-decreasing within each run
    for rid, g in df.groupby("run_id"):
        if (g["timestamp_ms"].diff().dropna() < 0).any():
            errs.append(f"run {rid}: timestamps go backwards")
    return errs


SAMPLE_FIELD_NAMES = [f.name for f in fields(TelemetrySample)]
