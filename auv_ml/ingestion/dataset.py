"""Loading, validating and splitting telemetry (Component 1)."""
from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import pandas as pd

import config as C
from schemas.telemetry_schema import validate_dataframe


def load_runs(folder: str | Path = C.DATA_RAW) -> pd.DataFrame:
    files = sorted(Path(folder).glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"no CSV files in {folder}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    errs = validate_dataframe(df)
    if errs:
        raise ValueError(f"telemetry validation failed: {errs}")
    return df.sort_values(["run_id", "timestamp_ms"]).reset_index(drop=True)


def split_runs(df: pd.DataFrame, train: float = 0.7, val: float = 0.15
               ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Run-level, ORDER-PRESERVING split (no shuffling, no window can straddle two splits).
    Runs are ordered by run_id; the first 70 % train, next 15 % validation, last 15 % test.
    """
    runs: List[str] = sorted(df["run_id"].unique())
    n = len(runs)
    n_tr, n_va = int(round(n * train)), int(round(n * val))
    tr, va, te = runs[:n_tr], runs[n_tr:n_tr + n_va], runs[n_tr + n_va:]
    pick = lambda ids: df[df["run_id"].isin(ids)].reset_index(drop=True)
    return pick(tr), pick(va), pick(te)
