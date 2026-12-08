"""
Surrogate pitch / depth dynamics model (Component 2).

Learns   x[t+1] - x[t]   for  x = (pitch, pitch_rate, depth)  from a short history window of
states and ACTIONS, then rolls forward recursively for multi-step prediction.

Key design points
  * tail_cmd_deg is NOT used (at 5 Hz logging a 2 Hz tail beat is aliased noise).  The tail
    enters through its envelope  u_proxy = tail_hz * tail_amp  (speed ~ f*A), which is what
    actually drives hydrodynamic force.
  * Elevator authority scales with speed^2, so an explicit interaction feature
    elev_dev * u_proxy^2 is provided (otherwise a linear model cannot represent it).
  * Scalers live inside the sklearn Pipeline => fitted on training data only.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config as C

STATE_COLS = ["pitch_deg", "pitch_rate_dps", "depth_m"]
TARGET_NAMES = ["d_pitch", "d_rate", "d_depth"]


# --------------------------------------------------------------------------- run arrays
@dataclass
class RunArrays:
    """Column arrays for all runs concatenated + bookkeeping of run boundaries."""
    pitch: np.ndarray
    rate: np.ndarray
    depth: np.ndarray
    elev_dev: np.ndarray
    u_proxy: np.ndarray
    running: np.ndarray
    hz: np.ndarray
    amp: np.ndarray
    bias: np.ndarray
    run_start: np.ndarray   # index of first row of the run that row belongs to
    run_end: np.ndarray     # index of last row of that run (inclusive)

    @property
    def n(self) -> int:
        return len(self.pitch)


def to_arrays(df: pd.DataFrame) -> RunArrays:
    df = df.sort_values(["run_id", "timestamp_ms"]).reset_index(drop=True)
    starts = np.zeros(len(df), dtype=int)
    ends = np.zeros(len(df), dtype=int)
    for _, idx in df.groupby("run_id", sort=False).indices.items():
        starts[idx] = idx.min()
        ends[idx] = idx.max()
    active = df["state"].isin(["RUNNING", "ABORT"]).to_numpy(float)
    return RunArrays(
        pitch=df["pitch_deg"].to_numpy(float),
        rate=df["pitch_rate_dps"].to_numpy(float),
        depth=df["depth_m"].to_numpy(float),
        elev_dev=df["elev_cmd_deg"].to_numpy(float) - C.ELEV_CENTER_DEG,
        u_proxy=df["tail_hz"].to_numpy(float) * df["tail_amp_deg"].to_numpy(float),
        running=active,
        hz=df["tail_hz"].to_numpy(float),
        amp=df["tail_amp_deg"].to_numpy(float),
        bias=df["turn_bias_deg"].to_numpy(float),
        run_start=starts, run_end=ends,
    )


# --------------------------------------------------------------------------- features
def make_features(pitch, rate, depth, elev_dev, u_proxy, running, bias) -> np.ndarray:
    """
    Every input is an (N, W) array, column W-1 = newest sample.  Returns (N, F).
    The SAME function is used for training and for recursive rollout (no train/serve skew).
    """
    u = u_proxy / 60.0                     # ~1 at nominal cruise (2 Hz * 30 deg)
    elev_u2 = elev_dev * u * u
    cur = slice(-1, None)
    feats = [
        pitch, rate, depth, elev_dev, u, running, elev_u2,
        np.abs(bias[:, cur]) / 10.0,
        # change over the window: gives the model velocity-like information
        np.diff(pitch, axis=1), np.diff(rate, axis=1), np.diff(depth, axis=1),
    ]
    return np.concatenate(feats, axis=1)


def build_supervised(arr: RunArrays, W: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sliding windows that never cross a run boundary. Returns X, Y, idx_of_newest_sample."""
    g = np.arange(arr.n)
    valid = (g - W + 1 >= arr.run_start) & (g + 1 <= arr.run_end)
    t = g[valid]
    win = t[:, None] + np.arange(-W + 1, 1)[None, :]          # (N, W)
    X = make_features(arr.pitch[win], arr.rate[win], arr.depth[win], arr.elev_dev[win],
                      arr.u_proxy[win], arr.running[win], arr.bias[win])
    Y = np.stack([arr.pitch[t + 1] - arr.pitch[t],
                  arr.rate[t + 1] - arr.rate[t],
                  arr.depth[t + 1] - arr.depth[t]], axis=1)
    return X, Y, t


# --------------------------------------------------------------------------- model
class SurrogateDynamics:
    def __init__(self, kind: str = "ridge", window: int = 4, alpha: float = 1.0, random_state: int = 0):
        assert kind in ("ridge", "gbm")
        self.kind, self.W = kind, window
        if kind == "ridge":
            est = Ridge(alpha=alpha)
        else:
            est = MultiOutputRegressor(HistGradientBoostingRegressor(
                max_iter=300, learning_rate=0.05, max_depth=6, l2_regularization=1.0,
                random_state=random_state))
        self.pipe = make_pipeline(StandardScaler(), est)
        self.fitted = False

    # -- training
    def fit(self, train_df: pd.DataFrame) -> "SurrogateDynamics":
        X, Y, _ = build_supervised(to_arrays(train_df), self.W)
        self.pipe.fit(X, Y)
        self.fitted = True
        return self

    def one_step_metrics(self, df: pd.DataFrame) -> Dict[str, float]:
        X, Y, _ = build_supervised(to_arrays(df), self.W)
        P = self.pipe.predict(X)
        out = {}
        for j, name in enumerate(TARGET_NAMES):
            out[f"rmse_{name}"] = float(np.sqrt(np.mean((P[:, j] - Y[:, j]) ** 2)))
            out[f"rmse_{name}_zero_baseline"] = float(np.sqrt(np.mean(Y[:, j] ** 2)))
            ss_res, ss_tot = np.sum((P[:, j] - Y[:, j]) ** 2), np.sum((Y[:, j] - Y[:, j].mean()) ** 2)
            out[f"r2_{name}"] = float(1 - ss_res / ss_tot)
        return out

    # -- inference
    def step(self, state_win: np.ndarray, act_win: Dict[str, np.ndarray]) -> np.ndarray:
        """state_win: (N, W, 3) [pitch, rate, depth]; act_win: dict of (N, W) arrays
        (elev_dev, u_proxy, running, bias).  Returns the predicted NEXT state (N, 3)."""
        X = make_features(state_win[:, :, 0], state_win[:, :, 1], state_win[:, :, 2],
                          act_win["elev_dev"], act_win["u_proxy"], act_win["running"], act_win["bias"])
        delta = self.pipe.predict(X)
        nxt = state_win[:, -1, :] + delta
        nxt[:, 2] = np.clip(nxt[:, 2], 0.0, C.MAX_DEPTH_M)       # physical bound: stay inside [0, 1.5] m
        nxt[:, 0] = np.clip(nxt[:, 0], -90.0, 90.0)
        return nxt

    def predict_horizon(self, state_win: np.ndarray, future_actions: Dict[str, np.ndarray],
                        horizon: int) -> np.ndarray:
        """
        Open-loop recursive rollout.
          state_win       : (N, W, 3) most recent W measured states (newest last)
          future_actions  : dict of (N, W-1+horizon) arrays, i.e. the W-1 actions that go with the
                            window's older samples + the action at the window's newest sample and
                            every later step -> actions aligned with  [t-W+1 ... t+horizon-1]
          returns         : (N, horizon, 3) predicted states for t+1 ... t+horizon
        """
        W = self.W
        sw = state_win.copy()
        out = np.zeros((sw.shape[0], horizon, 3))
        for k in range(horizon):
            aw = {name: a[:, k:k + W] for name, a in future_actions.items()}
            nxt = self.step(sw, aw)
            out[:, k, :] = nxt
            sw = np.concatenate([sw[:, 1:, :], nxt[:, None, :]], axis=1)
        return out

    # -- persistence
    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"kind": self.kind, "W": self.W, "pipe": self.pipe}, path)

    @staticmethod
    def load(path: str | Path) -> "SurrogateDynamics":
        d = joblib.load(path)
        m = SurrogateDynamics(kind=d["kind"], window=d["W"])
        m.pipe, m.fitted = d["pipe"], True
        return m
