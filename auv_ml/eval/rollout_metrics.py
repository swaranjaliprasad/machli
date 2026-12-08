"""Multi-step rollout evaluation vs the persistence baseline (Component 2)."""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

from models.surrogate_dynamics import SurrogateDynamics, to_arrays


def _gather(arr, W: int, H: int, only_active: bool, stride: int):
    g = np.arange(arr.n)
    valid = (g - W + 1 >= arr.run_start) & (g + H <= arr.run_end)
    if only_active:                                    # start rollouts only while the vehicle is swimming
        valid &= arr.running.astype(bool)
    t = g[valid][::stride]
    win = t[:, None] + np.arange(-W + 1, 1)[None, :]                 # state window indices
    act = t[:, None] + np.arange(-W + 1, H)[None, :]                 # action indices (W-1+H)
    state_win = np.stack([arr.pitch[win], arr.rate[win], arr.depth[win]], axis=2)
    future = {"elev_dev": arr.elev_dev[act], "u_proxy": arr.u_proxy[act],
              "running": arr.running[act], "bias": arr.bias[act]}
    truth = np.stack([arr.pitch[t[:, None] + np.arange(1, H + 1)],
                      arr.rate[t[:, None] + np.arange(1, H + 1)],
                      arr.depth[t[:, None] + np.arange(1, H + 1)]], axis=2)
    return state_win, future, truth


def compute_rmse_horizon(model: SurrogateDynamics, df: pd.DataFrame, horizon: int = 25,
                         only_active: bool = True, stride: int = 1) -> pd.DataFrame:
    """RMSE of pitch/depth at k = 1..horizon steps ahead: surrogate vs persistence (x[t+k] = x[t])."""
    arr = to_arrays(df)
    sw, fut, truth = _gather(arr, model.W, horizon, only_active, stride)
    if len(sw) == 0:
        raise ValueError("no valid rollout windows in this data")
    pred = model.predict_horizon(sw, fut, horizon)
    pers = np.repeat(sw[:, -1:, :], horizon, axis=1)
    rows = []
    for k in range(horizon):
        rows.append(dict(
            step=k + 1,
            seconds=(k + 1) * 0.2,
            pitch_rmse_model=float(np.sqrt(np.mean((pred[:, k, 0] - truth[:, k, 0]) ** 2))),
            pitch_rmse_persist=float(np.sqrt(np.mean((pers[:, k, 0] - truth[:, k, 0]) ** 2))),
            depth_rmse_model=float(np.sqrt(np.mean((pred[:, k, 2] - truth[:, k, 2]) ** 2))),
            depth_rmse_persist=float(np.sqrt(np.mean((pers[:, k, 2] - truth[:, k, 2]) ** 2))),
        ))
    out = pd.DataFrame(rows)
    out.attrs["n_windows"] = len(sw)
    out.attrs["finite"] = bool(np.isfinite(pred).all())
    return out


def summarize(metrics: pd.DataFrame) -> Dict[str, float]:
    last = metrics.iloc[-1]
    mean = metrics.mean(numeric_only=True)
    return {
        "n_windows": metrics.attrs.get("n_windows"),
        "pitch_rmse_model_mean": mean["pitch_rmse_model"], "pitch_rmse_persist_mean": mean["pitch_rmse_persist"],
        "depth_rmse_model_mean": mean["depth_rmse_model"], "depth_rmse_persist_mean": mean["depth_rmse_persist"],
        "depth_rmse_model_last": last["depth_rmse_model"], "depth_rmse_persist_last": last["depth_rmse_persist"],
        "pitch_beats_persistence_frac_of_horizon": float(
            (metrics["pitch_rmse_model"] < metrics["pitch_rmse_persist"]).mean()),
        "depth_beats_persistence_frac_of_horizon": float(
            (metrics["depth_rmse_model"] < metrics["depth_rmse_persist"]).mean()),
        "all_finite": metrics.attrs.get("finite"),
    }
