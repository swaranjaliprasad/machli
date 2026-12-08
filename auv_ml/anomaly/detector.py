"""
Sensor / actuator fault detector (Component 4).

Flags per sliding window:  0 NOMINAL, 1 SENSOR_ANOMALY, 2 ACTUATOR_MISMATCH.
It ONLY ADVISES - the deterministic ">98 % of 1.5 m -> ABORT" check in the firmware stays the
authority; hook the flag into the state machine only after the firmware teammate agrees.

Evidence used (all computed on a 2 s window = 10 samples @ 5 Hz):
  * frozen channel      : fraction of exactly-repeated samples        -> sensor
  * depth spike         : max |depth step|                            -> sensor
  * gyro/pitch mismatch : mean(rate) - d(pitch)/dt  (kinematic residual) -> sensor (drift)
  * actuator residual   : RMS of the surrogate's one-step prediction error -> actuator
  * IsolationForest     : trained on NOMINAL windows only, catches combinations of the above
Rule thresholds are derived from nominal-data quantiles, the IsolationForest threshold is tuned
on a validation set that contains injected faults (max false-positive rate enforced).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

import config as C
from models.surrogate_dynamics import SurrogateDynamics, build_supervised, to_arrays

FEATURE_NAMES = [
    "pitch_std", "rate_std", "depth_std",
    "pitch_meandiff", "rate_meandiff", "depth_meandiff",
    "depth_maxdiff", "frozen_imu", "frozen_depth",
    "kin_resid", "res_pitch", "res_rate", "res_depth", "res_pitch_mean", "res_rate_mean",
    "elev_std", "running_frac",
]


# --------------------------------------------------------------------------- feature extraction
def surrogate_residuals(model: SurrogateDynamics, df: pd.DataFrame) -> np.ndarray:
    """One-step prediction residual (actual - predicted) for every row; rows without enough
    history get 0.  Shape (N, 3) aligned with the (run_id, timestamp)-sorted df."""
    arr = to_arrays(df)
    X, Y, t = build_supervised(arr, model.W)
    pred = model.pipe.predict(X)
    res = np.zeros((arr.n, 3))
    res[t + 1] = Y - pred
    return res


def extract_window_features(df: pd.DataFrame, surrogate: SurrogateDynamics, window: int = 10,
                            stride: int = 1) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Return (features, meta).  meta has run_id, end row, t_end, fault label (window majority)."""
    df = df.sort_values(["run_id", "timestamp_ms"]).reset_index(drop=True)
    res_all = surrogate_residuals(surrogate, df)
    has_label = C.FAULT_COLUMN in df.columns
    feats, metas = [], []
    for rid, idx in df.groupby("run_id", sort=False).indices.items():
        g = df.iloc[idx]
        if len(g) < window + 1:
            continue
        dt = float(np.median(np.diff(g["elapsed_s"].to_numpy())))
        P, R, Z = (g[c].to_numpy(float) for c in ("pitch_deg", "pitch_rate_dps", "depth_m"))
        E = g["elev_cmd_deg"].to_numpy(float)
        run_flag = g["state"].isin(["RUNNING", "ABORT"]).to_numpy(float)
        res = res_all[idx]
        sw = lambda a: sliding_window_view(a, window)[::stride]
        Pw, Rw, Zw, Ew, Fw = sw(P), sw(R), sw(Z), sw(E), sw(run_flag)
        dP, dR, dZ = np.diff(Pw, axis=1), np.diff(Rw, axis=1), np.diff(Zw, axis=1)
        T = dt * (window - 1)
        f = pd.DataFrame({
            "pitch_std": Pw.std(1), "rate_std": Rw.std(1), "depth_std": Zw.std(1),
            "pitch_meandiff": np.abs(dP).mean(1), "rate_meandiff": np.abs(dR).mean(1),
            "depth_meandiff": np.abs(dZ).mean(1),
            "depth_maxdiff": np.abs(dZ).max(1),
            "frozen_imu": (np.abs(dP) < 1e-9).mean(1),
            "frozen_depth": (np.abs(dZ) < 1e-9).mean(1),
            "kin_resid": Rw[:, 1:].mean(1) - (Pw[:, -1] - Pw[:, 0]) / T,
            "res_pitch": np.sqrt((sw(res[:, 0]) ** 2).mean(1)),
            "res_rate": np.sqrt((sw(res[:, 1]) ** 2).mean(1)),
            "res_depth": np.sqrt((sw(res[:, 2]) ** 2).mean(1)),
            # signed means (noise averages out, a systematic command/response mismatch does not)
            "res_pitch_mean": np.abs(sw(res[:, 0]).mean(1)), "res_rate_mean": np.abs(sw(res[:, 1]).mean(1)),
            "elev_std": Ew.std(1), "running_frac": Fw.mean(1),
        })[FEATURE_NAMES]
        end = np.arange(window - 1, len(g))[::stride]
        m = pd.DataFrame({"run_id": rid, "end_row": idx[end], "t_end": g["elapsed_s"].to_numpy()[end]})
        if has_label:
            lab = g[C.FAULT_COLUMN].to_numpy()
            lw = sw(lab)
            frac = (lw > 0).mean(1)
            kind = np.where(frac >= 0.5, np.round(lw.mean(1) / np.maximum(frac, 1e-9)).astype(int), 0)
            m["label"] = kind
        feats.append(f)
        metas.append(m)
    return pd.concat(feats, ignore_index=True), pd.concat(metas, ignore_index=True)


# --------------------------------------------------------------------------- detector
class FaultDetector:
    def __init__(self, surrogate: SurrogateDynamics, window: int = 10, max_fpr: float = 0.002, persistence: int = 3, act_quantile: float = 0.998,
                 random_state: int = 0):
        self.sur, self.window, self.max_fpr, self.persistence = surrogate, window, max_fpr, persistence
        self.act_quantile = act_quantile
        self.scaler = StandardScaler()
        self.iforest = IsolationForest(n_estimators=300, contamination="auto", random_state=random_state)
        self.rules: Dict[str, float] = {}
        self.if_threshold = np.inf

    # ---- training: NOMINAL data only
    def fit(self, nominal_df: pd.DataFrame, val_df: Optional[pd.DataFrame] = None) -> "FaultDetector":
        F, _ = extract_window_features(nominal_df, self.sur, self.window)
        q = lambda c, p: float(np.quantile(F[c], p))
        self.rules = {                                  # scaled nominal 99.9 % quantiles = "never seen in healthy data"
            "depth_maxdiff": max(1.1 * q("depth_maxdiff", 0.999), 0.012),
            "kin_resid": max(1.5 * q("kin_resid", 0.999) if q("kin_resid", 0.999) > 0 else 0, 1.5 * abs(q("kin_resid", 0.001)), 1.0),
            "res_rate": 1.5 * q("res_rate", 0.999),
            "res_pitch": 1.5 * q("res_pitch", 0.999),
            "res_rate_mean": 1.0 * q("res_rate_mean", self.act_quantile),
            "res_pitch_mean": 1.0 * q("res_pitch_mean", self.act_quantile),
            "frozen": 0.8,
        }
        Xs = self.scaler.fit_transform(F)
        self.iforest.fit(Xs)
        self.if_threshold = float(np.quantile(-self.iforest.score_samples(Xs), 1 - self.max_fpr))
        if val_df is not None:                           # tune threshold on validation windows with faults
            self._tune_threshold(val_df)
        return self

    def _scores(self, F: pd.DataFrame) -> np.ndarray:
        return -self.iforest.score_samples(self.scaler.transform(F))

    def _tune_threshold(self, val_df: pd.DataFrame) -> None:
        F, M = extract_window_features(val_df, self.sur, self.window)
        s, y = self._scores(F), (M["label"].to_numpy() > 0)
        nominal_scores = s[~y]
        floor = float(np.quantile(nominal_scores, 1 - self.max_fpr)) if len(nominal_scores) else self.if_threshold
        best_f1, best_thr = -1.0, floor
        for thr in np.unique(np.quantile(s, np.linspace(0.5, 0.999, 200))):
            if thr < floor:
                continue
            pred = s > thr
            tp, fp, fn = (pred & y).sum(), (pred & ~y).sum(), (~pred & y).sum()
            f1 = 2 * tp / max(1, 2 * tp + fp + fn)
            if f1 > best_f1:
                best_f1, best_thr = f1, float(thr)
        self.if_threshold = best_thr

    # ---- inference
    def classify(self, F: pd.DataFrame) -> pd.DataFrame:
        r = self.rules
        s = self._scores(F)
        z_frozen = np.maximum(F["frozen_imu"], F["frozen_depth"]) / r["frozen"]
        z_spike = F["depth_maxdiff"] / r["depth_maxdiff"]
        z_kin = F["kin_resid"].abs() / r["kin_resid"]
        z_sensor = np.maximum.reduce([z_frozen.to_numpy(), z_spike.to_numpy(), z_kin.to_numpy()])
        z_act = np.maximum.reduce([(F["res_rate"] / r["res_rate"]).to_numpy(), (F["res_pitch"] / r["res_pitch"]).to_numpy(),
                                   (F["res_rate_mean"] / r["res_rate_mean"]).to_numpy(),
                                   (F["res_pitch_mean"] / r["res_pitch_mean"]).to_numpy()])
        active = F["running_frac"].to_numpy() > 0.5
        sensor_hit = (z_sensor >= 1.0)
        act_hit = (z_act >= 1.0) & active
        if_hit = (s > self.if_threshold) & active
        flag = np.zeros(len(F), dtype=int)
        anomalous = sensor_hit | act_hit | if_hit
        # type: whichever evidence is relatively stronger
        flag[anomalous] = np.where(z_sensor[anomalous] >= 1.0, 1, 2)   # hard sensor evidence wins; otherwise actuator/other
        return pd.DataFrame({"score": s, "z_sensor": z_sensor, "z_actuator": z_act, "flag": flag})

    def predict(self, df: pd.DataFrame, stride: int = 1) -> pd.DataFrame:
        F, M = extract_window_features(df, self.sur, self.window, stride)
        out = pd.concat([M.reset_index(drop=True), self.classify(F)], axis=1)
        if self.persistence > 1:      # alarm only if flagged in `persistence` consecutive windows (per run)
            hit = (out["flag"] > 0).astype(int)
            conf = hit.groupby(out["run_id"]).transform(lambda x: x.rolling(self.persistence, min_periods=self.persistence).min())
            out["flag"] = np.where(conf.fillna(0) > 0, out["flag"], 0)
        out["flag_name"] = out["flag"].map(dict(enumerate(C.FAULT_TYPES)))
        return out

    def save(self, path) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path) -> "FaultDetector":
        return joblib.load(path)


# --------------------------------------------------------------------------- evaluation
def evaluate_detector(det: FaultDetector, df: pd.DataFrame, stride: int = 1) -> Dict[str, float]:
    """Window-level precision/recall/F1 (any fault vs nominal), type accuracy, false alarms per hour of
    NOMINAL operation, and detection latency (fault start -> end of first flagged window)."""
    P = det.predict(df, stride)
    y = P["label"].to_numpy() > 0
    pred = P["flag"].to_numpy() > 0
    tp, fp, fn = int((pred & y).sum()), int((pred & ~y).sum()), int((~pred & y).sum())
    prec, rec = tp / max(1, tp + fp), tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-12, prec + rec)
    type_acc = float((P.loc[y & pred, "flag"] == P.loc[y & pred, "label"]).mean()) if (y & pred).any() else 0.0

    # false alarms per hour: only runs that contain no fault at all
    fault_runs = set(df.loc[df[C.FAULT_COLUMN] > 0, "run_id"])
    nom = P[~P["run_id"].isin(fault_runs)]
    dt = float(np.median(np.diff(df["elapsed_s"].to_numpy()[:50])))
    hours = len(nom) * stride * dt / 3600.0
    # count alarm EVENTS (consecutive alarm windows count once)
    events = 0
    for _, g in nom.groupby("run_id"):
        f = (g["flag"].to_numpy() > 0).astype(int)
        events += int(((np.diff(np.r_[0, f]) == 1)).sum())
    fa_per_hour = events / hours if hours > 0 else float("nan")

    lat = []
    for rid in fault_runs:
        d = df[df["run_id"] == rid]
        t0 = d.loc[d[C.FAULT_COLUMN] > 0, "elapsed_s"].min()
        g = P[(P["run_id"] == rid) & (P["t_end"] >= t0) & (P["flag"] > 0)]
        lat.append(float(g["t_end"].min() - t0) if len(g) else np.nan)
    lat = np.array(lat)
    return {
        "precision": prec, "recall": rec, "f1": f1, "type_accuracy_on_hits": type_acc,
        "false_alarms_per_hour_nominal": fa_per_hour,
        "faults_detected_frac": float(np.mean(~np.isnan(lat))) if len(lat) else float("nan"),
        "latency_median_s": float(np.nanmedian(lat)) if np.isfinite(lat).any() else float("nan"),
        "latency_p90_s": float(np.nanpercentile(lat, 90)) if np.isfinite(lat).any() else float("nan"),
        "n_windows": int(len(P)), "n_fault_runs": len(fault_runs),
    }
