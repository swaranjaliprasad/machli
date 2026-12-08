"""
Offline controller-gain optimiser (Component 3).

Searches (kz, kp, kd, theta_max) with scipy's differential_evolution (global, bounded,
derivative-free, no extra dependency).  Never flashes anything: it only PRINTS / SAVES the
recommended constants for the firmware teammate to review and test.

backend="sim"        : evaluate candidates in sim/auv_sim.py (50 Hz, includes sensor model)  [default]
backend="surrogate"  : evaluate candidates by closed-loop rollout of the learned model
                       (use this once the model is trained on REAL tank logs and there is no simulator)
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from scipy.optimize import differential_evolution

import config as C
from sim.auv_sim import (ControllerGains, PlantParams, mission_metrics, random_mission, random_plant,
                         simulate)

BOUNDS_FILE = C.ROOT / "configs" / "tuning_bounds.json"


def load_bounds(path: Path = BOUNDS_FILE) -> dict:
    return json.loads(Path(path).read_text())


# --------------------------------------------------------------------------- scenarios
def make_scenarios(n: int, seed: int, include_nominal: bool = True) -> List[dict]:
    """Mission + plant + noise-seed triples. Train and held-out sets use DIFFERENT seeds."""
    rng = random.Random(seed)
    sc = []
    if include_nominal:
        sc.append(dict(mission=list(C.MISSION), plant=PlantParams(), seed=rng.randrange(10**9)))
    while len(sc) < n:
        sc.append(dict(mission=random_mission(rng, deep_prob=0.0), plant=random_plant(rng),
                       seed=rng.randrange(10**9)))
    return sc


# --------------------------------------------------------------------------- objective
def _cost(m: dict, w: dict, limit: float, target_max: float) -> float:
    overshoot = max(0.0, m["max_depth"] - (target_max + limit))
    return (w["depth_rmse"] * m["depth_rmse"] + w["pitch_rmse"] * m["pitch_rmse"]
            + w["sat_rate"] * m["sat_rate"] + w["effort"] * m["effort"]
            + w["abort_penalty"] * m["abort"] + w["overshoot_m"] * overshoot)


def evaluate_gains(gains: ControllerGains, scenarios: List[dict], bounds: Optional[dict] = None,
                   backend: str = "sim", surrogate=None) -> Dict[str, float]:
    bounds = bounds or load_bounds()
    w, lim = bounds["weights"], bounds["overshoot_limit_m"]
    costs, agg = [], []
    for s in scenarios:
        if backend == "sim":
            df = simulate(mission=s["mission"], gains=gains, plant=s["plant"], seed=s["seed"])
            m = mission_metrics(df)
        else:
            m = surrogate_closed_loop_metrics(surrogate, gains, s["mission"])
        tmax = max(x[5] for x in s["mission"])
        costs.append(_cost(m, w, lim, tmax))
        agg.append(m)
    out = {k: float(np.mean([a[k] for a in agg])) for k in agg[0]}
    out["cost"] = float(np.mean(costs))
    return out


def optimize(n_scenarios: int = 6, seed: int = 0, maxiter: int = 25, popsize: int = 10,
             backend: str = "sim", surrogate=None, workers: int = 1, verbose: bool = True) -> dict:
    bounds = load_bounds()
    keys = ["kz", "kp", "kd", "theta_max"]
    box = [tuple(bounds[k]) for k in keys]
    train_sc = make_scenarios(n_scenarios, seed=seed)

    def obj(v):
        return evaluate_gains(ControllerGains.from_vector(v), train_sc, bounds, backend, surrogate)["cost"]

    res = differential_evolution(obj, box, maxiter=maxiter, popsize=popsize, seed=seed, tol=1e-4,
                                 polish=False, workers=workers, updating="deferred" if workers != 1 else "immediate",
                                 disp=verbose)
    best = ControllerGains.from_vector(res.x)

    # held-out comparison (different seeds, never seen by the optimiser)
    held = make_scenarios(max(10, n_scenarios), seed=seed + 1000)
    base_m = evaluate_gains(ControllerGains(), held, bounds, "sim")
    best_m = evaluate_gains(best, held, bounds, "sim")
    report = dict(best_gains=dict(zip(keys, map(float, res.x))), baseline_gains=dict(zip(keys, ControllerGains().as_vector())),
                  train_cost=float(res.fun), heldout_baseline=base_m, heldout_best=best_m,
                  improved=bool(best_m["cost"] < base_m["cost"]),
                  hard_constraint_violations=int(round(best_m["abort"] * len(held))))
    if verbose:
        print(json.dumps(report, indent=2))
    return report


# --------------------------------------------------------------------------- surrogate backend
def surrogate_closed_loop_metrics(model, gains: ControllerGains, mission, dt: float = C.LOG_DT_S) -> dict:
    """Closed-loop rollout at the logging rate (5 Hz) using the learned dynamics.  Coarser than the
    50 Hz firmware loop, so use it for RANKING candidates, then confirm on the simulator / tank."""
    W = model.W
    sw = np.zeros((1, W, 3))                              # pitch, rate, depth  (rest, surface)
    acts = {k: np.zeros((1, W)) for k in ("elev_dev", "u_proxy", "running", "bias")}
    rows = []
    t, step_t, step = 0.0, 0.0, 0
    ramp_in = 6                                           # a few samples for the speed to build up
    while step < len(mission):
        _, dur, hz, amp, bias, target = mission[step]
        pitch, rate, depth = sw[0, -1]
        theta_des = float(np.clip(-gains.kz * (target - depth), -gains.theta_max, gains.theta_max))
        elev_cmd = float(np.clip(C.ELEV_CENTER_DEG + gains.kp * (theta_des - pitch) - gains.kd * rate,
                                 C.ELEV_MIN_DEG, C.ELEV_MAX_DEG))
        # shift action window and put the new action in the newest slot
        for k, v in (("elev_dev", elev_cmd - C.ELEV_CENTER_DEG), ("u_proxy", hz * amp),
                     ("running", 1.0), ("bias", bias)):
            acts[k] = np.concatenate([acts[k][:, 1:], [[v]]], axis=1)
        rows.append((step, t - step_t, target, depth, pitch, elev_cmd))
        nxt = model.step(sw, acts)
        sw = np.concatenate([sw[:, 1:, :], nxt[:, None, :]], axis=1)
        t += dt
        step_t += dt
        if step_t >= dur:
            step, step_t = step + 1, 0.0
    a = np.array(rows)
    steps, tin, tgt, dep, pit, elev = a.T
    mask = tin >= 4.0
    depth_rmse = float(np.sqrt(np.mean((dep[mask] - tgt[mask]) ** 2))) if mask.any() else 9.9
    sat = float(np.mean((elev <= C.ELEV_MIN_DEG + 1e-6) | (elev >= C.ELEV_MAX_DEG - 1e-6)))
    return dict(depth_rmse=depth_rmse, pitch_rmse=float(np.sqrt(np.mean(pit ** 2))), sat_rate=sat,
                effort=float(np.mean(np.abs(np.diff(elev)))), abort=float(dep.max() > C.ABORT_DEPTH_M),
                max_depth=float(dep.max()))
