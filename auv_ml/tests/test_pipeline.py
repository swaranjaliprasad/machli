"""Run with:  python -m pytest -q     (from the project root)"""
import math
import random

import numpy as np
import pandas as pd
import pytest

import config as C
from anomaly.fault_injector import inject_adc_spikes, inject_gyro_drift, inject_sensor_freeze, make_fault_dataset
from ingestion.dataset import split_runs
from ingestion.mock_generator import dataframe_to_serial_text, generate_runs
from ingestion.serial_logger import ParseError, parse_lines, parse_serial_line
from models.surrogate_dynamics import SurrogateDynamics, build_supervised, to_arrays
from schemas.telemetry_schema import validate_dataframe
from sim.auv_sim import ControllerGains, Fault, mission_metrics, simulate


# ---------------------------------------------------------------- Component 1
def test_parser_roundtrip_zero_error():
    df = simulate(run_id="a")
    parsed, stats = parse_lines(dataframe_to_serial_text(df).splitlines(), "a")
    assert stats["malformed"] == 0 and stats["parsed"] == len(df)
    assert np.abs(parsed["depth_m"] - df["depth_m"]).max() < 1e-3
    assert np.abs(parsed["pitch_deg"] - df["pitch_deg"]).max() < 1e-3
    assert validate_dataframe(parsed) == []


def test_parser_key_value_format():
    s = parse_serial_line("t=12040 state=RUNNING step=2 depth=0.45 target=0.5 pitch=-3.2 rate=0.4 "
                          "hz=2.0 amp=30 bias=0 tail=95.1 elev=88.2", "r")
    assert s.state == "RUNNING" and s.mission_step == 2 and math.isclose(s.depth_m, 0.45)


@pytest.mark.parametrize("bad", [
    "DATA,1000,RUNNING,1,0.3,0.5,1.0,0.1,2,30,0,90",              # too few fields
    "DATA,1000,FLYING,1,0.3,0.5,1.0,0.1,2,30,0,90,90",            # unknown state
    "DATA,1000,RUNNING,1,nan,0.5,1.0,0.1,2,30,0,90,90",           # NaN
    "DATA,1000,RUNNING,1,9.9,0.5,1.0,0.1,2,30,0,90,90",           # depth out of range
])
def test_parser_rejects_malformed(bad):
    with pytest.raises(ParseError):
        parse_serial_line(bad)


def test_parser_ignores_non_telemetry():
    assert parse_serial_line("Step 2 started: Gentle turn") is None
    assert parse_serial_line("") is None


def test_abort_transition_present():
    mission = [("w", 5, 1.5, 25, 0, 0.0), ("deep", 40, 2.0, 30, 0, 1.9)] + list(C.MISSION[2:])
    df = simulate(mission=mission, gains=ControllerGains(80, 3, 1, 20))
    assert "ABORT" in set(df["state"]) and df["state"].iloc[-1] == "DONE"
    assert df.loc[df.state == "ABORT", "depth_m"].iloc[0] > C.ABORT_DEPTH_M - 0.05


def test_nominal_mission_state_order():
    df = simulate()
    order = list(dict.fromkeys(df["state"]))
    assert order == ["WAITING", "RUNNING", "DONE"]
    assert abs(df.loc[df.state == "RUNNING", "elapsed_s"].min() - C.WAIT_S) < 0.3
    assert (df["elev_cmd_deg"].between(C.ELEV_MIN_DEG, C.ELEV_MAX_DEG)).all()


def test_split_is_run_level_and_ordered():
    df = generate_runs(20, seed=1)
    tr, va, te = split_runs(df)
    ids = lambda d: set(d.run_id)
    assert not (ids(tr) & ids(va)) and not (ids(tr) & ids(te)) and not (ids(va) & ids(te))
    assert max(ids(tr)) < min(ids(va)) < min(ids(te))


def test_windows_never_cross_runs():
    df = generate_runs(5, seed=2)
    arr = to_arrays(df)
    X, Y, t = build_supervised(arr, 4)
    assert (arr.run_start[t] <= t - 3).all() and (arr.run_end[t] >= t + 1).all()
    assert np.isfinite(X).all() and np.isfinite(Y).all()


# ---------------------------------------------------------------- Component 2
def test_surrogate_beats_persistence():
    from eval.rollout_metrics import compute_rmse_horizon, summarize
    df = generate_runs(70, seed=5)
    tr, _, te = split_runs(df)
    m = SurrogateDynamics("ridge").fit(tr)
    r = compute_rmse_horizon(m, te, horizon=15)
    s = summarize(r)
    assert s["all_finite"]
    assert s["pitch_beats_persistence_frac_of_horizon"] == 1.0
    assert s["depth_beats_persistence_frac_of_horizon"] == 1.0


# ---------------------------------------------------------------- Component 3
def test_optimizer_improves_and_respects_bounds():
    from tuning.optimize_gains import load_bounds, optimize
    rep = optimize(n_scenarios=3, maxiter=3, popsize=6, verbose=False)
    b = load_bounds()
    for k, v in rep["best_gains"].items():
        assert b[k][0] <= v <= b[k][1]
    assert rep["improved"] and rep["hard_constraint_violations"] == 0


# ---------------------------------------------------------------- Component 4
def test_log_level_injectors_label_and_change_signal():
    df = simulate()
    for fn, kw in [(inject_gyro_drift, dict(final_bias_dps=6)), (inject_sensor_freeze, {}),
                   (inject_adc_spikes, dict(prob=0.5))]:
        out = fn(df, 20.0, 30.0, **kw)
        m = (out.elapsed_s >= 20) & (out.elapsed_s < 30)
        assert (out.loc[m, C.FAULT_COLUMN] == 1).all() and (out.loc[~m, C.FAULT_COLUMN] == 0).all()
        assert not np.allclose(out[["pitch_deg", "pitch_rate_dps", "depth_m"]], df[["pitch_deg", "pitch_rate_dps", "depth_m"]])


def test_elev_stall_labelled_as_actuator():
    df = simulate(faults=[Fault("elev_stall", 20, 30)])
    assert set(df.loc[df.fault_label > 0, "fault_label"]) == {2}


def test_detector_quality():
    from anomaly.detector import FaultDetector, evaluate_detector
    sur = SurrogateDynamics("ridge").fit(generate_runs(60, seed=11))
    det = FaultDetector(sur).fit(make_fault_dataset(30, 0, seed=1, id_prefix="n"),
                                 make_fault_dataset(8, 16, seed=2, id_prefix="v"))
    rep = evaluate_detector(det, make_fault_dataset(10, 24, seed=3, id_prefix="t"))
    assert rep["precision"] > 0.6 and rep["recall"] > 0.4
    assert rep["faults_detected_frac"] > 0.6
