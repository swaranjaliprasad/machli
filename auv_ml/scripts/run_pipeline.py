"""
One entry point for the whole ML workflow.   Run from the project root:

  python -m scripts.run_pipeline generate  --runs 120          # synthetic telemetry -> data/raw/*.csv
  python -m scripts.run_pipeline parse     path/to/serial_log.txt   # Wokwi Serial Monitor text -> data/raw/<name>.csv
  python -m scripts.run_pipeline surrogate                     # train + evaluate Component 2
  python -m scripts.run_pipeline tune      --maxiter 25        # Component 3 (saves artifacts/best_gains.json)
  python -m scripts.run_pipeline anomaly                       # Component 4 (train + evaluate detector)
  python -m scripts.run_pipeline all
  python -m scripts.run_pipeline live --port rfc2217://localhost:4000 --name run1   # record from Wokwi / ESP32
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

import config as C
from ingestion.dataset import load_runs, split_runs
from ingestion.mock_generator import generate_runs
from ingestion.serial_logger import parse_log_file, record_run


def cmd_generate(a):
    C.DATA_RAW.mkdir(parents=True, exist_ok=True)
    for f in C.DATA_RAW.glob("sim*.csv"):
        f.unlink()
    df = generate_runs(a.runs, seed=a.seed, out_dir=C.DATA_RAW)
    print(f"generated {df.run_id.nunique()} runs, {len(df)} rows -> {C.DATA_RAW}")


def cmd_parse(a):
    df, stats = parse_log_file(a.file, run_id=a.name)
    out = C.DATA_RAW / f"{a.name or Path(a.file).stem}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(stats, "->", out)


def cmd_live(a):
    record_run(a.port, C.DATA_RAW / f"{a.name}.csv", duration_s=a.seconds)


def cmd_surrogate(a):
    from eval.rollout_metrics import compute_rmse_horizon, summarize
    from models.surrogate_dynamics import SurrogateDynamics
    df = load_runs()
    tr, va, te = split_runs(df)
    print(f"runs: train={tr.run_id.nunique()} val={va.run_id.nunique()} test={te.run_id.nunique()}")
    best, best_score = None, 1e9
    for kind in ("ridge", "gbm"):
        m = SurrogateDynamics(kind).fit(tr)
        score = summarize(compute_rmse_horizon(m, va, horizon=25))["depth_rmse_model_mean"]
        print(f"[{kind}] validation mean depth RMSE over 5 s horizon = {score:.4f} m")
        if score < best_score:
            best, best_score = m, score
    print("selected:", best.kind)
    print("one-step test metrics:", json.dumps(best.one_step_metrics(te), indent=1))
    res = compute_rmse_horizon(best, te, horizon=25)
    print(res.iloc[[0, 4, 9, 14, 24]].round(4).to_string(index=False))
    print(json.dumps(summarize(res), indent=1, default=float))
    best.save(C.ARTIFACTS / "surrogate.joblib")
    res.to_csv(C.ARTIFACTS / "surrogate_rollout_metrics.csv", index=False)


def cmd_tune(a):
    from tuning.optimize_gains import optimize
    rep = optimize(n_scenarios=a.scenarios, maxiter=a.maxiter, popsize=a.popsize, seed=a.seed)
    C.ARTIFACTS.mkdir(exist_ok=True)
    (C.ARTIFACTS / "best_gains.json").write_text(json.dumps(rep, indent=2))
    g = rep["best_gains"]
    print("\nRECOMMENDED CONSTANTS (review with firmware teammate before flashing):")
    print(f"  kz={g['kz']:.2f}  kp={g['kp']:.2f}  kd={g['kd']:.2f}  theta_max={g['theta_max']:.1f}")


def cmd_anomaly(a):
    from anomaly.detector import FaultDetector, evaluate_detector
    from anomaly.fault_injector import make_fault_dataset
    from models.surrogate_dynamics import SurrogateDynamics
    sp = C.ARTIFACTS / "surrogate.joblib"
    sur = SurrogateDynamics.load(sp) if sp.exists() else SurrogateDynamics("ridge").fit(generate_runs(100, seed=11))
    nom = make_fault_dataset(40, 0, seed=1, id_prefix="n")
    val = make_fault_dataset(10, 16, seed=2, id_prefix="v")
    test = make_fault_dataset(20, 40, seed=3, id_prefix="t")
    det = FaultDetector(sur).fit(nom, val)
    rep = evaluate_detector(det, test)
    print(json.dumps(rep, indent=2))
    C.ARTIFACTS.mkdir(exist_ok=True)
    det.save(C.ARTIFACTS / "fault_detector.joblib")
    (C.ARTIFACTS / "fault_detector_report.json").write_text(json.dumps(rep, indent=2))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("generate"); s.add_argument("--runs", type=int, default=120); s.add_argument("--seed", type=int, default=0); s.set_defaults(f=cmd_generate)
    s = sub.add_parser("parse"); s.add_argument("file"); s.add_argument("--name", default=None); s.set_defaults(f=cmd_parse)
    s = sub.add_parser("live"); s.add_argument("--port", required=True); s.add_argument("--name", default="live_run"); s.add_argument("--seconds", type=float, default=75); s.set_defaults(f=cmd_live)
    s = sub.add_parser("surrogate"); s.set_defaults(f=cmd_surrogate)
    s = sub.add_parser("tune"); s.add_argument("--scenarios", type=int, default=6); s.add_argument("--maxiter", type=int, default=25); s.add_argument("--popsize", type=int, default=10); s.add_argument("--seed", type=int, default=0); s.set_defaults(f=cmd_tune)
    s = sub.add_parser("anomaly"); s.set_defaults(f=cmd_anomaly)
    s = sub.add_parser("all"); s.set_defaults(f=lambda a: [cmd_generate(argparse.Namespace(runs=120, seed=0)), cmd_surrogate(a),
                                                          cmd_tune(argparse.Namespace(scenarios=6, maxiter=20, popsize=10, seed=0)), cmd_anomaly(a)])
    a = ap.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
