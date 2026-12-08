# Fish-inspired AUV - AI/ML part

Four components, all runnable now (no real hardware needed) and ready to switch to real
Wokwi / tank logs the moment your teammates share them.

```
config.py                      <- ONE place for pins/limits/mission table. Edit this to match sketch.ino.
schemas/telemetry_schema.py    Component 1  TelemetrySample + validation
ingestion/serial_logger.py     Component 1  parse Serial Monitor text / record live from a port
ingestion/mock_generator.py    Component 1  synthetic telemetry (same columns as real logs)
ingestion/dataset.py           Component 1  load + run-level, order-preserving train/val/test split
sim/auv_sim.py                 baseline pitch/depth plant + firmware signal chain (98/2 filter, FSM, 98 % abort)
models/surrogate_dynamics.py   Component 2  Ridge / GBM one-step dynamics + recursive rollout
eval/rollout_metrics.py        Component 2  multi-step RMSE vs persistence baseline
tuning/optimize_gains.py       Component 3  differential-evolution gain search (+ configs/tuning_bounds.json)
anomaly/fault_injector.py      Component 4  gyro drift / freeze / ADC spikes / stalled elevator
anomaly/detector.py            Component 4  rules + IsolationForest, precision/recall/latency/false-alarms
scripts/run_pipeline.py        CLI for everything
firmware/telemetry_print.ino.txt  paste-in logging function for sketch.ino
tests/test_pipeline.py         pytest suite
```

## VS Code setup
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python -m pytest -q             # 16 tests should pass
```
Open the folder itself in VS Code (File > Open Folder) so imports resolve; `.vscode/settings.json` is included.

## Workflow
```bash
python -m scripts.run_pipeline generate --runs 120     # synthetic data -> data/raw
python -m scripts.run_pipeline surrogate               # Component 2 -> artifacts/surrogate.joblib
python -m scripts.run_pipeline tune --maxiter 25       # Component 3 -> artifacts/best_gains.json
python -m scripts.run_pipeline anomaly                 # Component 4 -> artifacts/fault_detector.joblib
python -m scripts.run_pipeline all                     # everything
```

### Using REAL Wokwi logs
1. Add `logTelemetry()` from `firmware/telemetry_print.ino.txt` to sketch.ino (ask your firmware teammate; it only prints).
2. Run the sim, copy the Serial Monitor text into `run1.txt`, then
   `python -m scripts.run_pipeline parse run1.txt --name run1`  -> `data/raw/run1.csv`
   (non-telemetry lines are ignored, corrupted lines are counted as `malformed`).
3. Or record live: `python -m scripts.run_pipeline live --port rfc2217://localhost:4000 --name run1`
   (needs `rfc2217ServerPort = 4000` in wokwi.toml of the Wokwi VS Code extension; for a real ESP32 use `COM5` etc.).
   If your sketch already prints `key=value` text (`depth=0.45 pitch=-3.2 ...`), the parser accepts it too.

## Results measured on the simulator (seeded, reproducible)
| Component | Result |
|---|---|
| 1 Parser | 100 % parse success, round-trip error < 1e-3, malformed/NaN/out-of-range lines rejected |
| 2 Surrogate (GBM, 5 s open-loop rollout, held-out runs) | pitch RMSE 0.91 deg vs 3.78 deg persistence; depth RMSE 0.023 m vs 0.114 m; beats persistence at every horizon step; all outputs finite |
| 3 Optimiser (held-out scenarios) | cost 3.03 -> 2.69, depth RMSE 0.28 -> 0.22 m, 0 aborts / hard violations; trade-off: more elevator saturation (11 %) |
| 4 Detector (40 held-out fault runs) | precision 0.86, recall 0.72, F1 0.79, type accuracy 0.99, 97 % of faults detected, median latency 1.6 s |

## Honest limitations (read before presenting)
* **All numbers above are on the Python simulator in `sim/auv_sim.py`, not on real hydrodynamics.** Its plant constants are
  placeholders. They prove the pipeline works; they do not prove the vehicle will behave this way. Re-train on tank data.
* Sign conventions are ASSUMED: pitch + = nose up, elevator angle > 90 = nose-up moment, depth + = deeper. Confirm with the team.
* The reference controller (outer depth->pitch P loop, inner pitch PD) is my assumption; sketch.ino may do something else.
  Align `ControllerGains`/`simulate()` with the real code before trusting tuned gains.
* Servo limits (`TAIL_*`, `ELEV_*`) and depth EMA alpha are assumed - set them in `config.py`.
* Detector: ~14 false alarms per hour of nominal operation, weak on stalled elevators (recall ~12 %: a stall is only visible when the
  command moves away from the stalled angle). Latency is 1-2 s because it uses a 2 s window - the "< 0.5 s" target is not met.
  Lower `act_quantile` for more stall sensitivity (more false alarms). It is advisory only; do NOT replace the deterministic >98 % abort.
* Gyro-drift windows are labelled as faulty only after the drift passes 25 % of its final value.
* Tuned gains are recommendations: review and test them in Wokwi/tank before flashing; never auto-flash.
* BMP180 is unwired in the PDF; when a real pressure sensor replaces the potentiometer, update `depth_noise_m` and `DEPTH_EMA_ALPHA`.

## Questions to settle with teammates
1. Exact `Serial.print` format (or adopt the `DATA,...` line). 2. Does sketch.ino have a pitch controller, and what are its signs/limits?
3. Will anyone build a hydrodynamic model or collect tank data? 4. How should an anomaly flag interact with ABORT?
