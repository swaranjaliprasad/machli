"""
Serial-log ingestion (Component 1).

Two ways to get data in:
  1. Offline:  copy the Wokwi Serial Monitor text into a .txt file and call
               parse_log_file("run1.txt", run_id="run1")
  2. Live:     record_run("rfc2217://localhost:4000", "data/raw/run1.csv")   (Wokwi VS Code
               extension)  or  record_run("COM5", ...) for a real ESP32.

Accepted line formats (anything else, e.g. "Step 2 started", is ignored):

  A) CSV line (RECOMMENDED - see firmware/telemetry_print.ino.txt):
     DATA,<ms>,<state>,<step>,<depth_m>,<target_m>,<pitch_deg>,<pitch_rate_dps>,<tail_hz>,<tail_amp>,<bias>,<tail_cmd>,<elev_cmd>

  B) key=value line (order irrelevant, extra keys ignored, aliases allowed):
     t=12040 state=RUNNING step=2 depth=0.45 target=0.5 pitch=-3.2 rate=0.4 hz=2.0 amp=30 bias=0 tail=95.1 elev=88.2
"""
from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import pandas as pd

import config as C
from schemas.telemetry_schema import TelemetrySample, validate_dataframe

# ------------------------------------------------------------------ parsing
_KV = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*[=:]\s*(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?|[A-Za-z_]+)")

_ALIASES = {
    "timestamp_ms": ["t", "t_ms", "ms", "time", "timestamp", "timestamp_ms", "millis"],
    "state": ["state", "st"],
    "mission_step": ["step", "mission_step", "phase", "s"],
    "depth_m": ["depth", "depth_m", "d", "z"],
    "target_depth_m": ["target", "target_depth", "target_depth_m", "tgt", "zt"],
    "pitch_deg": ["pitch", "pitch_deg", "p", "theta"],
    "pitch_rate_dps": ["rate", "pitch_rate", "pitchrate", "pitch_rate_dps", "q", "gyro"],
    "tail_hz": ["hz", "f", "tail_hz", "freq"],
    "tail_amp_deg": ["amp", "a", "tail_amp", "tail_amp_deg", "amplitude"],
    "turn_bias_deg": ["bias", "turn_bias", "turn_bias_deg"],
    "tail_cmd_deg": ["tail", "tail_cmd", "tail_cmd_deg", "tail_angle"],
    "elev_cmd_deg": ["elev", "elev_cmd", "elev_cmd_deg", "elevator", "elev_angle"],
}
_ALIAS_LOOKUP = {a.lower(): field for field, al in _ALIASES.items() for a in al}

_CSV_ORDER = [
    "timestamp_ms", "state", "mission_step", "depth_m", "target_depth_m", "pitch_deg",
    "pitch_rate_dps", "tail_hz", "tail_amp_deg", "turn_bias_deg", "tail_cmd_deg", "elev_cmd_deg",
]


class ParseError(ValueError):
    pass


def _build_sample(run_id: str, values: Dict[str, str]) -> TelemetrySample:
    missing = [f for f in _CSV_ORDER if f not in values]
    if missing:
        raise ParseError(f"missing fields {missing}")
    state = values["state"].strip().upper()
    try:
        s = TelemetrySample(
            run_id=run_id,
            timestamp_ms=int(float(values["timestamp_ms"])),
            mission_step=int(float(values["mission_step"])),
            state=state,
            depth_m=float(values["depth_m"]),
            target_depth_m=float(values["target_depth_m"]),
            pitch_deg=float(values["pitch_deg"]),
            pitch_rate_dps=float(values["pitch_rate_dps"]),
            tail_hz=float(values["tail_hz"]),
            tail_amp_deg=float(values["tail_amp_deg"]),
            turn_bias_deg=float(values["turn_bias_deg"]),
            tail_cmd_deg=float(values["tail_cmd_deg"]),
            elev_cmd_deg=float(values["elev_cmd_deg"]),
        )
    except (TypeError, ValueError) as e:
        raise ParseError(str(e)) from e
    errs = s.validate()
    if errs:
        raise ParseError("; ".join(errs))
    return s


def parse_serial_line(line: str, run_id: str = "run0") -> Optional[TelemetrySample]:
    """
    Parse one serial line.
      * returns a TelemetrySample for a valid telemetry line,
      * returns None for non-telemetry lines (banner text, step-start messages),
      * raises ParseError for a line that LOOKS like telemetry but is malformed/corrupted.
    """
    line = line.strip()
    if not line:
        return None

    # --- format A: DATA,csv
    if line.upper().startswith("DATA,"):
        parts = [p.strip() for p in line.split(",")[1:]]
        if len(parts) != len(_CSV_ORDER):
            raise ParseError(f"expected {len(_CSV_ORDER)} CSV fields, got {len(parts)}")
        return _build_sample(run_id, dict(zip(_CSV_ORDER, parts)))

    # --- format B: key=value
    pairs = _KV.findall(line)
    values: Dict[str, str] = {}
    for k, v in pairs:
        field = _ALIAS_LOOKUP.get(k.lower())
        if field and field not in values:
            values[field] = v
    # need at least state + depth + pitch to even consider this a telemetry line
    if {"state", "depth_m", "pitch_deg"}.issubset(values):
        return _build_sample(run_id, values)
    return None


def parse_lines(lines: Iterable[str], run_id: str = "run0") -> Tuple[pd.DataFrame, Dict[str, int]]:
    stats = {"lines": 0, "parsed": 0, "ignored": 0, "malformed": 0}
    rows = []
    for ln in lines:
        stats["lines"] += 1
        try:
            s = parse_serial_line(ln, run_id)
        except ParseError:
            stats["malformed"] += 1
            continue
        if s is None:
            stats["ignored"] += 1
        else:
            rows.append(s.to_row())
            stats["parsed"] += 1
    df = pd.DataFrame(rows, columns=C.TELEMETRY_COLUMNS)
    return df, stats


def parse_log_file(path: str | Path, run_id: Optional[str] = None) -> Tuple[pd.DataFrame, Dict[str, int]]:
    path = Path(path)
    run_id = run_id or path.stem
    with open(path, "r", errors="replace") as f:
        df, stats = parse_lines(f, run_id)
    errs = validate_dataframe(df) if len(df) else ["no telemetry rows parsed"]
    if errs:
        print(f"[serial_logger] WARNING {path.name}: {errs}")
    return df, stats


# ------------------------------------------------------------------ live capture
def record_run(port: str, out_csv: str | Path, duration_s: float = C.WAIT_S + C.MISSION_DURATION_S + 5,
               run_id: Optional[str] = None, baud: int = C.SERIAL_BAUD) -> pd.DataFrame:
    """
    Record telemetry from a serial port for `duration_s` seconds and save a CSV.
    `port` can be "COM5", "/dev/ttyUSB0" or a URL such as "rfc2217://localhost:4000"
    (Wokwi VS Code extension: set  rfc2217ServerPort = 4000  in wokwi.toml).
    """
    import serial  # imported lazily so the rest of the package works without pyserial

    out_csv = Path(out_csv)
    run_id = run_id or out_csv.stem
    ser = serial.serial_for_url(port, baudrate=baud, timeout=1)
    t_end = time.time() + duration_s
    raw = []
    try:
        while time.time() < t_end:
            line = ser.readline().decode(errors="replace")
            if line:
                raw.append(line)
    finally:
        ser.close()
    (out_csv.with_suffix(".txt")).write_text("".join(raw))   # keep the raw text too
    df, stats = parse_lines(raw, run_id)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"[serial_logger] {stats} -> {out_csv}")
    return df
