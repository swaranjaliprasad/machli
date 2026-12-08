"""
Single source of truth for every constant shared between the firmware (sketch.ino)
and the ML code.  If a value here differs from sketch.ino, CHANGE THIS FILE, not
the ML code.

Values marked [FROM PDF] come straight from the project presentation.
Values marked [ASSUMED] are not in the PDF: confirm them with the firmware /
mechanical teammates and edit here.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
ARTIFACTS = ROOT / "artifacts"

# ----------------------------------------------------------------- timing
LOOP_DT_S = 0.020          # [FROM PDF] 20 ms loop, ~50 Hz
DEPTH_DT_S = 0.100         # [FROM PDF] depth update ~10 Hz
LOG_DT_S = 0.200           # [FROM PDF] serial log ~5 Hz
SERIAL_BAUD = 115200       # [FROM PDF]

# ----------------------------------------------------------------- mission
WAIT_S = 5.0               # [FROM PDF] startup wait
MAX_DEPTH_M = 1.5          # [FROM PDF] potentiometer full scale
ABORT_FRACTION = 0.98      # [FROM PDF] abort when depth > 98 % of 1.5 m
ABORT_DEPTH_M = ABORT_FRACTION * MAX_DEPTH_M   # 1.47 m
ADC_MAX = 4095             # [FROM PDF]

# (name, duration_s, tail_hz, amplitude_deg, turn_bias_deg, target_depth_m)  [FROM PDF, slide 9]
MISSION = [
    ("Warm-up",         8.0, 1.5, 25.0, 0.0, 0.0),
    ("Dive / cruise",  15.0, 2.0, 30.0, 0.0, 0.5),
    ("Gentle turn",    10.0, 2.0, 30.0, 8.0, 0.5),
    ("Straight cruise",15.0, 2.0, 30.0, 0.0, 0.5),
    ("Return",         10.0, 1.5, 25.0, 0.0, 0.0),
]
MISSION_DURATION_S = sum(m[1] for m in MISSION)    # 58 s

STATES = ["WAITING", "RUNNING", "ABORT", "DONE"]   # [FROM PDF]
STATE_TO_ID = {s: i for i, s in enumerate(STATES)}

# ----------------------------------------------------------------- actuators
TAIL_CENTER_DEG = 90.0     # [FROM PDF] theta_0
TAIL_MIN_DEG = 45.0        # [ASSUMED] check writeTail() clamp in sketch.ino
TAIL_MAX_DEG = 135.0       # [ASSUMED]
ELEV_CENTER_DEG = 90.0     # [ASSUMED] neutral elevator angle
ELEV_MIN_DEG = 55.0        # [ASSUMED] check writeElev() clamp in sketch.ino
ELEV_MAX_DEG = 125.0       # [ASSUMED]

# ----------------------------------------------------------------- estimator (slide 8)
COMP_FILTER_GYRO_WEIGHT = 0.98   # [FROM PDF]
COMP_FILTER_ACC_WEIGHT = 0.02    # [FROM PDF]
DEPTH_EMA_ALPHA = 0.2            # [ASSUMED] smoothing factor used in updateDepth()

# ----------------------------------------------------------------- telemetry schema
TELEMETRY_COLUMNS = [
    "run_id", "timestamp_ms", "elapsed_s", "mission_step", "state",
    "depth_m", "target_depth_m", "pitch_deg", "pitch_rate_dps",
    "tail_hz", "tail_amp_deg", "turn_bias_deg", "tail_cmd_deg", "elev_cmd_deg",
]
# Extra column present only in simulated / injected datasets (0 = nominal).
FAULT_COLUMN = "fault_label"
FAULT_TYPES = ["NOMINAL", "SENSOR_ANOMALY", "ACTUATOR_MISMATCH"]
