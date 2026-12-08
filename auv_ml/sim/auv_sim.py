"""
Baseline 2-D longitudinal (pitch + depth) simulation of the fish-inspired AUV.

WHY THIS EXISTS
  In Wokwi the potentiometer fakes depth and elevator commands change nothing, so there is
  no "plant" to learn from or tune against.  This module is a small, transparent physical
  model that closes the loop:   tail -> forward speed u,   elevator x u^2 -> pitch moment,
  pitch x u -> depth change.   It also re-implements the firmware's signal chain
  (98/2 complementary filter, depth EMA, mission FSM, 98 % depth abort) so the logs it
  produces have the same columns as the real serial telemetry.

  IT IS A *PROTOTYPING* MODEL, NOT A VALIDATED HYDRODYNAMIC MODEL.  Plant constants in
  PlantParams are plausible placeholders for a ~0.3 m/s robotic fish.  Replace them with
  values identified from tank data / the mechanical team when available.

CONVENTIONS (confirm with the team - see README):
  * pitch  > 0  : nose UP        * depth > 0 : deeper (metres below surface)
  * elevator angle > ELEV_CENTER_DEG  ->  nose-UP moment
  * therefore to go deeper the controller commands a NEGATIVE pitch (nose down).
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

import config as C

Mission = Sequence[Tuple[str, float, float, float, float, float]]


# --------------------------------------------------------------------- parameter blocks
@dataclass
class ControllerGains:
    """Reference pitch/depth controller (outer depth->pitch P loop, inner pitch PD loop).
    This is the thing Component 3 tunes. Align it with whatever sketch.ino really does."""
    kz: float = 40.0          # deg of commanded pitch per metre of depth error
    kp: float = 2.0           # deg of elevator per deg of pitch error
    kd: float = 0.8           # deg of elevator per deg/s of pitch rate
    theta_max: float = 12.0   # |commanded pitch| limit, deg

    def as_vector(self) -> List[float]:
        return [self.kz, self.kp, self.kd, self.theta_max]

    @staticmethod
    def from_vector(v: Sequence[float]) -> "ControllerGains":
        return ControllerGains(float(v[0]), float(v[1]), float(v[2]), float(v[3]))


@dataclass
class PlantParams:
    k_u: float = 0.005        # m/s per (Hz * deg) of tail effort
    tau_u: float = 1.0        # s, forward-speed lag
    k_r: float = 4.0          # 1/s^2, hydrostatic pitch restoring (CG below CB)
    c_q: float = 2.4          # 1/s, pitch damping
    k_e: float = 22.2         # deg/s^2 per (m/s)^2 per deg of elevator
    tail_coupling: float = 0.8   # deg/s^2, tail-beat induced pitch disturbance (at A = 30 deg)
    trim_moment: float = 0.0     # deg/s^2, constant trim error
    vert_drift: float = 0.0      # m/s, net buoyancy drift (+ = sinking)
    servo_rate_dps: float = 240.0
    # sensor noise
    acc_noise_deg: float = 1.5
    gyro_noise_dps: float = 0.4
    gyro_bias_dps: float = 0.0        # residual bias AFTER setup() calibration
    depth_noise_m: float = 0.004


@dataclass
class Fault:
    """kind: gyro_drift | sensor_freeze | adc_spike | elev_stall
    t_start / t_end in seconds of simulation time (incl. the 5 s wait).
    magnitude: gyro_drift -> final bias (deg/s); adc_spike -> spike size (m); others unused.
    channel (sensor_freeze only): 'imu' or 'depth'."""
    kind: str
    t_start: float
    t_end: float
    magnitude: float = 0.0
    channel: str = "imu"

    @property
    def label(self) -> int:
        return 2 if self.kind == "elev_stall" else 1

    def active(self, t: float) -> bool:
        return self.t_start <= t < self.t_end


# --------------------------------------------------------------------- helpers
def _clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


def random_mission(rng: random.Random, deep_prob: float = 0.0) -> List[tuple]:
    """Randomised mission with the same 5-phase structure as the real table."""
    scale = rng.uniform(0.8, 1.25)
    deep = rng.uniform(0.3, 1.1)
    if rng.random() < deep_prob:       # edge case: target beyond the abort threshold
        deep = rng.uniform(1.55, 1.9)
    bias = rng.choice([0.0, 5.0, -8.0, 8.0, 12.0])
    hz_c, amp_c = rng.uniform(1.6, 2.6), rng.uniform(24.0, 36.0)
    hz_w, amp_w = rng.uniform(1.0, 1.8), rng.uniform(18.0, 28.0)
    return [
        ("Warm-up", 8.0 * scale, hz_w, amp_w, 0.0, 0.0),
        ("Dive / cruise", 15.0 * scale, hz_c, amp_c, 0.0, deep),
        ("Gentle turn", 10.0 * scale, hz_c, amp_c, bias, deep),
        ("Straight cruise", 15.0 * scale, hz_c, amp_c, 0.0, deep),
        ("Return", 10.0 * scale, hz_w, amp_w, 0.0, 0.0),
    ]


def random_plant(rng: random.Random, spread: float = 0.15) -> PlantParams:
    """Plant with randomised parameters (domain randomisation / robustness testing)."""
    p = PlantParams()
    f = lambda: rng.uniform(1 - spread, 1 + spread)
    p.k_u *= f(); p.k_r *= f(); p.c_q *= f(); p.k_e *= f(); p.tau_u *= f()
    p.trim_moment = rng.uniform(-0.3, 0.3)
    p.vert_drift = rng.uniform(-0.004, 0.004)
    p.gyro_bias_dps = rng.uniform(-0.15, 0.15)
    return p


# --------------------------------------------------------------------- main simulator
def simulate(
    mission: Optional[Mission] = None,
    gains: Optional[ControllerGains] = None,
    plant: Optional[PlantParams] = None,
    seed: int = 0,
    faults: Optional[List[Fault]] = None,
    dither_std_deg: float = 0.0,
    log_dt: float = C.LOG_DT_S,
    run_id: str = "sim",
    tail_after_done_s: float = 3.0,
    max_abort_s: float = 30.0,
) -> pd.DataFrame:
    """Run one mission and return telemetry (config.TELEMETRY_COLUMNS + fault_label + gt_* truth)."""
    mission = list(mission or C.MISSION)
    gains = gains or ControllerGains()
    plant = plant or PlantParams()
    faults = faults or []
    rng = random.Random(seed)
    gauss = rng.gauss

    dt = C.LOOP_DT_S
    log_every = max(1, int(round(log_dt / dt)))
    depth_every = max(1, int(round(C.DEPTH_DT_S / dt)))

    # ---- true plant state
    z = 0.0         # depth, m
    th = 0.0        # pitch, deg
    q = 0.0         # pitch rate, deg/s
    u = 0.0         # forward speed, m/s
    elev_phys = C.ELEV_CENTER_DEG
    # ---- estimator state (mirrors firmware)
    pitch_est = 0.0
    depth_f = 0.0
    gyro_bias_cal = 0.0   # setup() calibration removes the static bias; we keep `gyro_bias_dps` as residual
    # ---- command state
    state = "WAITING"
    step = -1
    step_t = 0.0
    phase = 0.0
    abort_t = 0.0
    done_t = 0.0
    dither = 0.0
    tail_cmd, elev_cmd = C.TAIL_CENTER_DEG, C.ELEV_CENTER_DEG
    hz = amp = bias = 0.0
    target = 0.0
    # ---- fault memory
    frozen = {}
    elev_stall_val = None
    meas_pitch_prev, meas_rate_prev = 0.0, 0.0

    rows = []
    t = 0.0
    k = 0
    max_t = C.WAIT_S + sum(m[1] for m in mission) + max_abort_s + tail_after_done_s + 5
    while t < max_t:
        # ---------------- mission FSM ----------------
        if state == "WAITING" and t >= C.WAIT_S:
            state, step, step_t = "RUNNING", 0, 0.0
        elif state == "RUNNING":
            step_t += dt
            if step_t >= mission[step][1]:
                step += 1
                step_t = 0.0
                if step >= len(mission):
                    state, step = "DONE", -1
            if state == "RUNNING" and depth_f > C.ABORT_DEPTH_M:
                state, step = "ABORT", -1
        elif state == "ABORT":
            abort_t += dt
            if depth_f < 0.10 or abort_t > max_abort_s:
                state = "DONE"
        if state == "DONE":
            done_t += dt
            if done_t > tail_after_done_s:
                break

        # ---------------- setpoints ----------------
        if state == "RUNNING":
            _, _, hz, amp, bias, target = mission[step]
        elif state == "ABORT":
            hz, amp, bias, target = 1.5, 25.0, 0.0, 0.0
        else:
            hz = amp = bias = 0.0
            target = 0.0

        # ---------------- measurements (sensor model + faults) ----------------
        active = [f for f in faults if f.active(t)]
        gyro_bias = plant.gyro_bias_dps
        for f in active:
            if f.kind == "gyro_drift":
                gyro_bias += f.magnitude * (t - f.t_start) / max(1e-6, f.t_end - f.t_start)
        gyro = q + gyro_bias + gauss(0, plant.gyro_noise_dps)
        acc_pitch = th + gauss(0, plant.acc_noise_deg)
        freeze_imu = any(f.kind == "sensor_freeze" and f.channel == "imu" for f in active)
        if freeze_imu:
            if "imu" not in frozen:
                frozen["imu"] = (pitch_est, gyro)
            pitch_meas, rate_meas = frozen["imu"]
        else:
            frozen.pop("imu", None)
            pitch_est = (C.COMP_FILTER_GYRO_WEIGHT * (pitch_est + gyro * dt)
                         + C.COMP_FILTER_ACC_WEIGHT * acc_pitch)
            pitch_meas, rate_meas = pitch_est, gyro

        if k % depth_every == 0:
            raw = z + gauss(0, plant.depth_noise_m)
            for f in active:
                if f.kind == "adc_spike" and rng.random() < 0.15:
                    raw += f.magnitude * rng.choice([-1.0, 1.0])
            raw = _clamp(raw, 0.0, C.MAX_DEPTH_M)
            if any(f.kind == "sensor_freeze" and f.channel == "depth" for f in active):
                if "depth" not in frozen:
                    frozen["depth"] = depth_f
                depth_f = frozen["depth"]
            else:
                frozen.pop("depth", None)
                depth_f += C.DEPTH_EMA_ALPHA * (raw - depth_f)

        # ---------------- commands ----------------
        if k % int(round(C.LOG_DT_S / dt)) == 0:
            dither = 0.7 * dither + gauss(0, dither_std_deg) if dither_std_deg > 0 else 0.0
        if state in ("RUNNING",):
            phase += 2 * math.pi * hz * dt
            tail_cmd = C.TAIL_CENTER_DEG + bias + amp * math.sin(phase)
            theta_des = _clamp(-gains.kz * (target - depth_f), -gains.theta_max, gains.theta_max)
            elev_cmd = C.ELEV_CENTER_DEG + gains.kp * (theta_des - pitch_meas) - gains.kd * rate_meas + dither
        elif state == "ABORT":
            phase += 2 * math.pi * hz * dt
            tail_cmd = C.TAIL_CENTER_DEG + amp * math.sin(phase)
            elev_cmd = C.ELEV_MAX_DEG                      # full nose-up recovery  [ASSUMED]
        else:
            tail_cmd, elev_cmd = C.TAIL_CENTER_DEG, C.ELEV_CENTER_DEG
        tail_cmd = _clamp(tail_cmd, C.TAIL_MIN_DEG, C.TAIL_MAX_DEG)
        elev_cmd = _clamp(elev_cmd, C.ELEV_MIN_DEG, C.ELEV_MAX_DEG)

        # ---------------- physical elevator (rate-limited, can stall) ----------------
        if any(f.kind == "elev_stall" for f in active):
            if elev_stall_val is None:
                elev_stall_val = elev_phys
            elev_phys = elev_stall_val
        else:
            elev_stall_val = None
            step_max = plant.servo_rate_dps * dt
            elev_phys += _clamp(elev_cmd - elev_phys, -step_max, step_max)

        # ---------------- plant dynamics ----------------
        u_target = plant.k_u * hz * amp if state in ("RUNNING", "ABORT") else 0.0
        u += (u_target - u) / plant.tau_u * dt
        delta = elev_phys - C.ELEV_CENTER_DEG
        tail_dist = plant.tail_coupling * (amp / 30.0) * math.sin(phase) if hz > 0 else 0.0
        q_dot = (-plant.k_r * th - plant.c_q * q + plant.k_e * u * u * delta
                 + plant.trim_moment + tail_dist)
        q += q_dot * dt
        th += q * dt
        z += (-u * math.sin(math.radians(th)) + plant.vert_drift) * dt
        if z < 0.0:
            z = 0.0

        # ---------------- logging ----------------
        if k % log_every == 0:
            # a gyro drift is only labelled once it has ramped past 25 % of its final value
            # (before that it is physically indistinguishable from sensor noise)
            lab = max([f.label for f in active
                       if f.kind != "gyro_drift" or (t - f.t_start) >= 0.25 * (f.t_end - f.t_start)], default=0)
            rows.append((
                run_id, int(round(t * 1000)), t, step, state,
                depth_f, target, pitch_meas, rate_meas,
                hz, amp, bias, tail_cmd, elev_cmd, lab, z, th,
            ))
        t += dt
        k += 1

    cols = C.TELEMETRY_COLUMNS + [C.FAULT_COLUMN, "gt_depth_m", "gt_pitch_deg"]
    return pd.DataFrame(rows, columns=cols)


# --------------------------------------------------------------------- closed-loop metrics
def mission_metrics(df: pd.DataFrame) -> dict:
    """Controller-quality metrics used by Component 3 (computed on RUNNING rows)."""
    run = df[df["state"] == "RUNNING"]
    if len(run) == 0:
        return dict(depth_rmse=9.9, pitch_rmse=99.0, sat_rate=1.0, effort=99.0, abort=1.0, max_depth=0.0)
    depth_err = run["gt_depth_m"].to_numpy() - run["target_depth_m"].to_numpy()
    # judge tracking after each target change has had time to settle: skip first 4 s of each step
    mask = np.ones(len(run), dtype=bool)
    steps = run["mission_step"].to_numpy()
    t = run["elapsed_s"].to_numpy()
    for s in np.unique(steps):
        idx = np.where(steps == s)[0]
        mask[idx[t[idx] - t[idx[0]] < 4.0]] = False
    depth_rmse = float(np.sqrt(np.mean(depth_err[mask] ** 2))) if mask.any() else float(np.sqrt(np.mean(depth_err ** 2)))
    pitch_rmse = float(np.sqrt(np.mean(run["gt_pitch_deg"].to_numpy() ** 2)))
    elev = run["elev_cmd_deg"].to_numpy()
    sat = np.mean((elev <= C.ELEV_MIN_DEG + 1e-6) | (elev >= C.ELEV_MAX_DEG - 1e-6))
    effort = float(np.mean(np.abs(np.diff(elev)))) if len(elev) > 1 else 0.0
    return dict(
        depth_rmse=depth_rmse, pitch_rmse=pitch_rmse, sat_rate=float(sat), effort=effort,
        abort=float((df["state"] == "ABORT").any()), max_depth=float(df["gt_depth_m"].max()),
    )


if __name__ == "__main__":
    d = simulate()
    print(d.head(), "\n", d.tail(), "\n", mission_metrics(d))
