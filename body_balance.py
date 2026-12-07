"""Reward and payload contract for level-body locomotion (NumPy only).

All angles are measured between chassis +Z and world vertical; the terrain
normal is intentionally NOT the target.  A 60-degree hillside therefore still
has a level-body target when the legs have sufficient reach and traction.

These are training constraints, not a guaranteed physical safety system.
"""
import math
import numpy as np

SOFT_TILT_DEG = 15.0
CARGO_LIMIT_DEG = 30.0
OVERLIMIT_TICKS = 12   # 240 ms at the project's 50 Hz control loop
PAYLOAD_OPTIONS = ('mixed', '0', '0.4', '0.8')
BALANCE_CONTRACT = 'world_level_body_cargo_v1'

def payload_key(mode):
    mode=str(mode).strip().lower()
    if mode in ('mixed','смесено'):return 'mixed'
    return str(choose_payload(mode,0))


def choose_payload(mode, seed):
    """Episode-stable mass, repeatable across UI and training workers."""
    mode = str(mode).strip().lower()
    if mode in ('mixed', 'смесено'):
        # Include unloaded maneuvers and two distinctly loaded conditions.
        return float(np.random.default_rng(int(seed) + 48131).choice([0., 0., .4, .8]))
    try:
        value = float(mode)
    except ValueError as exc:
        raise ValueError(f'Invalid SKYRUN_PAYLOAD mode: {mode}') from exc
    if not np.isfinite(value) or value < 0 or value > 1.5:
        raise ValueError('SKYRUN_PAYLOAD must be mixed or a mass in 0..1.5 kg')
    return value


def tilt_deg(world_up_in_body):
    u = np.asarray(world_up_in_body, dtype=float).reshape(3)
    mag = np.linalg.norm(u)
    if not np.isfinite(mag) or mag < .25:
        raise FloatingPointError('IMU/rotation invalid: cannot measure chassis level')
    return math.degrees(math.acos(float(np.clip(u[2] / mag, -1., 1.))))


def stability_cost(world_up_in_body, gyro, dt, payload_kg, support_count=3):
    """Dense, continuous PPO cost for chassis level relative to gravity.

    Prefer level for every robot, without a hard inversion limit when empty.
    With cargo, strongly punish 15..30 deg and still more above 30 deg.
    No huge unbounded negative impulses are injected into PPO.
    """
    theta = tilt_deg(world_up_in_body)
    r = math.radians(theta)
    gyro = np.asarray(gyro, dtype=float).reshape(3)
    if not np.isfinite(gyro).all() or not np.isfinite(dt):
        raise FloatingPointError('Invalid angular velocity or timestep')
    # A moving, unloaded robot can roll and self-right; avoid making all rolls
    # too expensive. Unloaded has NO hard tilt cutoff from this module.
    if payload_kg <= 0:
        # Smooth horizon preference, never a forbidden-angle rule when empty.
        per_sec = .9 * (theta/SOFT_TILT_DEG)**2 / (1. + (theta/50.)**2)
    else:
        soft = max(0., theta-SOFT_TILT_DEG) / SOFT_TILT_DEG
        hard = max(0., theta-CARGO_LIMIT_DEG) / SOFT_TILT_DEG
        per_sec = (4.0 * (theta/SOFT_TILT_DEG)**2 +
                   12.0 * soft**2 + 55.0 * hard**2)
        per_sec += .06 * float(np.clip(gyro[:2]@gyro[:2], 0, 50))
    # Do not punish the airborne jump as strongly as grounded tilt; continue
    # charging risky in-air attitudes when carrying cargo.
    if support_count == 0:
        per_sec *= .35 if payload_kg>0 else .20
    return float(25. * dt * math.tanh(per_sec/25.)), theta


def cargo_exceeded(tilt, payload_kg):
    return bool(payload_kg > 0 and tilt > CARGO_LIMIT_DEG)


def level_goal_eligible(tilt, payload_kg):
    # Cargo delivery requires actually arriving balanced; unloaded may choose
    # inverted or climbing movement but still receives a levelness preference.
    return bool(payload_kg <= 0 or tilt <= SOFT_TILT_DEG)
