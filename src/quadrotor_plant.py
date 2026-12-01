"""Batched 17D 3D rigid-body + 4-rotor quadrotor plant with aerodynamic wind
coupling, exact SO(3) geometric attitude control, and onboard reactive
Disturbance Observer (DOB / INDI-style wind estimator).

Parameters match `/Users/xiaoguo/research/quadrotor_method_ablation_v14_20261113/PHYSICS_SPEC.json`
(`x500_mid360`: mass = 1.10 kg, r_prot = 0.42 m, physics_dt = 0.004 s, control_dt = 0.02 s).
"""
from __future__ import annotations

import math
import numpy as np


SPEC = {
    "mass_kg": 1.10,
    "r_prot_m": 0.42,
    "inertia_body_kgm2": np.array(
        [
            [0.0166201174875916, 0.0, -0.00290307090833716],
            [0.0, 0.0182657849827963, 0.0],
            [-0.00290307090833716, 0.0, 0.02246547243303001],
        ],
        dtype=np.float64,
    ),
    "com_body_m": np.array([0.01365212509494402, 0.0, 0.02668538027145739], dtype=np.float64),
    "torque_per_N": np.array(
        [
            [-0.174, 0.174, 0.174, -0.174],
            [-0.1603478749050559, 0.187652125094944, -0.1603478749050559, 0.187652125094944],
            [-0.016, -0.016, 0.016, 0.016],
        ],
        dtype=np.float64,
    ),
    "rotor_centers_body_m": np.array(
        [
            [0.174, -0.174, 0.06],
            [-0.174, 0.174, 0.06],
            [0.174, 0.174, 0.06],
            [-0.174, -0.174, 0.06],
        ],
        dtype=np.float64,
    ),
    "rotor_inertia_zz_kgm2": np.full(4, 1.251377852660423e-5, dtype=np.float64),
    "spin_signs": np.array([1.0, 1.0, -1.0, -1.0], dtype=np.float64),
    "rotor_slowdown": 10.0,
    "motor_constant": 8.54858e-6,
    "motor_max_radps": 1000.0,
    "motor_tau_up_s": 0.0125,
    "motor_tau_down_s": 0.025,
    "rotor_drag": 8.06428e-5,
    "rolling_moment": 1.0e-6,
    # Bluff-body quadratic air drag 0.5 * rho * Cd * A (kg/m) for X500 + prop guards + Livox Mid-360 dome
    "fuselage_cda_half_rho": np.array([0.068, 0.068, 0.095], dtype=np.float64),
    # Small parasitic center-of-pressure offset above COM (m)
    "aero_cp_offset_body_m": np.array([0.0, 0.0, 0.012], dtype=np.float64),
    "gravity_plant_mps2": 9.80,
    "gravity_control_mps2": 9.81,
    "physics_dt_s": 0.004,
    "control_dt_s": 0.02,
    "max_lat_acc_mps2": 7.8,  # ~38.5 deg max bank angle (PX4 MPC_TILTMAX_AIR)
}

MASS = SPEC["mass_kg"]
COEFF = SPEC["motor_constant"]
MAX_SPEED = SPEC["motor_max_radps"]
MAX_FORCE = COEFF * (MAX_SPEED ** 2)
R_PROT = SPEC["r_prot_m"]
HOVER_OM = math.sqrt((MASS * SPEC["gravity_plant_mps2"] / 4.0) / COEFF)

INERTIA = SPEC["inertia_body_kgm2"]
INV_INERTIA = np.linalg.inv(INERTIA)
ARMS = SPEC["rotor_centers_body_m"] - SPEC["com_body_m"][None, :]
G_TORQUE = SPEC["torque_per_N"]
MIXER_G = np.vstack([np.ones((1, 4), dtype=np.float64), G_TORQUE])
INV_MIXER_G = np.linalg.inv(MIXER_G)
ROTOR_MOM_COEFF = SPEC["rotor_inertia_zz_kgm2"] * SPEC["spin_signs"] / SPEC["rotor_slowdown"]


def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    """q: (..., 4) wxyz -> R: (..., 3, 3) body FLU to world ENU."""
    norm = np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    qn = q / norm
    w, x, y, z = qn[..., 0], qn[..., 1], qn[..., 2], qn[..., 3]
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r01 = 2.0 * (x * y - z * w)
    r02 = 2.0 * (x * z + y * w)
    r10 = 2.0 * (x * y + z * w)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r12 = 2.0 * (y * z - x * w)
    r20 = 2.0 * (x * z - y * w)
    r21 = 2.0 * (y * z + x * w)
    r22 = 1.0 - 2.0 * (x * x + y * y)
    return np.stack([r00, r01, r02, r10, r11, r12, r20, r21, r22], axis=-1).reshape(
        *q.shape[:-1], 3, 3
    )


def qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, av = a[..., :1], a[..., 1:]
    bw, bv = b[..., :1], b[..., 1:]
    scalar = aw * bw - np.sum(av * bv, axis=-1, keepdims=True)
    vec = aw * bv + bw * av + np.cross(av, bv)
    return np.concatenate([scalar, vec], axis=-1)


def qexp(v: np.ndarray) -> np.ndarray:
    n = np.sqrt(np.sum(v * v, axis=-1, keepdims=True) + 1e-24)
    half_n = 0.5 * n
    # sin(half_n) / n = 0.5 * sinc(half_n / pi)
    scale = np.where(n > 1e-8, np.sin(half_n) / n, 0.5)
    return np.concatenate([np.cos(half_n), scale * v], axis=-1)


def init_hover_states(
    xy: np.ndarray,
    vel_xy: np.ndarray,
    z0: float = 1.5,
    wind_trim_xy: np.ndarray | None = None,
) -> np.ndarray:
    """Initialize (B, 17) states at position (xy, z0) and velocity (vel_xy, 0).
    If `wind_trim_xy` (B, 2) is provided, initializes attitude/rotor speeds near steady
    aerodynamic trim against `wind_trim_xy`; otherwise starts level (e.g. exiting calm zone).
    """
    xy = np.atleast_2d(np.asarray(xy, dtype=np.float64))
    vel_xy = np.broadcast_to(np.asarray(vel_xy, dtype=np.float64), xy.shape).copy()
    B = xy.shape[0]
    s = np.zeros((B, 17), dtype=np.float64)
    s[:, 0:2] = xy
    s[:, 2] = z0
    s[:, 3:5] = vel_xy
    s[:, 6] = 1.0  # unit quaternion w = 1
    s[:, 13:17] = HOVER_OM

    if wind_trim_xy is not None:
        w_rel = vel_xy - np.broadcast_to(np.asarray(wind_trim_xy, dtype=np.float64), xy.shape)
        rel_spd = np.linalg.norm(w_rel, axis=-1, keepdims=True)
        # Approximate steady drag acceleration to pre-tilt body z-axis
        drag_acc_xy = -(
            (4.0 * SPEC["rotor_drag"] * HOVER_OM * w_rel + SPEC["fuselage_cda_half_rho"][:2] * rel_spd * w_rel)
            / MASS
        )
        f_des = np.concatenate(
            [-drag_acc_xy, np.full((B, 1), SPEC["gravity_plant_mps2"])], axis=-1
        )
        b3 = f_des / np.linalg.norm(f_des, axis=-1, keepdims=True)
        # Construct zero-yaw rotation matrix with z-axis = b3
        heading = np.broadcast_to(np.array([[1.0, 0.0, 0.0]]), (B, 3))
        b2 = np.cross(b3, heading)
        b2 /= np.maximum(np.linalg.norm(b2, axis=-1, keepdims=True), 1e-9)
        b1 = np.cross(b2, b3)
        # Convert R=[b1, b2, b3] small tilt to quaternion via axis-angle from e3 to b3
        e3 = np.array([0.0, 0.0, 1.0])
        axis = np.cross(np.broadcast_to(e3, (B, 3)), b3)
        sin_ang = np.linalg.norm(axis, axis=-1, keepdims=True)
        cos_ang = b3[:, 2:3]
        ang = np.arctan2(sin_ang, cos_ang)
        rotvec = np.where(sin_ang > 1e-8, axis / np.maximum(sin_ang, 1e-8) * ang, 0.0)
        s[:, 6:10] = qexp(rotvec)
        thrust_total = MASS * np.linalg.norm(f_des, axis=-1, keepdims=True)
        s[:, 13:17] = np.sqrt(np.clip(thrust_total / 4.0, 0.05, MAX_FORCE) / COEFF)
    return s


def aero_acceleration(s: np.ndarray, u_force: np.ndarray, wind_xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute translational acceleration dv (B, 3) and angular acceleration dw (B, 3)
    under 4-motor commands `u_force` (B, 4) and spatial horizontal wind `wind_xy` (B, 2).
    """
    R = quat_to_rotmat(s[:, 6:10])               # (B, 3, 3)
    Rt = np.swapaxes(R, -1, -2)                  # (B, 3, 3)
    w_body = s[:, 10:13]                         # (B, 3)
    om = np.maximum(s[:, 13:17], 0.0)            # (B, 4)

    wind_3d = np.concatenate([wind_xy, np.zeros((len(s), 1), dtype=np.float64)], axis=-1)
    v_rel_world = s[:, 3:6] - wind_3d            # relative airspeed in world ENU
    vb_rel = np.einsum("bij,bj->bi", Rt, v_rel_world)  # (B, 3) in body FLU

    # 1. Rotor hub relative airspeed & H-drag
    local_hub = vb_rel[:, None, :] + np.cross(w_body[:, None, :], ARMS[None, :, :])
    perp = np.concatenate([local_hub[..., :2], np.zeros_like(local_hub[..., :1])], axis=-1)
    rotor_drag = -SPEC["rotor_drag"] * om[..., None] * perp  # (B, 4, 3)

    # 2. Bluff-body / prop-guard / Livox dome quadratic parasitic drag
    rel_speed = np.linalg.norm(vb_rel, axis=-1, keepdims=True)
    fuselage_drag = -SPEC["fuselage_cda_half_rho"][None, :] * rel_speed * vb_rel  # (B, 3)

    thrust = COEFF * (om * om)  # (B, 4)
    total_thrust_body = np.zeros_like(vb_rel)
    total_thrust_body[:, 2] = np.sum(thrust, axis=-1)

    force_body = total_thrust_body + np.sum(rotor_drag, axis=1) + fuselage_drag
    dv = np.einsum("bij,bj->bi", R, force_body) / MASS
    dv[:, 2] -= SPEC["gravity_plant_mps2"]

    # Torques: motor differential thrust/yaw + rotor H-drag moment + rolling moment + dome aero CP moment
    torque = (
        np.einsum("bj,ij->bi", thrust, G_TORQUE)
        + np.sum(np.cross(ARMS[None, :, :], rotor_drag), axis=1)
        - SPEC["rolling_moment"] * np.sum(om[..., None] * perp, axis=1)
        + np.cross(SPEC["aero_cp_offset_body_m"][None, :], fuselage_drag)
    )

    target_om = np.sqrt(np.clip(u_force, 0.0, MAX_FORCE) / COEFF)
    tau = np.where(target_om > om, SPEC["motor_tau_up_s"], SPEC["motor_tau_down_s"])
    dom = (target_om - om) / tau

    H_rot = np.zeros_like(w_body)
    dH_rot = np.zeros_like(w_body)
    H_rot[:, 2] = np.sum(om * ROTOR_MOM_COEFF[None, :], axis=-1)
    dH_rot[:, 2] = np.sum(dom * ROTOR_MOM_COEFF[None, :], axis=-1)

    Iw = np.einsum("bj,ij->bi", w_body, INERTIA)
    rhs = torque - np.cross(w_body, Iw + H_rot) - dH_rot
    dw = np.einsum("bj,ij->bi", rhs, INV_INERTIA)
    return dv, dw


def step_physics_rk2(s: np.ndarray, u_force: np.ndarray, wind_xy: np.ndarray, dt: float = 0.004) -> np.ndarray:
    """Exact midpoint RK2 step with exact exponential first-order motor speed update."""
    u_clamped = np.clip(u_force, 0.0, MAX_FORCE)
    target_om = np.sqrt(u_clamped / COEFF)
    om = np.maximum(s[:, 13:17], 0.0)
    tau = np.where(target_om > om, SPEC["motor_tau_up_s"], SPEC["motor_tau_down_s"])
    half_om = target_om + (om - target_om) * np.exp(-0.5 * dt / tau)
    end_om = target_om + (om - target_om) * np.exp(-dt / tau)

    dv1, dw1 = aero_acceleration(s, u_clamped, wind_xy)
    mid = np.empty_like(s)
    mid[:, 0:3] = s[:, 0:3] + 0.5 * dt * s[:, 3:6]
    mid[:, 3:6] = s[:, 3:6] + 0.5 * dt * dv1
    mid[:, 6:10] = qmul(s[:, 6:10], qexp(0.5 * dt * s[:, 10:13]))
    mid[:, 10:13] = s[:, 10:13] + 0.5 * dt * dw1
    mid[:, 13:17] = half_om

    dv2, dw2 = aero_acceleration(mid, u_clamped, wind_xy)
    q_next = qmul(s[:, 6:10], qexp(dt * mid[:, 10:13]))
    q_next /= np.maximum(np.linalg.norm(q_next, axis=-1, keepdims=True), 1e-12)

    nxt = np.empty_like(s)
    nxt[:, 0:3] = s[:, 0:3] + dt * mid[:, 3:6]
    nxt[:, 3:6] = s[:, 3:6] + dt * dv2
    nxt[:, 6:10] = q_next
    nxt[:, 10:13] = s[:, 10:13] + dt * dw2
    nxt[:, 13:17] = end_om
    return nxt


def so3_attitude_allocator(s: np.ndarray, acc_world: np.ndarray, yaw_des: np.ndarray | float = 0.0) -> np.ndarray:
    """Exact batched SO(3) geometric attitude controller + mixer from `native_control.py`."""
    B = len(s)
    acc = np.asarray(acc_world, dtype=np.float64).copy()
    lat_norm = np.linalg.norm(acc[:, :2], axis=-1, keepdims=True)
    max_lat = SPEC["max_lat_acc_mps2"]
    scale = np.where(lat_norm > max_lat, max_lat / np.maximum(lat_norm, 1e-8), 1.0)
    acc[:, :2] *= scale
    acc[:, 2] = np.clip(acc[:, 2], -4.5, 6.0)

    R = quat_to_rotmat(s[:, 6:10])
    w = s[:, 10:13]
    f = acc + np.array([[0.0, 0.0, SPEC["gravity_control_mps2"]]])
    up = f / np.maximum(np.linalg.norm(f, axis=-1, keepdims=True), 1e-8)

    if np.ndim(yaw_des) == 0:
        yaw_arr = np.full(B, float(yaw_des), dtype=np.float64)
    else:
        yaw_arr = np.asarray(yaw_des, dtype=np.float64)
    heading = np.stack([np.cos(yaw_arr), np.sin(yaw_arr), np.zeros(B)], axis=-1)
    left = np.cross(up, heading)
    left /= np.maximum(np.linalg.norm(left, axis=-1, keepdims=True), 1e-8)
    rd = np.stack([np.cross(left, up), left, up], axis=-1)  # columns [b1d, b2d, b3d]

    rd_T_R = np.einsum("bij,bik->bjk", rd, R)
    R_T_rd = np.swapaxes(rd_T_R, -1, -2)
    sk = 0.5 * (rd_T_R - R_T_rd)
    er = np.stack([sk[:, 2, 1], sk[:, 0, 2], sk[:, 1, 0]], axis=-1)

    Iw = np.einsum("bj,ij->bi", w, INERTIA)
    torque = (
        -er * np.array([[3.2, 3.2, 1.2]])
        - w * np.array([[0.45, 0.45, 0.28]])
        + np.cross(w, Iw)
    )
    thrust = MASS * np.sum(f * R[:, :, 2], axis=-1, keepdims=True)
    wrench = np.concatenate([thrust, torque], axis=-1)
    forces = np.einsum("bj,ij->bi", wrench, INV_MIXER_G)
    return np.clip(forces, 0.05, MAX_FORCE)


class OnboardWindDOB:
    """Realistic onboard reactive Disturbance Observer (INDI / LPF specific-force residual).

    Estimates external aerodynamic acceleration `d_hat` (B, 3) with time constant `tau_dob`
    and inverts the nominal drag curve to infer local horizontal wind velocity `w_hat_xy` (B, 2).
    Demonstrates why reactive onboard wind estimation has zero spatial foresight before a corner!
    """

    def __init__(self, batch_size: int, tau_dob: float = 0.18, dt_ctrl: float = 0.02):
        self.alpha = 1.0 - math.exp(-dt_ctrl / tau_dob)
        self.dt_ctrl = dt_ctrl
        self.d_hat = np.zeros((batch_size, 3), dtype=np.float64)
        self.prev_v: np.ndarray | None = None

    def update(self, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.prev_v is None:
            self.prev_v = s[:, 3:6].copy()
            return self.d_hat.copy(), s[:, 3:5].copy() * 0.0

        v_dot_meas = (s[:, 3:6] - self.prev_v) / self.dt_ctrl
        self.prev_v = s[:, 3:6].copy()

        R = quat_to_rotmat(s[:, 6:10])
        om = np.maximum(s[:, 13:17], 0.0)
        thrust_vec = R[:, :, 2] * (COEFF * np.sum(om * om, axis=-1, keepdims=True)) / MASS
        nominal_dv = thrust_vec - np.array([[0.0, 0.0, SPEC["gravity_plant_mps2"]]])
        d_raw = v_dot_meas - nominal_dv
        self.d_hat = (1.0 - self.alpha) * self.d_hat + self.alpha * d_raw

        # Invert quadratic + linear drag F_drag / m = -(c1 * u_rel + c2 * |u_rel| * u_rel)
        # where u_rel = v_xy - w_xy => solve c2 * |u_rel|^2 + c1 * |u_rel| = m * |d_hat_xy|
        f_mag = MASS * np.linalg.norm(self.d_hat[:, :2], axis=-1, keepdims=True)
        c1 = 4.0 * SPEC["rotor_drag"] * HOVER_OM
        c2 = SPEC["fuselage_cda_half_rho"][0]
        u_rel_mag = (-c1 + np.sqrt(c1 * c1 + 4.0 * c2 * f_mag)) / (2.0 * c2)
        dir_d = self.d_hat[:, :2] / np.maximum(np.linalg.norm(self.d_hat[:, :2], axis=-1, keepdims=True), 1e-8)
        # d_hat points in direction of -u_rel (i.e. wind - v_xy)
        w_hat_xy = s[:, 3:5] + u_rel_mag * dir_d
        return self.d_hat.copy(), w_hat_xy


def step_closed_loop_control(
    s: np.ndarray,
    vel_ref_xy: np.ndarray,
    dob: OnboardWindDOB,
    world,
    gust_ou: np.ndarray,
    rng: np.random.Generator,
    z_ref: float = 1.5,
    kp_xy: float = 2.6,
    tau_gust: float = 0.45,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Advance one 50 Hz control interval (5 x 4 ms RK2 physics substeps) with active DOB."""
    dt_ctrl = SPEC["control_dt_s"]
    dt_phys = SPEC["physics_dt_s"]
    n_sub = round(dt_ctrl / dt_phys)

    d_hat, w_hat_xy = dob.update(s)

    # Outer velocity + altitude tracking with active 100% DOB wind-acceleration cancellation
    acc_xy = kp_xy * (vel_ref_xy - s[:, 3:5]) - 1.0 * d_hat[:, :2]
    acc_z = 5.0 * (z_ref - s[:, 2:3]) - 3.2 * s[:, 5:6] - 1.0 * d_hat[:, 2:3]
    acc_cmd = np.concatenate([acc_xy, acc_z], axis=-1)
    u_motors = so3_attitude_allocator(s, acc_cmd, yaw_des=0.0)

    # Update Ornstein-Uhlenbeck temporal gust state
    decay = math.exp(-dt_ctrl / tau_gust)
    sigma_step = math.sqrt(max(0.0, 1.0 - decay * decay))
    gust_ou = decay * gust_ou + sigma_step * rng.standard_normal(gust_ou.shape)

    cur = s
    for _ in range(n_sub):
        wind_now = world.query_wind(cur[:, :2], gust_state=gust_ou)
        cur = step_physics_rk2(cur, u_motors, wind_now, dt=dt_phys)

    return cur, gust_ou, w_hat_xy
