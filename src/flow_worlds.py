"""2D obstacle worlds, exact Felzenszwalb-Huttenlocher ESDF, 360-deg LiDAR
raycasting with occlusion (`p_unknown`), and D2Q9 Smagorinsky-LES Lattice
Boltzmann Method (LBM) spatial wind + turbulence fields for Gate-0 validation.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


@dataclass
class FlowWorld:
    name: str
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    dx: float
    occ: np.ndarray          # bool (ny, nx), True = solid obstacle
    esdf: np.ndarray         # float64 (ny, nx), signed distance (m), negative inside obstacle
    grad_esdf: np.ndarray    # float64 (ny, nx, 2), outward unit normal [gx, gy]
    w_inf: np.ndarray        # float64 (2,), freestream wind [wx, wy] (m/s)
    wind_mean: np.ndarray    # float64 (ny, nx, 2), steady LBM mean flow [wx, wy] (m/s)
    wind_turb: np.ndarray    # float64 (ny, nx), local gust std sigma_w (m/s)
    start_xy: np.ndarray     # float64 (2,)
    goal_xy: np.ndarray      # float64 (2,)
    ref_speed: float         # nominal navigation target speed (m/s)
    description: str

    @property
    def shape(self) -> tuple[int, int]:
        return self.occ.shape

    @property
    def xs(self) -> np.ndarray:
        ny, nx = self.occ.shape
        return self.x_min + (np.arange(nx) + 0.5) * self.dx

    @property
    def ys(self) -> np.ndarray:
        ny, nx = self.occ.shape
        return self.y_min + (np.arange(ny) + 0.5) * self.dx

    def world_to_grid_float(self, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        gx = (xy[..., 0] - self.x_min) / self.dx - 0.5
        gy = (xy[..., 1] - self.y_min) / self.dx - 0.5
        return gx, gy

    def sample_field(self, field: np.ndarray, xy: np.ndarray) -> np.ndarray:
        """Vectorized bilinear interpolation of (ny, nx[, C]) field at xy (..., 2)."""
        ny, nx = self.occ.shape
        gx, gy = self.world_to_grid_float(xy)
        gx = np.clip(gx, 0.0, nx - 1.000001)
        gy = np.clip(gy, 0.0, ny - 1.000001)
        ix0 = np.floor(gx).astype(np.int64)
        iy0 = np.floor(gy).astype(np.int64)
        ix1 = np.minimum(ix0 + 1, nx - 1)
        iy1 = np.minimum(iy0 + 1, ny - 1)
        fx = gx - ix0
        fy = gy - iy0
        if field.ndim == 3:
            fx = fx[..., None]
            fy = fy[..., None]
        v00 = field[iy0, ix0]
        v10 = field[iy0, ix1]
        v01 = field[iy1, ix0]
        v11 = field[iy1, ix1]
        return (
            (1.0 - fx) * (1.0 - fy) * v00
            + fx * (1.0 - fy) * v10
            + (1.0 - fx) * fy * v01
            + fx * fy * v11
        )

    def query_esdf(self, xy: np.ndarray) -> np.ndarray:
        return self.sample_field(self.esdf, xy)

    def query_wind(self, xy: np.ndarray, gust_state: np.ndarray | None = None) -> np.ndarray:
        """Query spatial wind [wx, wy] (m/s) at xy (..., 2).
        If gust_state (..., 2) unit-variance OU state is given, adds local shear turbulence.
        """
        mean_w = self.sample_field(self.wind_mean, xy)
        if gust_state is None:
            return mean_w
        sigma = self.sample_field(self.wind_turb, xy)[..., None]
        return mean_w + sigma * gust_state


def _edt_1d(f: np.ndarray) -> np.ndarray:
    """Exact 1D squared Euclidean distance transform along last axis (Felzenszwalb & Huttenlocher)."""
    rows, n = f.shape
    d = np.empty_like(f, dtype=np.float64)
    v = np.zeros(n, dtype=np.int64)
    z = np.zeros(n + 1, dtype=np.float64)
    inf = 1e20
    for r in range(rows):
        fr = f[r]
        k = 0
        v[0] = 0
        z[0] = -inf
        z[1] = +inf
        for q in range(1, n):
            fq = fr[q] + q * q
            while True:
                vk = v[k]
                s = (fq - (fr[vk] + vk * vk)) / (2.0 * (q - vk))
                if s > z[k]:
                    break
                k -= 1
                if k < 0:
                    k = 0
                    break
            # Recompute intersection cleanly if k was reset to 0 and s <= z[0]
            vk = v[k]
            s = (fq - (fr[vk] + vk * vk)) / (2.0 * (q - vk))
            if s <= z[k] and k == 0:
                v[0] = q
                z[1] = +inf
            else:
                k += 1
                v[k] = q
                z[k] = s
                z[k + 1] = +inf
        k = 0
        for q in range(n):
            while z[k + 1] < q:
                k += 1
            vk = v[k]
            diff = q - vk
            d[r, q] = diff * diff + fr[vk]
    return d


def compute_esdf(occ: np.ndarray, dx: float) -> tuple[np.ndarray, np.ndarray]:
    """Exact 2D Signed Euclidean Distance Field (meters) and unit gradient."""
    inf = 1e12
    # Distance to nearest occupied cell (outside distance)
    f_occ = np.where(occ, 0.0, inf)
    d2_out = _edt_1d(_edt_1d(f_occ).T).T
    # Distance to nearest free cell (inside distance)
    f_free = np.where(~occ, 0.0, inf)
    d2_in = _edt_1d(_edt_1d(f_free).T).T

    # Half-cell boundary offset so cell centers adjacent to boundary sit at +/- 0.5*dx
    dist_out = np.maximum(0.0, np.sqrt(d2_out) - 0.5) * dx
    dist_in = np.maximum(0.0, np.sqrt(d2_in) - 0.5) * dx
    esdf = np.where(occ, -dist_in, dist_out)

    gy, gx = np.gradient(esdf, dx, dx)
    norm = np.hypot(gx, gy)
    grad = np.stack(
        [np.where(norm > 1e-9, gx / np.maximum(norm, 1e-9), 1.0),
         np.where(norm > 1e-9, gy / np.maximum(norm, 1e-9), 0.0)],
        axis=-1,
    )
    return esdf, grad


def solve_lbm_wind_field(
    occ: np.ndarray,
    dx: float,
    w_inf: tuple[float, float] | np.ndarray,
    n_steps: int = 1800,
    base_turb_ratio: float = 0.08,
) -> tuple[np.ndarray, np.ndarray]:
    """D2Q9 Smagorinsky-LES Lattice Boltzmann solver for 2D obstacle-modulated wind.

    Maps physical freestream wind `w_inf` (m/s) to a stable low-Mach lattice speed
    `u_lat_max = 0.09`, runs D2Q9-LES with bounce-back solid obstacles and far-field
    sponge relaxation, then rescales velocity back to physical m/s.
    """
    w_inf = np.asarray(w_inf, dtype=np.float64)
    speed_inf = float(np.linalg.norm(w_inf))
    ny, nx = occ.shape
    if speed_inf < 1e-4:
        return np.zeros((ny, nx, 2), dtype=np.float64), np.zeros((ny, nx), dtype=np.float64)

    u_lat_scale = 0.09
    vel_scale = speed_inf / u_lat_scale
    u0 = w_inf / vel_scale  # lattice freestream vector (ux0, uy0), |u0| = 0.09

    # D2Q9 discrete velocities c_i = (cx_i, cy_i) and weights w_i
    cx = np.array([0, 1, 0, -1, 0, 1, -1, -1, 1], dtype=np.int64)
    cy = np.array([0, 0, 1, 0, -1, 1, 1, -1, -1], dtype=np.int64)
    weights = np.array(
        [4 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 36, 1 / 36, 1 / 36, 1 / 36],
        dtype=np.float64,
    )
    opp = np.array([0, 3, 4, 1, 2, 7, 8, 5, 6], dtype=np.int64)

    def feq(rho: np.ndarray, ux: np.ndarray, uy: np.ndarray) -> np.ndarray:
        u2 = ux * ux + uy * uy
        cu = cx[:, None, None] * ux[None] + cy[:, None, None] * uy[None]
        return weights[:, None, None] * rho[None] * (
            1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * u2[None]
        )

    rho0 = np.ones((ny, nx), dtype=np.float64)
    ux0 = np.where(occ, 0.0, u0[0])
    uy0 = np.where(occ, 0.0, u0[1])
    f = feq(rho0, ux0, uy0)
    f_inf = feq(np.ones((ny, nx), dtype=np.float64),
                np.full((ny, nx), u0[0]),
                np.full((ny, nx), u0[1]))

    # Smooth boundary sponge layer (4 cells wide on outer domain perimeter) to prevent acoustic reflections
    yy, xx = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")
    border_dist = np.minimum(np.minimum(xx, nx - 1 - xx), np.minimum(yy, ny - 1 - yy))
    sponge = np.clip((4.0 - border_dist) / 4.0, 0.0, 1.0) ** 2 * 0.35
    sponge = np.where(occ, 0.0, sponge)

    tau0 = 0.518   # low molecular viscosity -> crisp wakes, shear layers & Venturi jets
    c_smag = 0.14  # Smagorinsky LES constant for unconditional stability

    # Precompute tensor products c_i_alpha * c_i_beta for non-equilibrium stress norm
    cxx = (cx * cx)[:, None, None]
    cyy = (cy * cy)[:, None, None]
    cxy = (cx * cy)[:, None, None]

    ux_acc = np.zeros((ny, nx), dtype=np.float64)
    uy_acc = np.zeros((ny, nx), dtype=np.float64)
    avg_window = min(400, max(100, n_steps // 4))

    for step in range(n_steps):
        rho = f.sum(axis=0)
        rho_safe = np.maximum(rho, 1e-6)
        ux = (f * cx[:, None, None]).sum(axis=0) / rho_safe
        uy = (f * cy[:, None, None]).sum(axis=0) / rho_safe
        ux = np.where(occ, 0.0, np.clip(ux, -0.22, 0.22))
        uy = np.where(occ, 0.0, np.clip(uy, -0.22, 0.22))

        f_eq = feq(rho_safe, ux, uy)
        f_neq = f - f_eq
        pxx = (f_neq * cxx).sum(axis=0)
        pyy = (f_neq * cyy).sum(axis=0)
        pxy = (f_neq * cxy).sum(axis=0)
        pi_mag = np.sqrt(pxx * pxx + pyy * pyy + 2.0 * pxy * pxy + 1e-24)
        tau_eff = tau0 + 0.5 * (
            np.sqrt(tau0 * tau0 + 18.0 * (c_smag ** 2) * pi_mag / rho_safe) - tau0
        )
        omega = 1.0 / tau_eff
        f_post = f - omega[None] * f_neq

        # Stream along lattice velocities
        f_stream = np.empty_like(f_post)
        f_stream[0] = f_post[0]
        for i in range(1, 9):
            f_stream[i] = np.roll(f_post[i], shift=(int(cy[i]), int(cx[i])), axis=(0, 1))

        # Bounce-back on solid obstacles
        for i in range(1, 9):
            f_stream[i] = np.where(occ, f_post[opp[i]], f_stream[i])

        # Far-field inflow/outflow sponge relaxation
        f = (1.0 - sponge[None]) * f_stream + sponge[None] * f_inf

        if step >= n_steps - avg_window:
            ux_acc += ux
            uy_acc += uy

    ux_mean = (ux_acc / avg_window) * vel_scale
    uy_mean = (uy_acc / avg_window) * vel_scale
    ux_mean = np.where(occ, 0.0, ux_mean)
    uy_mean = np.where(occ, 0.0, uy_mean)
    wind_mean = np.stack([ux_mean, uy_mean], axis=-1)

    # Shear-layer Kelvin-Helmholtz turbulence intensity: base freestream gust + shear amplification
    dux_dy, dux_dx = np.gradient(ux_mean, dx, dx)
    duy_dy, duy_dx = np.gradient(uy_mean, dx, dx)
    shear_norm = np.sqrt(dux_dx ** 2 + dux_dy ** 2 + duy_dx ** 2 + duy_dy ** 2)
    # Mask artificial gradient right inside solid cells; keep physical shear outside solid boundary
    esdf_tmp, _ = compute_esdf(occ, dx)
    fluid_weight = np.clip(esdf_tmp / (1.5 * dx), 0.0, 1.0)
    turb = speed_inf * base_turb_ratio + 0.28 * dx * 3.5 * shear_norm * fluid_weight
    turb = np.where(occ, 0.0, np.clip(turb, 0.0, 0.55 * speed_inf))
    return wind_mean, turb


def cast_lidar_visibility(
    world: FlowWorld,
    sensor_xy: np.ndarray,
    n_rays: int = 360,
    max_range: float = 11.0,
) -> dict[str, np.ndarray]:
    """Simulate 360-deg Livox Mid-360 horizontal slice from `sensor_xy`.
    Returns grid maps (ny, nx) of `p_occ`, `p_free`, `p_unknown`, and `d_obs_esdf`.
    """
    ny, nx = world.occ.shape
    p_occ = np.zeros((ny, nx), dtype=np.float64)
    p_free = np.zeros((ny, nx), dtype=np.float64)

    angles = np.linspace(0.0, 2.0 * math.pi, n_rays, endpoint=False)
    step = 0.5 * world.dx
    s_vals = np.arange(0.0, max_range, step)
    # Ray points: (n_rays, n_steps, 2)
    rx = sensor_xy[0] + np.cos(angles)[:, None] * s_vals[None, :]
    ry = sensor_xy[1] + np.sin(angles)[:, None] * s_vals[None, :]
    ix = np.floor((rx - world.x_min) / world.dx).astype(np.int64)
    iy = np.floor((ry - world.y_min) / world.dx).astype(np.int64)
    in_bounds = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    ix_c = np.clip(ix, 0, nx - 1)
    iy_c = np.clip(iy, 0, ny - 1)
    hit = world.occ[iy_c, ix_c] & in_bounds

    has_hit = hit.any(axis=1)
    first_hit_idx = np.where(has_hit, hit.argmax(axis=1), len(s_vals))

    for r in range(n_rays):
        h_idx = int(first_hit_idx[r])
        valid_free = in_bounds[r, :h_idx]
        p_free[iy_c[r, :h_idx][valid_free], ix_c[r, :h_idx][valid_free]] = 1.0
        if has_hit[r] and in_bounds[r, h_idx]:
            p_occ[iy_c[r, h_idx], ix_c[r, h_idx]] = 1.0

    p_free = np.where(p_occ > 0.5, 0.0, p_free)
    p_unknown = np.clip(1.0 - p_occ - p_free, 0.0, 1.0)
    obs_occ = p_occ > 0.5
    if obs_occ.any():
        d_obs, _ = compute_esdf(obs_occ, world.dx)
    else:
        d_obs = np.full((ny, nx), max_range, dtype=np.float64)
    return {
        "p_occ": p_occ,
        "p_free": p_free,
        "p_unknown": p_unknown,
        "d_obs": d_obs,
    }


def _rasterize_primitives(
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    dx: float,
    boxes: list[tuple[float, float, float, float]],
    cylinders: list[tuple[float, float, float]],
) -> np.ndarray:
    nx = round((x_max - x_min) / dx)
    ny = round((y_max - y_min) / dx)
    xs = x_min + (np.arange(nx) + 0.5) * dx
    ys = y_min + (np.arange(ny) + 0.5) * dx
    xx, yy = np.meshgrid(xs, ys, indexing="xy")
    occ = np.zeros((ny, nx), dtype=bool)
    for bx0, bx1, by0, by1 in boxes:
        occ |= (xx >= bx0) & (xx <= bx1) & (yy >= by0) & (yy <= by1)
    for cx0, cy0, rad in cylinders:
        occ |= ((xx - cx0) ** 2 + (yy - cy0) ** 2) <= rad ** 2
    return occ


def build_world_from_primitives(
    name: str,
    boxes: list[tuple[float, float, float, float]],
    cylinders: list[tuple[float, float, float]],
    w_inf: tuple[float, float],
    start_xy: tuple[float, float],
    goal_xy: tuple[float, float],
    ref_speed: float = 2.8,
    dx: float = 0.10,
    x_bounds: tuple[float, float] = (0.0, 14.0),
    y_bounds: tuple[float, float] = (-5.0, 5.0),
    flow_mode: str = "lbm",
    lbm_steps: int = 1800,
    description: str = "",
) -> FlowWorld:
    occ = _rasterize_primitives(
        x_bounds[0], x_bounds[1], y_bounds[0], y_bounds[1], dx, boxes, cylinders
    )
    esdf, grad = compute_esdf(occ, dx)
    w_vec = np.asarray(w_inf, dtype=np.float64)
    ny, nx = occ.shape
    if flow_mode == "calm" or np.linalg.norm(w_vec) < 1e-5:
        wind_mean = np.zeros((ny, nx, 2), dtype=np.float64)
        wind_turb = np.zeros((ny, nx), dtype=np.float64)
        w_vec = np.zeros(2, dtype=np.float64)
    elif flow_mode == "uniform":
        wind_mean = np.broadcast_to(w_vec[None, None, :], (ny, nx, 2)).copy()
        wind_mean[occ] = 0.0
        wind_turb = np.where(occ, 0.0, 0.08 * np.linalg.norm(w_vec))
    elif flow_mode == "lbm":
        wind_mean, wind_turb = solve_lbm_wind_field(occ, dx, w_vec, n_steps=lbm_steps)
    else:
        raise ValueError(f"Unknown flow_mode: {flow_mode}")

    return FlowWorld(
        name=name,
        x_min=x_bounds[0],
        x_max=x_bounds[1],
        y_min=y_bounds[0],
        y_max=y_bounds[1],
        dx=dx,
        occ=occ,
        esdf=esdf,
        grad_esdf=grad,
        w_inf=w_vec,
        wind_mean=wind_mean,
        wind_turb=wind_turb,
        start_xy=np.asarray(start_xy, dtype=np.float64),
        goal_xy=np.asarray(goal_xy, dtype=np.float64),
        ref_speed=ref_speed,
        description=description,
    )


def trap1_primitives(
    wall_x_end: float = 5.8,
    alley_y_high: float = 0.80,
    alley_y_low: float = -0.95,
    pole_dx: float = 2.15,
    pole_y: float = -0.62,
    pole_r: float = 0.28,
) -> tuple[list[tuple[float, float, float, float]], list[tuple[float, float, float]]]:
    """Trap 1 geometry: Sheltered urban building alley (`x in [0.4, 5.8], y in [-0.95, 0.80]`)
    blocking strong `-y` street crosswind, exiting into an exposed crosswind canyon with a
    downwind-of-mouth hazard pole at `(7.95, -0.62)` and upper flank post at `(9.55, 0.92)`.
    """
    boxes = [
        (0.4, wall_x_end, alley_y_high, 4.8),   # Upper windbreak building block
        (0.4, wall_x_end, -4.8, alley_y_low),   # Lower alley building block
    ]
    cylinders = [
        (wall_x_end + pole_dx, pole_y, pole_r),                 # Primary shear-drift trap pole
        (wall_x_end + pole_dx + 1.60, alley_y_high + 0.15, 0.28),  # Upper downstream post
    ]
    return boxes, cylinders


def trap2_primitives(
    gate_center_y: float = 0.0,
    gate_width: float = 1.50,
    splitter_dx: float = 3.30,
    splitter_r: float = 0.35,
) -> tuple[list[tuple[float, float, float, float]], list[tuple[float, float, float]]]:
    """Trap 2 geometry: Narrow Venturi gate (1.50 m wide for 0.84 m diameter drone)
    followed by a post-gate splitter pillar requiring pre-gate deceleration under tailwind.
    """
    half_w = 0.5 * gate_width
    boxes = [
        (6.6, 7.4, gate_center_y + half_w, 4.8),   # Upper barrier wall
        (6.6, 7.4, -4.8, gate_center_y - half_w),  # Lower barrier wall
    ]
    cylinders = [
        (7.4 + splitter_dx, gate_center_y, splitter_r),  # Post-gate splitter pillar
        (4.3, gate_center_y + 1.80, 0.26),               # Approach clutter pole (up-y)
        (4.3, gate_center_y - 1.80, 0.26),               # Approach clutter pole (down-y)
    ]
    return boxes, cylinders


def build_trap1_corner_shear(
    flow_mode: str = "lbm",
    w_inf: tuple[float, float] = (0.5, -7.6),
    dx: float = 0.10,
    lbm_steps: int = 1800,
) -> FlowWorld:
    boxes, cylinders = trap1_primitives()
    return build_world_from_primitives(
        name=f"trap1_corner_shear_{flow_mode}",
        boxes=boxes,
        cylinders=cylinders,
        w_inf=w_inf,
        start_xy=(1.6, -0.20),
        goal_xy=(11.8, -0.10),
        ref_speed=2.9,
        dx=dx,
        flow_mode=flow_mode,
        lbm_steps=lbm_steps,
        description="Trap 1: Sheltered urban alley shadow -> sudden -7.6 m/s crosswind street shear + pole.",
    )


def build_trap2_venturi_gate(
    flow_mode: str = "lbm",
    w_inf: tuple[float, float] = (6.8, -1.3),
    dx: float = 0.10,
    lbm_steps: int = 1800,
) -> FlowWorld:
    boxes, cylinders = trap2_primitives()
    return build_world_from_primitives(
        name=f"trap2_venturi_gate_{flow_mode}",
        boxes=boxes,
        cylinders=cylinders,
        w_inf=w_inf,
        start_xy=(1.4, 0.10),
        goal_xy=(12.2, 0.55),
        ref_speed=2.8,
        dx=dx,
        flow_mode=flow_mode,
        lbm_steps=lbm_steps,
        description="Trap 2: Oblique tailwind + narrow 1.50 m Venturi gate + post-gate splitter pillar.",
    )
