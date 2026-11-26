"""2D wall ridge extraction, WTLS/RANSAC line fitting, ground-truth comparison, and through-wall dielectric analysis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from common.config import C_LIGHT


@dataclass
class WallLineFit:
    """Result of weighted total least-squares / RANSAC line fitting y = k*x + b."""

    label: str
    slope_k: float
    intercept_b_cm: float
    angle_deg: float
    x_start_cm: float
    y_start_cm: float
    x_end_cm: float
    y_end_cm: float
    length_cm: float
    orth_rmse_cm: float
    y_rmse_cm: float
    n_candidates: int
    n_inliers: int
    inlier_x_cm: np.ndarray
    inlier_y_cm: np.ndarray
    inlier_weights: np.ndarray


@dataclass
class DielectricAnalysisResult:
    """Through-wall shadow attenuation, apparent range delay, and effective permittivity diagnostics."""

    y_b_unoccluded_cm: float
    y_b_occluded_cm: float
    apparent_range_shift_cm: float
    one_way_excess_delay_ns: float
    two_way_excess_delay_ns: float
    shadow_attenuation_db: float
    eps_r_first_order: float
    eps_r_snell: float
    wall_b_x_cm: np.ndarray
    wall_b_y_profile_cm: np.ndarray
    wall_b_amp_profile: np.ndarray
    occluded_x_range_cm: tuple[float, float] = (30.0, 95.0)
    y_b_search_cm: tuple[float, float] = (188.0, 238.0)
    y_b_occluded_iqr_cm: float = 0.0
    clamped_fraction_occ: float = 0.0
    clamped_fraction_left: float = 0.0
    clamped_fraction_right: float = 0.0
    left_half_shift_cm: float = 0.0
    right_half_shift_cm: float = 0.0
    left_half_shadow_db: float = 0.0
    right_half_shadow_db: float = 0.0
    left_half_eps_r_snell: float = 1.0
    dielectric_identifiable_full_zone: bool = False


def _parabolic_peak(col: np.ndarray, y_vals: np.ndarray, idx: int) -> tuple[float, float]:
    """Sub-pixel parabolic peak refinement around index `idx`."""
    if 0 < idx < col.size - 1:
        y0, y1, y2 = float(col[idx - 1]), float(col[idx]), float(col[idx + 1])
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-24:
            delta = float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5))
            dy = float(y_vals[1] - y_vals[0])
            peak_val = float(y1 - 0.25 * (y0 - y2) * delta)
            return float(y_vals[idx] + delta * dy), peak_val
    return float(y_vals[idx]), float(col[idx])


def _find_first_significant_local_peak(
    col: np.ndarray,
    y_vals: np.ndarray,
    first_peak_ratio: float = 0.45,
) -> tuple[float, float]:
    """Return `(y_peak, amp_peak)` choosing the earliest local max >= `first_peak_ratio * max(col)`."""
    max_idx = int(np.argmax(col))
    max_val = float(col[max_idx])
    if col.size < 3 or max_val <= 0.0:
        return float(y_vals[max_idx]), max_val

    local_max_mask = (col[1:-1] >= col[:-2]) & (col[1:-1] > col[2:])
    local_indices = np.flatnonzero(local_max_mask) + 1
    if local_indices.size == 0:
        return _parabolic_peak(col, y_vals, max_idx)

    thresh = first_peak_ratio * max_val
    sig_indices = local_indices[col[local_indices] >= thresh]
    chosen = int(sig_indices[0]) if sig_indices.size > 0 else max_idx
    return _parabolic_peak(col, y_vals, chosen)


def extract_wall_ridge_points(
    img_mag: np.ndarray,
    x_cm: np.ndarray,
    y_cm: np.ndarray,
    y_range_cm: tuple[float, float],
    x_range_cm: tuple[float, float] | None = None,
    rel_thresh: float = 0.20,
    select_first_significant: bool = False,
    first_peak_ratio: float = 0.75,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract ridge points `(rx_cm, ry_cm, weights)` inside a wall region of interest."""
    img = np.abs(np.asarray(img_mag, dtype=np.float64))
    y_mask = (y_cm >= y_range_cm[0]) & (y_cm <= y_range_cm[1])
    if x_range_cm is None:
        x_mask = np.ones_like(x_cm, dtype=bool)
    else:
        x_mask = (x_cm >= x_range_cm[0]) & (x_cm <= x_range_cm[1])

    y_sub = y_cm[y_mask]
    x_sub = x_cm[x_mask]
    roi = img[np.ix_(y_mask, x_mask)]
    if roi.size == 0:
        raise ValueError("Empty ROI when extracting wall ridge points")

    xs: list[float] = []
    ys: list[float] = []
    amps: list[float] = []
    for ix in range(x_sub.size):
        col = roi[:, ix]
        if select_first_significant:
            y_pk, amp_pk = _find_first_significant_local_peak(col, y_sub, first_peak_ratio)
        else:
            idx = int(np.argmax(col))
            y_pk, amp_pk = _parabolic_peak(col, y_sub, idx)
        xs.append(float(x_sub[ix]))
        ys.append(y_pk)
        amps.append(amp_pk)

    xs_arr = np.asarray(xs, dtype=np.float64)
    ys_arr = np.asarray(ys, dtype=np.float64)
    amps_arr = np.asarray(amps, dtype=np.float64)

    amp_peak = float(np.max(amps_arr)) if amps_arr.size else 0.0
    keep = amps_arr >= (rel_thresh * max(amp_peak, 1e-30))
    return xs_arr[keep], ys_arr[keep], amps_arr[keep]


def fit_line_wtls(
    x: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray | None = None,
) -> tuple[float, float, float, float]:
    """Exact Weighted Total Least Squares (orthogonal distance) line fit y = k*x + b.

    Returns `(slope_k, intercept_b, orth_rmse, y_rmse)`.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if x_arr.size < 2:
        raise ValueError("Need at least 2 points for WTLS line fit")

    if weights is None:
        w = np.ones_like(x_arr, dtype=np.float64)
    else:
        w = np.maximum(np.asarray(weights, dtype=np.float64), 1e-18)
    w_norm = w / np.sum(w)

    xm = float(np.sum(w_norm * x_arr))
    ym = float(np.sum(w_norm * y_arr))
    dx = x_arr - xm
    dy = y_arr - ym

    cxx = float(np.sum(w_norm * dx * dx))
    cxy = float(np.sum(w_norm * dx * dy))
    cyy = float(np.sum(w_norm * dy * dy))
    cov = np.array([[cxx, cxy], [cxy, cyy]], dtype=np.float64)

    eigvals, eigvecs = np.linalg.eigh(cov)
    # Normal vector corresponds to smallest eigenvalue
    nx_val, ny_val = eigvecs[:, 0]
    if ny_val < 0.0:
        nx_val, ny_val = -nx_val, -ny_val
    if abs(ny_val) < 1e-12:
        ny_val = 1e-12

    slope_k = float(-nx_val / ny_val)
    intercept_b = float(ym - slope_k * xm)

    orth_err = nx_val * dx + ny_val * dy
    y_err = y_arr - (slope_k * x_arr + intercept_b)
    orth_rmse = float(np.sqrt(np.sum(w_norm * orth_err**2)))
    y_rmse = float(np.sqrt(np.sum(w_norm * y_err**2)))
    return slope_k, intercept_b, orth_rmse, y_rmse


def fit_line_ransac_wtls(
    x: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray | None = None,
    label: str = "wall",
    inlier_thresh_cm: float = 3.0,
    n_iters: int = 400,
    seed: int = 42,
) -> WallLineFit:
    """Robust RANSAC + WTLS line fit returning slope, intercept, angle, and endpoint support."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    n_pts = x_arr.size
    if n_pts < 2:
        raise ValueError(f"Insufficient points ({n_pts}) to fit line for {label}")

    w = np.ones_like(x_arr) if weights is None else np.maximum(np.asarray(weights, dtype=np.float64), 1e-18)
    rng = np.random.default_rng(seed)

    # Bias pair sampling toward high-amplitude ridge points
    probs = w / np.sum(w)
    best_inliers = np.ones(n_pts, dtype=bool)
    best_score = -1.0

    if n_pts <= 4:
        best_inliers = np.ones(n_pts, dtype=bool)
    else:
        for _ in range(n_iters):
            i1, i2 = rng.choice(n_pts, size=2, replace=False, p=probs)
            dx = x_arr[i2] - x_arr[i1]
            dy = y_arr[i2] - y_arr[i1]
            seg_len = float(np.hypot(dx, dy))
            if seg_len < 5.0:
                continue
            nx_val = -dy / seg_len
            ny_val = dx / seg_len
            dist = np.abs(nx_val * (x_arr - x_arr[i1]) + ny_val * (y_arr - y_arr[i1]))
            inliers = dist <= inlier_thresh_cm
            score = float(np.sum(w[inliers]))
            if score > best_score and int(np.sum(inliers)) >= 2:
                best_score = score
                best_inliers = inliers

    in_x = x_arr[best_inliers]
    in_y = y_arr[best_inliers]
    in_w = w[best_inliers]

    k, b, orth_rmse, y_rmse = fit_line_wtls(in_x, in_y, in_w)
    angle_deg = float(np.rad2deg(np.arctan(k)))

    # Project endpoints onto fitted line across contiguous inlier x-span
    x_start = float(np.min(in_x))
    x_end = float(np.max(in_x))
    y_start = float(k * x_start + b)
    y_end = float(k * x_end + b)
    length_cm = float(np.hypot(x_end - x_start, y_end - y_start))

    return WallLineFit(
        label=label,
        slope_k=k,
        intercept_b_cm=b,
        angle_deg=angle_deg,
        x_start_cm=x_start,
        y_start_cm=y_start,
        x_end_cm=x_end,
        y_end_cm=y_end,
        length_cm=length_cm,
        orth_rmse_cm=orth_rmse,
        y_rmse_cm=y_rmse,
        n_candidates=n_pts,
        n_inliers=int(np.sum(best_inliers)),
        inlier_x_cm=in_x,
        inlier_y_cm=in_y,
        inlier_weights=in_w,
    )


def compare_walls_to_ground_truth(
    fit_a: WallLineFit,
    fit_b: WallLineFit,
) -> dict[str, Any]:
    """Compare fitted Wall A and Wall B lines against Fig 5(b) physical ground truth.

    Ground truth (Fig 5(b)):
    - Wall A front surface: (25, 37) -> (106, 56) cm, thickness 10.5 cm
    - Wall B front surface: y = 200 cm, x in [-20, 140] cm, thickness 35 cm
    """
    gt_a_k = (56.0 - 37.0) / (106.0 - 25.0)
    gt_a_b = 37.0 - gt_a_k * 25.0
    gt_a_angle = float(np.rad2deg(np.arctan(gt_a_k)))
    gt_a_mid_x = 0.5 * (25.0 + 106.0)
    gt_a_mid_y = gt_a_k * gt_a_mid_x + gt_a_b
    est_a_mid_y = fit_a.slope_k * gt_a_mid_x + fit_a.intercept_b_cm
    # Signed normal offset relative to GT front surface (+ means deeper into wall)
    a_mid_normal_err_cm = float((est_a_mid_y - gt_a_mid_y) * np.cos(np.arctan(gt_a_k)))

    gt_b_y = 200.0
    gt_b_mid_x = 60.0
    est_b_mid_y = fit_b.slope_k * gt_b_mid_x + fit_b.intercept_b_cm

    return {
        "wall_a": {
            "gt_start_cm": [25.0, 37.0],
            "gt_end_cm": [106.0, 56.0],
            "gt_slope_k": gt_a_k,
            "gt_intercept_b_cm": gt_a_b,
            "gt_angle_deg": gt_a_angle,
            "est_slope_k": fit_a.slope_k,
            "est_intercept_b_cm": fit_a.intercept_b_cm,
            "est_angle_deg": fit_a.angle_deg,
            "est_start_cm": [fit_a.x_start_cm, fit_a.y_start_cm],
            "est_end_cm": [fit_a.x_end_cm, fit_a.y_end_cm],
            "angle_error_deg": float(fit_a.angle_deg - gt_a_angle),
            "mid_y_error_cm": float(est_a_mid_y - gt_a_mid_y),
            "mid_normal_offset_cm": a_mid_normal_err_cm,
            "start_x_error_cm": float(fit_a.x_start_cm - 25.0),
            "end_x_error_cm": float(fit_a.x_end_cm - 106.0),
            "orth_rmse_cm": fit_a.orth_rmse_cm,
        },
        "wall_b": {
            "gt_y_cm": gt_b_y,
            "gt_angle_deg": 0.0,
            "est_slope_k": fit_b.slope_k,
            "est_intercept_b_cm": fit_b.intercept_b_cm,
            "est_angle_deg": fit_b.angle_deg,
            "angle_error_deg": float(fit_b.angle_deg),
            "mid_y_error_cm": float(est_b_mid_y - gt_b_y),
            "orth_rmse_cm": fit_b.orth_rmse_cm,
        },
    }


def analyze_through_wall_dielectric(
    img_mag: np.ndarray,
    x_cm: np.ndarray,
    y_cm: np.ndarray,
    wall_a_angle_deg: float = 13.204,
    d_a_cm: float = 10.5,
    y_b_search_cm: tuple[float, float] = (188.0, 238.0),
    unoccluded_x_ranges: tuple[tuple[float, float], tuple[float, float]] = ((-15.0, 15.0), (115.0, 135.0)),
    occluded_x_range: tuple[float, float] = (30.0, 95.0),
) -> DielectricAnalysisResult:
    """Quantify Back Wall B shadow attenuation, apparent range shift, and permittivity diagnostics.

    Uses the FULL geometric shadow span `occluded_x_range` (default `[30, 95]` cm, or derived from
    fitted Wall A endpoints) and a wide unclipped search window `y_b_search_cm=(188, 238)` cm so
    ridge peaks are never pinned at search bounds. Also reports left-half vs right-half shadow
    statistics to diagnose diffraction/multipath competition behind the finite tilted Wall A.
    """
    img = np.abs(np.asarray(img_mag, dtype=np.float64))
    y_mask = (y_cm >= y_b_search_cm[0]) & (y_cm <= y_b_search_cm[1])
    y_sub = y_cm[y_mask]
    roi_b = img[y_mask, :]

    y_prof = np.zeros(x_cm.size, dtype=np.float64)
    a_prof = np.zeros(x_cm.size, dtype=np.float64)
    for ix in range(x_cm.size):
        col = roi_b[:, ix]
        y_pk, a_pk = _find_first_significant_local_peak(col, y_sub, first_peak_ratio=0.78)
        y_prof[ix] = y_pk
        a_prof[ix] = a_pk

    unocc_mask = (
        ((x_cm >= unoccluded_x_ranges[0][0]) & (x_cm <= unoccluded_x_ranges[0][1]))
        | ((x_cm >= unoccluded_x_ranges[1][0]) & (x_cm <= unoccluded_x_ranges[1][1]))
    )
    occ_mask = (x_cm >= occluded_x_range[0]) & (x_cm <= occluded_x_range[1])

    y_unocc = float(np.median(y_prof[unocc_mask]))
    y_occ_vals = y_prof[occ_mask]
    y_occ = float(np.median(y_occ_vals))
    y_occ_iqr = float(np.percentile(y_occ_vals, 75) - np.percentile(y_occ_vals, 25)) if y_occ_vals.size else 0.0
    amp_unocc = float(np.mean(a_prof[unocc_mask]))
    amp_occ = float(np.mean(a_prof[occ_mask]))

    clamped_mask = (y_occ_vals <= y_b_search_cm[0] + 0.5) | (y_occ_vals >= y_b_search_cm[1] - 0.5)
    clamped_frac = float(np.mean(clamped_mask)) if y_occ_vals.size else 0.0

    signed_shift_cm = float(y_occ - y_unocc)
    delta_y_cm = max(0.0, signed_shift_cm)
    one_way_delay_ns = (delta_y_cm / 100.0) / C_LIGHT * 1e9
    two_way_delay_ns = 2.0 * one_way_delay_ns
    shadow_db = float(20.0 * np.log10(max(amp_occ / max(amp_unocc, 1e-30), 1e-12)))

    theta = np.deg2rad(wall_a_angle_deg)
    cos_t = float(np.cos(theta))
    sin_t = float(np.sin(theta))
    eps_r_first = float((1.0 + (delta_y_cm * cos_t) / max(d_a_cm, 1e-6)) ** 2)
    eps_r_snell = float(((delta_y_cm / max(d_a_cm, 1e-6)) + cos_t) ** 2 + sin_t**2)

    # Spatial heterogeneity diagnostic: split full shadow into left-half vs right-half
    x_mid = 0.5 * (occluded_x_range[0] + occluded_x_range[1])
    left_mask = (x_cm >= occluded_x_range[0]) & (x_cm <= x_mid)
    right_mask = (x_cm > x_mid) & (x_cm <= occluded_x_range[1])
    left_vals = y_prof[left_mask]
    right_vals = y_prof[right_mask]
    y_left = float(np.median(left_vals)) if left_vals.size else y_occ
    y_right = float(np.median(right_vals)) if right_vals.size else y_occ
    clamped_left = (
        float(np.mean((left_vals <= y_b_search_cm[0] + 0.5) | (left_vals >= y_b_search_cm[1] - 0.5)))
        if left_vals.size
        else 0.0
    )
    clamped_right = (
        float(np.mean((right_vals <= y_b_search_cm[0] + 0.5) | (right_vals >= y_b_search_cm[1] - 0.5)))
        if right_vals.size
        else 0.0
    )
    left_shift = float(y_left - y_unocc)
    right_shift = float(y_right - y_unocc)
    left_shadow_db = float(
        20.0 * np.log10(max(float(np.mean(a_prof[left_mask])) / max(amp_unocc, 1e-30), 1e-12))
    ) if np.any(left_mask) else shadow_db
    right_shadow_db = float(
        20.0 * np.log10(max(float(np.mean(a_prof[right_mask])) / max(amp_unocc, 1e-30), 1e-12))
    ) if np.any(right_mask) else shadow_db
    left_eps_snell = float(((max(0.0, left_shift) / max(d_a_cm, 1e-6)) + cos_t) ** 2 + sin_t**2)
    # Full-zone dielectric shift is reliably identifiable only when shift > 2 cm and dispersion is bounded
    identifiable = bool((signed_shift_cm > 2.0) and (y_occ_iqr < 12.0) and (clamped_frac < 0.10))

    return DielectricAnalysisResult(
        y_b_unoccluded_cm=y_unocc,
        y_b_occluded_cm=y_occ,
        apparent_range_shift_cm=signed_shift_cm,
        one_way_excess_delay_ns=float(one_way_delay_ns),
        two_way_excess_delay_ns=float(two_way_delay_ns),
        shadow_attenuation_db=shadow_db,
        eps_r_first_order=eps_r_first,
        eps_r_snell=eps_r_snell,
        wall_b_x_cm=x_cm.copy(),
        wall_b_y_profile_cm=y_prof,
        wall_b_amp_profile=a_prof,
        occluded_x_range_cm=(float(occluded_x_range[0]), float(occluded_x_range[1])),
        y_b_search_cm=(float(y_b_search_cm[0]), float(y_b_search_cm[1])),
        y_b_occluded_iqr_cm=y_occ_iqr,
        clamped_fraction_occ=clamped_frac,
        clamped_fraction_left=clamped_left,
        clamped_fraction_right=clamped_right,
        left_half_shift_cm=left_shift,
        right_half_shift_cm=right_shift,
        left_half_shadow_db=left_shadow_db,
        right_half_shadow_db=right_shadow_db,
        left_half_eps_r_snell=left_eps_snell,
        dielectric_identifiable_full_zone=identifiable,
    )


def compute_through_wall_delay_map_s(
    q_xyz_m: np.ndarray,
    tx_xyz_m: np.ndarray,
    rx_xyz_m: np.ndarray,
    eps_r: float = 4.0,
    wall_a_p1_m: tuple[float, float] = (0.25, 0.37),
    wall_a_p2_m: tuple[float, float] = (1.06, 0.56),
    d_a_m: float = 0.105,
    smooth_taper: bool = True,
) -> np.ndarray:
    """First-order ray-segment intersection delay Delta_tau(q; j, k) through Wall A.

    For each Tx->q and Rx->q segment that crosses the Wall A front-surface segment AND ends
    behind Wall A, adds the one-way excess dielectric delay:
      Delta_tau_1way = d_a_m * (sqrt(eps_r - sin^2(theta_inc)) - cos(theta_inc)) / c
    Returns `(M, P)` excess two-way delay in seconds (to add to vacuum tau_s).
    """
    if eps_r <= 1.0:
        return np.zeros((tx_xyz_m.shape[0], q_xyz_m.shape[0]), dtype=np.float64)

    ax, ay = wall_a_p1_m
    bx, by = wall_a_p2_m
    abx = bx - ax
    aby = by - ay
    ab_len = float(np.hypot(abx, aby))
    # Wall unit normal pointing into +y (toward Back Wall B)
    nx_w = -aby / ab_len
    ny_w = abx / ab_len

    qx = q_xyz_m[None, :, 0]  # (1, P)
    qy = q_xyz_m[None, :, 1]

    def _one_way_excess(ant_xyz: np.ndarray) -> np.ndarray:
        px = ant_xyz[:, 0:1]  # (M, 1)
        py = ant_xyz[:, 1:2]
        dx = qx - px  # (M, P)
        dy = qy - py
        denom = dx * aby - dy * abx
        safe_denom = np.where(np.abs(denom) > 1e-12, denom, 1e-12)
        apx = ax - px
        apy = ay - py
        t_ray = (apx * aby - apy * abx) / safe_denom
        u_wall = (apx * dy - apy * dx) / safe_denom

        if smooth_taper:
            # Smooth edge windows prevent discontinuous phase jumps across Wall A endpoints
            w_u = np.clip(np.minimum(u_wall, 1.0 - u_wall) / 0.05, 0.0, 1.0)
            # Ramp smoothly from front surface t_ray=1 down to t_ray ~ 0.90 (after passing slab)
            w_t = np.where(t_ray > 0.0, np.clip((1.0 - t_ray) / 0.12, 0.0, 1.0), 0.0)
            w_hit = np.where(np.abs(denom) > 1e-12, w_u * w_t, 0.0)
        else:
            hit = (
                (np.abs(denom) > 1e-12)
                & (t_ray > 0.0)
                & (t_ray < 0.95)
                & (u_wall >= 0.0)
                & (u_wall <= 1.0)
            )
            w_hit = hit.astype(np.float64)

        seg_len = np.hypot(dx, dy)
        cos_inc = np.abs(dx * nx_w + dy * ny_w) / np.maximum(seg_len, 1e-9)
        cos_inc = np.clip(cos_inc, 0.30, 1.0)
        sin_sq = np.maximum(0.0, 1.0 - cos_inc**2)
        dt_1way = d_a_m * (np.sqrt(np.maximum(eps_r - sin_sq, 1e-6)) - cos_inc) / C_LIGHT
        return w_hit * dt_1way

    return _one_way_excess(tx_xyz_m) + _one_way_excess(rx_xyz_m)
