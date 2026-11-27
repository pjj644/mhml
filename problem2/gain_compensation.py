"""Physics-driven far-range gain compensation, AGC/SEC baselines, metrics, and optimization."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from common.config import C_LIGHT


@dataclass(frozen=True)
class GainParams:
    """Parameters for the 3-part physics-driven range gain function G(r).

    G(r) = (r / r0_m)**gamma
           * exp(beta_per_m * max(0, r - r_cut_m))
           / (1 + (r / r_max_m)**p)
    """

    r0_m: float = 0.50
    gamma: float = 1.35
    beta_per_m: float = 1.10
    r_cut_m: float = 0.75
    r_max_m: float = 2.40
    p: float = 6.0
    r_min_m: float = 0.15

    def to_dict(self) -> dict[str, Any]:
        """Serialize parameters with explicit SI (m) and cm units for cross-module reuse."""
        d = asdict(self)
        d.update(
            {
                "r0_cm": self.r0_m * 100.0,
                "beta_per_cm": self.beta_per_m / 100.0,
                "r_cut_cm": self.r_cut_m * 100.0,
                "r_max_cm": self.r_max_m * 100.0,
                "r_min_cm": self.r_min_m * 100.0,
                "formula": (
                    "G(r) = (r/r0)**gamma * exp(beta * max(0, r - r_cut)) "
                    "/ (1 + (r/r_max)**p)"
                ),
            }
        )
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GainParams:
        """Load GainParams from dictionary (supports either *_m or *_cm keys)."""
        r0_m = float(data["r0_m"]) if "r0_m" in data else float(data.get("r0_cm", 50.0)) / 100.0
        beta_per_m = (
            float(data["beta_per_m"])
            if "beta_per_m" in data
            else float(data.get("beta_per_cm", 0.011)) * 100.0
        )
        r_cut_m = (
            float(data["r_cut_m"])
            if "r_cut_m" in data
            else float(data.get("r_cut_cm", 75.0)) / 100.0
        )
        r_max_m = (
            float(data["r_max_m"])
            if "r_max_m" in data
            else float(data.get("r_max_cm", 240.0)) / 100.0
        )
        r_min_m = (
            float(data["r_min_m"])
            if "r_min_m" in data
            else float(data.get("r_min_cm", 15.0)) / 100.0
        )
        return cls(
            r0_m=r0_m,
            gamma=float(data.get("gamma", 1.35)),
            beta_per_m=beta_per_m,
            r_cut_m=r_cut_m,
            r_max_m=r_max_m,
            p=float(data.get("p", 6.0)),
            r_min_m=r_min_m,
        )


def save_gain_params(
    params: GainParams,
    out_path: str | Path,
    extra_metrics: dict[str, Any] | None = None,
) -> Path:
    """Export gain parameters (and optional optimization metrics) to JSON."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = params.to_dict()
    if extra_metrics is not None:
        payload["metrics"] = extra_metrics
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def load_gain_params(in_path: str | Path) -> GainParams:
    """Load GainParams from a JSON file."""
    data = json.loads(Path(in_path).read_text(encoding="utf-8"))
    return GainParams.from_dict(data)


def compute_none_gain(r_m: np.ndarray | float) -> np.ndarray:
    """No-gain baseline: G(r) = 1."""
    r_arr = np.asarray(r_m, dtype=np.float64)
    return np.ones_like(r_arr, dtype=np.float64)


def compute_sec_gain(
    r_m: np.ndarray | float,
    params: GainParams | None = None,
) -> np.ndarray:
    """Pure Geometric Spherical Expansion Compensation (SEC): (r / r0)**gamma with beta = 0."""
    cfg = params if params is not None else GainParams()
    r_eff = np.maximum(np.asarray(r_m, dtype=np.float64), cfg.r_min_m)
    return (r_eff / cfg.r0_m) ** cfg.gamma


def compute_physics_gain(
    r_m: np.ndarray | float,
    params: GainParams | None = None,
) -> np.ndarray:
    """3-part physics-driven gain function G(r) combining spreading, wall loss, and noise rolloff."""
    cfg = params if params is not None else GainParams()
    r_eff = np.maximum(np.asarray(r_m, dtype=np.float64), cfg.r_min_m)
    spherical = (r_eff / cfg.r0_m) ** cfg.gamma
    through_wall = np.exp(cfg.beta_per_m * np.maximum(0.0, r_eff - cfg.r_cut_m))
    noise_rolloff = 1.0 / (1.0 + (r_eff / cfg.r_max_m) ** cfg.p)
    return spherical * through_wall * noise_rolloff


def compute_agc_range_gain(
    mf_upsampled: np.ndarray,
    tau0_sys_s: float,
    upsample: int,
    fs: float,
    r_grid_m: np.ndarray | None = None,
    window_m: float = 0.30,
    eps_rel: float = 0.05,
    max_gain: float = 25.0,
    r0_m: float = 0.50,
    r_min_m: float = 0.15,
    near_deadzone_m: float = 0.25,
    near_transition_m: float = 0.10,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Sliding-Window Adaptive Gain Control (AGC) curve G_AGC(r) from trace power.

    Parameters
    ----------
    mf_upsampled : ndarray of shape (..., N_up)
        Analytic matched-filter signals across survey positions and channels.
    tau0_sys_s : float
        Calibrated system zero delay offset (seconds).
    upsample : int
        Upsampling factor relative to FS.
    fs : float
        Sampling rate (Hz).
    r_grid_m : ndarray, optional
        One-way range axis (meters). Defaults to 0.05..2.60 m in 0.01 m steps.

    Returns
    -------
    r_grid_m : ndarray (M,)
    agc_gain : ndarray (M,) normalized so G_AGC(r0_m) == 1.0 (clamped to [0.1, max_gain]).
    """
    if r_grid_m is None:
        r_grid_m = np.linspace(0.05, 2.60, 256, dtype=np.float64)
    else:
        r_grid_m = np.asarray(r_grid_m, dtype=np.float64)

    n_up = mf_upsampled.shape[-1]
    tau_s = tau0_sys_s + 2.0 * r_grid_m / C_LIGHT
    idx = np.rint(tau_s * (fs * upsample)).astype(np.int64) % n_up
    flat = mf_upsampled.reshape(-1, n_up)
    # Mean squared magnitude across all traces at each range bin
    power_r = np.mean(np.abs(flat[:, idx]) ** 2, axis=0)

    dr = float(np.median(np.diff(r_grid_m))) if r_grid_m.size > 1 else 0.01
    win_bins = max(3, int(round(window_m / max(dr, 1e-4))))
    if win_bins % 2 == 0:
        win_bins += 1
    kernel = np.hanning(win_bins + 2)[1:-1]
    kernel /= np.sum(kernel)

    pad = win_bins // 2
    power_pad = np.pad(power_r, (pad, pad), mode="edge")
    smooth_power = np.convolve(power_pad, kernel, mode="valid")
    rms_r = np.sqrt(np.maximum(smooth_power, 0.0))

    rms_ref = float(np.max(rms_r)) + 1e-30
    raw_gain = 1.0 / np.maximum(rms_r, eps_rel * rms_ref)

    # Normalize to 1.0 at r0_m for fair amplitude comparison with G(r)
    g_at_r0 = float(np.interp(r0_m, r_grid_m, raw_gain))
    agc_gain = raw_gain / max(g_at_r0, 1e-30)
    agc_gain[r_grid_m < r_min_m] = float(np.interp(r_min_m, r_grid_m, agc_gain))
    # Smoothly clamp near-field antenna coupling dead zone (r < near_deadzone_m) to <= 1.0 with
    # a raised-cosine blend over [near_deadzone_m, near_deadzone_m + near_transition_m] (V3-H3b)
    # so residual DW noise is never amplified and no abrupt cliff appears at r = 25 cm.
    if near_deadzone_m > 0.0:
        g_clamped = np.minimum(agc_gain, 1.0)
        if near_transition_m > 0.0:
            t_ramp = np.clip((r_grid_m - near_deadzone_m) / near_transition_m, 0.0, 1.0)
            w_ramp = 0.5 * (1.0 - np.cos(np.pi * t_ramp))
            agc_gain = np.where(
                r_grid_m < near_deadzone_m,
                g_clamped,
                np.where(
                    r_grid_m <= near_deadzone_m + near_transition_m,
                    (1.0 - w_ramp) * g_clamped + w_ramp * agc_gain,
                    agc_gain,
                ),
            )
        else:
            agc_gain = np.where(r_grid_m < near_deadzone_m, g_clamped, agc_gain)
    agc_gain = np.clip(agc_gain, 0.1, max_gain)
    return r_grid_m, agc_gain


def compute_gain_curve(
    r_m: np.ndarray | float,
    mode: str = "physics",
    params: GainParams | None = None,
    agc_table: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Unified dispatcher for gain modes: 'none', 'sec', 'agc', 'physics'."""
    key = mode.strip().lower()
    r_arr = np.asarray(r_m, dtype=np.float64)
    if key == "none":
        return compute_none_gain(r_arr)
    if key == "sec":
        return compute_sec_gain(r_arr, params=params)
    if key == "physics":
        return compute_physics_gain(r_arr, params=params)
    if key == "agc":
        if agc_table is None:
            raise ValueError("agc_table=(r_grid_m, agc_gain) must be provided for mode='agc'")
        r_grid, g_grid = agc_table
        return np.interp(r_arr, r_grid, g_grid, left=float(g_grid[0]), right=float(g_grid[-1]))
    raise ValueError(f"Unknown gain mode {mode!r}; expected 'none', 'sec', 'agc', or 'physics'")


def build_blind_wall_roi_masks(
    img_baseline: np.ndarray,
    x_cm: np.ndarray,
    y_cm: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Construct data-driven (zero-ground-truth) ROI masks purely from the uncompensated G=1 image.

    Strategy:
    1. Near-field foreground zone (`y in [15, 115] cm`): locate strong foreground pixels
       (>= 25% of near peak) to estimate the near-wall footprint `[x_a_lo, x_a_hi]` and
       per-x ridge envelope `y_a(x)` without any Fig 5(b) prior.
    2. Far-field back-wall zone (`y >= max(145, y_a_hi + 55) cm` and `<= y_max - 8 cm`):
       use the horizontal 70th-percentile energy profile across x (which suppresses localized
       cavity clutter while preserving horizontally continuous planar walls) to detect `y_b_est`.
    3. Define cavity clutter, near-wall sidelobe band, shadow/wing partitions, and far noise
       relative solely to the detected `(x_a_lo, x_a_hi, y_a_lo, y_a_hi, y_b_est)`.
    """
    img = np.abs(np.asarray(img_baseline, dtype=np.float64))
    xx, yy = np.meshgrid(x_cm, y_cm)
    y_max = float(y_cm[-1])

    # Step 1: Blind near-wall detection in y in [15, 115] cm
    near_y_mask = (y_cm >= 15.0) & (y_cm <= 115.0)
    near_roi = img[near_y_mask, :]
    near_y = y_cm[near_y_mask]
    near_peak = float(np.max(near_roi)) if near_roi.size else 1e-18
    col_max_near = np.max(near_roi, axis=0)
    col_arg_near = np.argmax(near_roi, axis=0)
    active_x = col_max_near >= (0.25 * max(near_peak, 1e-18))

    if int(np.count_nonzero(active_x)) >= 5:
        x_act = x_cm[active_x]
        y_act = near_y[col_arg_near[active_x]]
        x_a_lo = float(np.percentile(x_act, 3))
        x_a_hi = float(np.percentile(x_act, 97))
        # Fit simple linear trend y_a(x) across detected near ridge for tight band
        w_act = col_max_near[active_x] ** 2
        w_sum = float(np.sum(w_act)) + 1e-18
        xm = float(np.sum(w_act * x_act) / w_sum)
        ym = float(np.sum(w_act * y_act) / w_sum)
        denom = float(np.sum(w_act * (x_act - xm) ** 2))
        slope_a = float(np.sum(w_act * (x_act - xm) * (y_act - ym)) / denom) if denom > 1e-6 else 0.0
        slope_a = float(np.clip(slope_a, -0.6, 0.6))
        y_a_line = ym + slope_a * (xx - xm)
        y_a_hi = float(np.percentile(y_act, 95)) + 8.0
    else:
        x_a_lo, x_a_hi = float(np.percentile(x_cm, 20)), float(np.percentile(x_cm, 80))
        y_a_line = np.full_like(xx, 50.0)
        y_a_hi = 72.0

    # Step 2: Blind far-wall detection via cross-x 70th percentile profile (rejects localized clutter)
    far_y_lo = max(145.0, min(y_a_hi + 55.0, y_max - 50.0))
    far_y_hi = min(y_max - 8.0, 240.0)
    far_y_mask = (y_cm >= far_y_lo) & (y_cm <= far_y_hi)
    far_y = y_cm[far_y_mask]
    far_roi = img[far_y_mask, :]
    if far_roi.size > 0:
        # 70th percentile across x highlights horizontally extended wall over localized ghosts
        horiz_prof = np.quantile(far_roi, 0.70, axis=1)
        # Weight slightly by (y / 1.5 m) so severe uncompensated spreading does not bias to cavity clutter
        horiz_score = horiz_prof * np.maximum(far_y / 150.0, 1.0) ** 1.5
        y_b_est = float(far_y[int(np.argmax(horiz_score))])
    else:
        y_b_est = 200.0

    mask_a = (
        (xx >= x_a_lo - 5.0)
        & (xx <= x_a_hi + 5.0)
        & (yy >= y_a_line - 12.0)
        & (yy <= y_a_line + 18.0)
    )
    b_lo = max(far_y_lo, y_b_est - 20.0)
    b_hi = min(y_max - 4.0, y_b_est + 28.0)
    mask_b = (yy >= b_lo) & (yy <= b_hi)

    wing_left = x_a_lo - 8.0
    wing_right = x_a_hi + 8.0
    mask_b_wings = mask_b & ((xx <= wing_left) | (xx >= wing_right))
    if not np.any(mask_b_wings):
        mask_b_wings = mask_b & ((xx <= float(np.percentile(x_cm, 20))) | (xx >= float(np.percentile(x_cm, 80))))
    mask_b_occluded = mask_b & (xx >= x_a_lo + 5.0) & (xx <= x_a_hi - 5.0)
    if not np.any(mask_b_occluded):
        mask_b_occluded = mask_b

    clut_lo = min(y_a_hi + 18.0, b_lo - 25.0)
    clut_hi = max(clut_lo + 20.0, b_lo - 10.0)
    mask_clutter = (
        (xx >= float(x_cm[0]) + 5.0)
        & (xx <= float(x_cm[-1]) - 5.0)
        & (yy >= clut_lo)
        & (yy <= clut_hi)
    )
    sl_lo = y_a_hi + 8.0
    sl_hi = min(sl_lo + 52.0, b_lo - 15.0)
    mask_sidelobe_a = (
        (xx >= x_a_lo - 5.0)
        & (xx <= x_a_hi + 5.0)
        & (yy >= sl_lo)
        & (yy <= sl_hi)
    )
    far_noise_lo = min(y_max - 8.0, max(b_hi + 4.0, y_max - 10.0))
    mask_far_noise = (yy >= far_noise_lo) & (yy <= y_max)

    masks = {
        "wall_a": mask_a,
        "wall_b": mask_b,
        "wall_b_wings": mask_b_wings,
        "wall_b_occluded": mask_b_occluded,
        "clutter": mask_clutter,
        "sidelobe_a": mask_sidelobe_a,
        "far_noise": mask_far_noise,
    }
    meta = {
        "x_a_span_cm": [x_a_lo, x_a_hi],
        "y_a_hi_cm": y_a_hi,
        "y_b_est_cm": y_b_est,
        "wall_b_y_span_cm": [b_lo, b_hi],
        "clutter_y_span_cm": [clut_lo, clut_hi],
        "far_noise_y_span_cm": [far_noise_lo, y_max],
    }
    return masks, meta


def _wall_a_front_y_cm(x_cm: np.ndarray) -> np.ndarray:
    """Fig 5(b) ground-truth front surface y(x) for post-hoc evaluation ONLY: (25, 37) -> (106, 56) cm."""
    slope = (56.0 - 37.0) / (106.0 - 25.0)
    return 37.0 + slope * (x_cm - 25.0)


def build_wall_roi_masks(
    x_cm: np.ndarray,
    y_cm: np.ndarray,
    wall_a_x_span: tuple[float, float] = (20.0, 110.0),
    wall_a_dy_span: tuple[float, float] = (-8.0, 18.0),
    wall_b_y_span: tuple[float, float] = (186.0, 238.0),
    clutter_y_span: tuple[float, float] = (95.0, 175.0),
    sidelobe_a_y_span: tuple[float, float] = (78.0, 130.0),
    far_noise_y_span: tuple[float, float] = (242.0, 250.0),
) -> dict[str, np.ndarray]:
    """Construct post-hoc Fig 5(b) evaluation masks (NEVER used inside `optimize_gain_params`)."""
    xx, yy = np.meshgrid(x_cm, y_cm)
    y_a_gt = _wall_a_front_y_cm(xx)
    dy_a = yy - y_a_gt

    mask_a = (
        (xx >= wall_a_x_span[0])
        & (xx <= wall_a_x_span[1])
        & (dy_a >= wall_a_dy_span[0])
        & (dy_a <= wall_a_dy_span[1])
    )
    mask_b = (yy >= wall_b_y_span[0]) & (yy <= wall_b_y_span[1])
    mask_b_wings = mask_b & ((xx <= 15.0) | (xx >= 115.0))
    mask_b_occluded = mask_b & (xx >= 35.0) & (xx <= 95.0)
    mask_clutter = (
        (xx >= -15.0)
        & (xx <= 135.0)
        & (yy >= clutter_y_span[0])
        & (yy <= clutter_y_span[1])
    )
    mask_sidelobe_a = (
        (xx >= 15.0)
        & (xx <= 115.0)
        & (yy >= sidelobe_a_y_span[0])
        & (yy <= sidelobe_a_y_span[1])
    )
    mask_far_noise = (yy >= far_noise_y_span[0]) & (yy <= far_noise_y_span[1])
    return {
        "wall_a": mask_a,
        "wall_b": mask_b,
        "wall_b_wings": mask_b_wings,
        "wall_b_occluded": mask_b_occluded,
        "clutter": mask_clutter,
        "sidelobe_a": mask_sidelobe_a,
        "far_noise": mask_far_noise,
    }


def _top_quantile_mean(vals: np.ndarray, q: float = 0.90) -> float:
    """Mean of samples at or above quantile `q` (focuses on ridge/mainlobe within ROI)."""
    if vals.size == 0:
        return 0.0
    thresh = float(np.quantile(vals, q))
    sel = vals[vals >= thresh]
    return float(np.mean(sel)) if sel.size > 0 else float(np.mean(vals))


def evaluate_wall_image_metrics(
    img_mag: np.ndarray,
    x_cm: np.ndarray,
    y_cm: np.ndarray,
    baseline_sidelobe_a_rel_db: float | None = None,
    masks: dict[str, np.ndarray] | None = None,
    ref_clutter_rms: float | None = None,
) -> dict[str, float]:
    """Compute quantitative 2D wall imaging metrics for gain ablation and optimization.

    Metrics:
    - Back/Front Wall Amplitude Ratio (peak & top-10% ridge mean, linear and dB)
    - Back Wall SCR (dB): 20 * log10(peak_B / clutter_rms) and top10 version
    - Back Wall CNR (linear & dB): (mean_top10_B - clutter_mean) / clutter_std
    - Front Wall Sidelobe Level & Rise (dB) relative to Wall A peak
    - Far-range noise relative level (dB) and through-wall shadow attenuation (dB)
    """
    img = np.abs(np.asarray(img_mag, dtype=np.float64))
    if masks is None:
        masks = build_wall_roi_masks(x_cm, y_cm)

    eps = 1e-18
    vals_a = img[masks["wall_a"]]
    vals_b = img[masks["wall_b"]]
    vals_b_wings = img[masks["wall_b_wings"]]
    vals_b_occ = img[masks["wall_b_occluded"]]
    vals_clutter = img[masks["clutter"]]
    vals_sl_a = img[masks["sidelobe_a"]]
    vals_far = img[masks["far_noise"]]

    peak_a = float(np.max(vals_a)) if vals_a.size else eps
    peak_b = float(np.max(vals_b)) if vals_b.size else eps
    peak_b_occ = float(np.max(vals_b_occ)) if vals_b_occ.size else eps
    top10_a = _top_quantile_mean(vals_a, 0.90)
    top10_b = _top_quantile_mean(vals_b, 0.90)
    top10_b_wings = _top_quantile_mean(vals_b_wings, 0.90)
    top10_b_occ = _top_quantile_mean(vals_b_occ, 0.90)

    clutter_rms = float(np.sqrt(np.mean(vals_clutter**2))) if vals_clutter.size else eps
    clutter_mean = float(np.mean(vals_clutter)) if vals_clutter.size else 0.0
    clutter_std = float(np.std(vals_clutter)) if vals_clutter.size else eps

    sl_a_rms = float(np.sqrt(np.mean(vals_sl_a**2))) if vals_sl_a.size else eps
    far_rms = float(np.sqrt(np.mean(vals_far**2))) if vals_far.size else eps

    ba_ratio_peak = peak_b / max(peak_a, eps)
    ba_ratio_occ = peak_b_occ / max(peak_a, eps)
    ba_ratio_top10 = top10_b / max(top10_a, eps)

    clut_denom = float(ref_clutter_rms) if (ref_clutter_rms is not None and ref_clutter_rms > 0.0) else clutter_rms
    scr_b_db = float(20.0 * np.log10(max(peak_b / max(clut_denom, eps), 1e-12)))
    scr_b_occ_db = float(20.0 * np.log10(max(peak_b_occ / max(clut_denom, eps), 1e-12)))
    scr_b_top10_db = float(20.0 * np.log10(max(top10_b / max(clut_denom, eps), 1e-12)))

    cnr_b = max((top10_b - clutter_mean) / max(clutter_std, eps), 1e-6)
    cnr_b_db = float(20.0 * np.log10(cnr_b))
    cnr_b_occ = max((top10_b_occ - clutter_mean) / max(clutter_std, eps), 1e-6)
    cnr_b_occ_db = float(20.0 * np.log10(cnr_b_occ))

    sidelobe_a_rel_db = float(20.0 * np.log10(max(sl_a_rms / max(peak_a, eps), 1e-12)))
    sidelobe_rise_a_db = (
        float(sidelobe_a_rel_db - baseline_sidelobe_a_rel_db)
        if baseline_sidelobe_a_rel_db is not None
        else 0.0
    )
    far_noise_rel_db = float(20.0 * np.log10(max(far_rms / max(peak_b, eps), 1e-12)))
    shadow_attenuation_db = float(
        20.0 * np.log10(max(top10_b_occ / max(top10_b_wings, eps), 1e-12))
    )

    return {
        "peak_A": peak_a,
        "peak_B": peak_b,
        "peak_B_occ": peak_b_occ,
        "top10_A": top10_a,
        "top10_B": top10_b,
        "top10_B_occ": top10_b_occ,
        "ba_ratio_peak": float(ba_ratio_peak),
        "ba_ratio_peak_db": float(20.0 * np.log10(max(ba_ratio_peak, 1e-12))),
        "ba_ratio_occ": float(ba_ratio_occ),
        "ba_ratio_occ_db": float(20.0 * np.log10(max(ba_ratio_occ, 1e-12))),
        "ba_ratio_top10": float(ba_ratio_top10),
        "ba_ratio_top10_db": float(20.0 * np.log10(max(ba_ratio_top10, 1e-12))),
        "scr_B_db": scr_b_db,
        "scr_B_occ_db": scr_b_occ_db,
        "scr_B_top10_db": scr_b_top10_db,
        "cnr_B": float(cnr_b),
        "cnr_B_db": cnr_b_db,
        "cnr_B_occ_db": cnr_b_occ_db,
        "sidelobe_A_rel_db": sidelobe_a_rel_db,
        "sidelobe_rise_A_db": sidelobe_rise_a_db,
        "far_noise_rel_db": far_noise_rel_db,
        "shadow_attenuation_db": shadow_attenuation_db,
        "clutter_rms": clutter_rms,
    }


def optimize_gain_params(
    render_image_fn: Callable[[GainParams], np.ndarray],
    x_cm: np.ndarray,
    y_cm: np.ndarray,
    r0_m: float = 0.50,
    gammas: tuple[float, ...] = (1.0, 1.25, 1.5),
    betas_per_m: tuple[float, ...] = (0.0, 0.6, 1.0, 1.4, 1.8),
    r_cuts_m: tuple[float, ...] = (0.70, 0.80),
    r_maxs_m: tuple[float, ...] = (2.35, 2.45),
    ps: tuple[float, ...] = (6.0,),
    target_ba_ratio: float = 0.90,
    use_blind_masks: bool = True,
) -> tuple[GainParams, list[dict[str, Any]]]:
    """Grid-optimize physics gain parameters `(gamma, beta, r_cut, r_max, p)` on 2D metrics.

    By default (`use_blind_masks=True`), ROI masks are constructed blindly from the
    uncompensated (`G=1`) baseline image with ZERO Fig 5(b) ground-truth leakage.
    """
    # Baseline No-Gain sidelobe reference (r_cut high, gamma=0, beta=0, p=100 effectively G=1)
    baseline_params = GainParams(
        r0_m=r0_m, gamma=0.0, beta_per_m=0.0, r_cut_m=10.0, r_max_m=100.0, p=8.0
    )
    baseline_img = render_image_fn(baseline_params)
    if use_blind_masks:
        masks, blind_meta = build_blind_wall_roi_masks(baseline_img, x_cm, y_cm)
    else:
        masks = build_wall_roi_masks(x_cm, y_cm)
        blind_meta = {"mode": "gt_explicit"}
    baseline_metrics = evaluate_wall_image_metrics(baseline_img, x_cm, y_cm, masks=masks)
    sl_ref_db = baseline_metrics["sidelobe_A_rel_db"]

    history: list[dict[str, Any]] = []
    best_score = -1e18
    best_params = GainParams(r0_m=r0_m)

    for gamma in gammas:
        for beta in betas_per_m:
            for r_cut in r_cuts_m:
                for r_max in r_maxs_m:
                    for p_val in ps:
                        cand = GainParams(
                            r0_m=r0_m,
                            gamma=float(gamma),
                            beta_per_m=float(beta),
                            r_cut_m=float(r_cut),
                            r_max_m=float(r_max),
                            p=float(p_val),
                        )
                        img = render_image_fn(cand)
                        m = evaluate_wall_image_metrics(
                            img,
                            x_cm,
                            y_cm,
                            baseline_sidelobe_a_rel_db=sl_ref_db,
                            masks=masks,
                        )
                        # Balance full & occluded Wall B contrast/SCR against B/A overshoot and sidelobes
                        ba_target_db = 20.0 * np.log10(max(target_ba_ratio, 1e-6))
                        ba_blend_db = 0.55 * m["ba_ratio_peak_db"] + 0.45 * m["ba_ratio_occ_db"]
                        ba_err_db = abs(ba_blend_db - ba_target_db)
                        overshoot_db = max(0.0, m["ba_ratio_peak_db"] - 3.5)
                        sl_penalty = max(0.0, m["sidelobe_rise_A_db"] - 2.0)
                        far_penalty = max(0.0, m["far_noise_rel_db"] + 15.0)
                        score = (
                            0.30 * m["cnr_B_db"]
                            + 0.35 * m["cnr_B_occ_db"]
                            + 0.25 * m["scr_B_db"]
                            + 0.30 * m["scr_B_occ_db"]
                            - 0.85 * ba_err_db
                            - 2.20 * overshoot_db
                            - 0.70 * sl_penalty
                            - 0.45 * far_penalty
                        )
                        row = {
                            **cand.to_dict(),
                            **m,
                            "score": float(score),
                            "blind_roi_meta": blind_meta,
                        }
                        history.append(row)
                        if score > best_score:
                            best_score = float(score)
                            best_params = cand

    history.sort(key=lambda r: r["score"], reverse=True)
    return best_params, history


def analyze_gain_objective_sensitivity(
    opt_history: list[dict[str, Any]],
    seed: int = 2027,
    n_trials: int = 2000,
    target_ba_ratio: float = 0.90,
    opt_beta: float = 0.60,
    opt_r_max: float = 2.80,
) -> dict[str, Any]:
    """Analyze weight-perturbation robustness, Pareto non-dominance, and Z-score optimality.

    Uses the 42 (beta, r_max) grid points recorded in `opt_history` without re-imaging:
      (a) Independently perturbs the 8 objective weights
          (0.30, 0.35, 0.25, 0.30, 0.85, 2.20, 0.70, 0.45) by Uniform[0.7, 1.3] (+/-30%)
          and Uniform[0.5, 1.5] (+/-50%) over `n_trials` Monte Carlo draws.
      (b) Evaluates zero-weight Pareto non-dominance and equal-weight Z-score optimality
          in 4D space (CNR_B, CNR_B_occ, SCR_B, -|R_BA^mix - R_BA^*|) under feasibility
          constraints (sidelobe_rise_A_db <= 7.0 dB, far_noise_rel_db <= -23.0 dB).
    """
    if not opt_history:
        raise ValueError("opt_history must be non-empty")

    base_weights = np.array([0.30, 0.35, 0.25, 0.30, 0.85, 2.20, 0.70, 0.45], dtype=np.float64)
    ba_target_db = 20.0 * np.log10(max(target_ba_ratio, 1e-6))

    betas = np.array([float(r["beta_per_m"]) for r in opt_history], dtype=np.float64)
    r_maxs = np.array([float(r["r_max_m"]) for r in opt_history], dtype=np.float64)
    cnr_b = np.array([float(r["cnr_B_db"]) for r in opt_history], dtype=np.float64)
    cnr_b_occ = np.array([float(r["cnr_B_occ_db"]) for r in opt_history], dtype=np.float64)
    scr_b = np.array([float(r["scr_B_db"]) for r in opt_history], dtype=np.float64)
    scr_b_occ = np.array([float(r["scr_B_occ_db"]) for r in opt_history], dtype=np.float64)
    sl_rise = np.array([float(r["sidelobe_rise_A_db"]) for r in opt_history], dtype=np.float64)
    far_noise = np.array([float(r["far_noise_rel_db"]) for r in opt_history], dtype=np.float64)
    ba_peak_db = np.array([float(r["ba_ratio_peak_db"]) for r in opt_history], dtype=np.float64)
    ba_occ_db = np.array([float(r["ba_ratio_occ_db"]) for r in opt_history], dtype=np.float64)

    ba_blend_db = 0.55 * ba_peak_db + 0.45 * ba_occ_db
    ba_err_db = np.abs(ba_blend_db - ba_target_db)
    overshoot_db = np.maximum(0.0, ba_peak_db - 3.5)
    sl_penalty = np.maximum(0.0, sl_rise - 2.0)
    far_penalty = np.maximum(0.0, far_noise + 15.0)

    # Signed term matrix (N_grid, 8): positive rewards minus positive penalties
    terms = np.column_stack(
        [
            cnr_b,
            cnr_b_occ,
            scr_b,
            scr_b_occ,
            -ba_err_db,
            -overshoot_db,
            -sl_penalty,
            -far_penalty,
        ]
    )

    rng = np.random.default_rng(seed)
    perturbation_results: dict[str, Any] = {}
    for label, lo, hi in (("pm30pct", 0.7, 1.3), ("pm50pct", 0.5, 1.5)):
        mult = rng.uniform(lo, hi, size=(n_trials, 8))
        w_draws = mult * base_weights[None, :]
        scores = w_draws @ terms.T  # (n_trials, N_grid)
        best_idx = np.argmax(scores, axis=1)

        sel_beta = betas[best_idx]
        sel_rmax = r_maxs[best_idx]
        exact_hits = (np.abs(sel_beta - opt_beta) <= 1e-6) & (np.abs(sel_rmax - opt_r_max) <= 1e-6)
        neigh_hits = (np.abs(sel_beta - opt_beta) <= 0.30 + 1e-6) & (
            np.abs(sel_rmax - opt_r_max) <= 0.15 + 1e-6
        )

        # Frequency table of selected grid points
        counts: dict[str, int] = {}
        for b_v, rm_v in zip(sel_beta, sel_rmax):
            key = f"({b_v:.2f},{rm_v:.2f})"
            counts[key] = counts.get(key, 0) + 1
        top_selected = [
            {"beta_rmax": k, "count": int(v), "pct": float(100.0 * v / n_trials)}
            for k, v in sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
        ]

        sel_scr = scr_b[best_idx]
        sel_cnr = cnr_b[best_idx]
        perturbation_results[label] = {
            "uniform_range": [lo, hi],
            "n_trials": int(n_trials),
            "exact_hit_rate": float(np.mean(exact_hits)),
            "exact_hit_pct": float(100.0 * np.mean(exact_hits)),
            "one_step_neighbor_hit_rate": float(np.mean(neigh_hits)),
            "one_step_neighbor_hit_pct": float(100.0 * np.mean(neigh_hits)),
            "scr_B_range_db": [float(np.min(sel_scr)), float(np.max(sel_scr))],
            "scr_B_span_db": float(np.max(sel_scr) - np.min(sel_scr)),
            "cnr_B_range_db": [float(np.min(sel_cnr)), float(np.max(sel_cnr))],
            "cnr_B_span_db": float(np.max(sel_cnr) - np.min(sel_cnr)),
            "selected_distribution": top_selected,
        }

    # (b) Zero-weight Pareto non-dominance & Z-score equal-weight check on feasible subset
    feasible = (sl_rise <= 7.0 + 1e-9) & (far_noise <= -23.0 + 1e-9)
    feas_idx = np.flatnonzero(feasible)
    if feas_idx.size == 0:
        feas_idx = np.arange(len(opt_history))

    obj4 = np.column_stack(
        [
            cnr_b[feas_idx],
            cnr_b_occ[feas_idx],
            scr_b[feas_idx],
            -ba_err_db[feas_idx],
        ]
    )
    n_f = obj4.shape[0]
    is_pareto = np.ones(n_f, dtype=bool)
    for i in range(n_f):
        for j in range(n_f):
            if i == j:
                continue
            if np.all(obj4[j] >= obj4[i] - 1e-12) and np.any(obj4[j] > obj4[i] + 1e-12):
                is_pareto[i] = False
                break

    pareto_indices = feas_idx[is_pareto]
    pareto_points = [
        {
            "beta_per_m": float(betas[k]),
            "r_max_m": float(r_maxs[k]),
            "cnr_B_db": float(cnr_b[k]),
            "cnr_B_occ_db": float(cnr_b_occ[k]),
            "scr_B_db": float(scr_b[k]),
            "ba_err_db": float(ba_err_db[k]),
            "sidelobe_rise_A_db": float(sl_rise[k]),
            "far_noise_rel_db": float(far_noise[k]),
        }
        for k in pareto_indices
    ]

    opt_matches = np.flatnonzero((np.abs(betas - opt_beta) <= 1e-6) & (np.abs(r_maxs - opt_r_max) <= 1e-6))
    opt_idx_global = int(opt_matches[0]) if opt_matches.size > 0 else -1
    opt_in_feasible = bool(opt_idx_global in set(feas_idx.tolist()))
    opt_is_pareto = bool(opt_idx_global in set(pareto_indices.tolist()))

    # Equal-weight Z-score over feasible set
    mu = np.mean(obj4, axis=0)
    sd = np.maximum(np.std(obj4, axis=0), 1e-12)
    z_mat = (obj4 - mu[None, :]) / sd[None, :]
    z_mean = np.mean(z_mat, axis=1)
    z_order = np.argsort(-z_mean)
    best_z_global = int(feas_idx[int(z_order[0])])

    opt_z_rank = -1
    opt_z_score = float("nan")
    if opt_in_feasible:
        pos_in_feas = int(np.flatnonzero(feas_idx == opt_idx_global)[0])
        opt_z_score = float(z_mean[pos_in_feas])
        opt_z_rank = int(np.flatnonzero(z_order == pos_in_feas)[0]) + 1

    # Physical non-overshoot Pareto check (adding ba_ratio_peak_db <= 4.0 dB so Wall B wings
    # cannot cancel +8 dB wing overshoot against -12 dB occluded shadow inside ba_blend_db)
    feas_no_os = (sl_rise <= 7.0 + 1e-9) & (far_noise <= -23.0 + 1e-9) & (ba_peak_db <= 4.0 + 1e-9)
    fno_idx = np.flatnonzero(feas_no_os)
    fno_pareto_flags = np.ones(fno_idx.size, dtype=bool)
    if fno_idx.size > 0:
        obj4_no = np.column_stack(
            [
                cnr_b[fno_idx],
                cnr_b_occ[fno_idx],
                scr_b[fno_idx],
                -ba_err_db[fno_idx],
            ]
        )
        for i in range(fno_idx.size):
            for j in range(fno_idx.size):
                if i != j and np.all(obj4_no[j] >= obj4_no[i] - 1e-12) and np.any(obj4_no[j] > obj4_no[i] + 1e-12):
                    fno_pareto_flags[i] = False
                    break
        mu_no = np.mean(obj4_no, axis=0)
        sd_no = np.maximum(np.std(obj4_no, axis=0), 1e-12)
        z_no = np.mean((obj4_no - mu_no[None, :]) / sd_no[None, :], axis=1)
        best_z_no_idx = int(fno_idx[int(np.argmax(z_no))])
        opt_pareto_no = bool(opt_idx_global in set(fno_idx[fno_pareto_flags].tolist()))
        no_os_summary = {
            "ba_ratio_peak_db_max": 4.0,
            "n_feasible": int(fno_idx.size),
            "n_pareto_optimal": int(np.count_nonzero(fno_pareto_flags)),
            "opt_is_pareto_nondominated": opt_pareto_no,
            "z_score_equal_weight_optimum": {
                "beta_per_m": float(betas[best_z_no_idx]),
                "r_max_m": float(r_maxs[best_z_no_idx]),
                "z_score_mean": float(np.max(z_no)),
            },
        }
    else:
        no_os_summary = {"n_feasible": 0}

    return {
        "n_grid_points": len(opt_history),
        "base_weights": base_weights.tolist(),
        "perturbations": perturbation_results,
        "pareto_analysis": {
            "feasibility_constraints": {
                "sidelobe_rise_A_db_max": 7.0,
                "far_noise_rel_db_max": -23.0,
            },
            "n_feasible": int(n_f),
            "n_pareto_optimal": int(len(pareto_points)),
            "opt_point": [opt_beta, opt_r_max],
            "opt_is_feasible": opt_in_feasible,
            "opt_is_pareto_nondominated": opt_is_pareto,
            "pareto_front": pareto_points,
            "z_score_equal_weight_optimum": {
                "beta_per_m": float(betas[best_z_global]),
                "r_max_m": float(r_maxs[best_z_global]),
                "z_score_mean": float(z_mean[int(z_order[0])]),
                "scr_B_db": float(scr_b[best_z_global]),
                "cnr_B_db": float(cnr_b[best_z_global]),
            },
            "opt_z_score_mean": opt_z_score,
            "opt_z_score_rank": opt_z_rank,
            "with_non_overshoot_guard": no_os_summary,
        },
    }

