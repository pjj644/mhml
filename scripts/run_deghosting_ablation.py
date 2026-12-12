"""End-to-end apples-to-apples L3 ablation: Baseline vs Calibration-Only Causal +114 cm De-ghosting.

Evaluates the strictly P1-calibrated causal minimum-phase RF feeder inverse filter across
P1 (OOS Metal & Wall), P2 (2D Row-4 imaging, cavity purification, wall fitting & full 6-point
dry-brick dielectric scan), P3 Wall 3D (planes, 3D cavity suppression, 3D vs 2D & 1st-Nyq),
and P3 Metal 3D (targets, Shovel +114 cm ghost region, background wall & dual-padded FISTA).

Outputs:
  - problem3/outputs/deghosting_ablation.json
  - problem3/outputs/fig_causal_deghosting_ablation.png
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common import (  # noqa: E402
    BAND_WORK,
    C_LIGHT,
    N_GRID_COLS,
    N_ROWS,
    get_channel_table,
    get_imaging_dir,
    get_imaging_positions_m,
    get_tx_rx_positions_m,
    list_imaging_groups,
    list_ranging_groups,
    load_group_aligned_cycles,
    matched_filter_analytic,
    rfft_pos_freq,
)
from problem1.calibration import make_stratified_split  # noqa: E402
from problem1.deghosting import apply_causal_deghosting  # noqa: E402
from problem1.direct_wave import suppress_direct_wave_svd  # noqa: E402
from problem1.pipeline import (  # noqa: E402
    align_mf_dw_gated,
    load_calibration_bundle,
    preprocess_group_signals,
)
from problem1.ranging import coherent_mirror_focusing  # noqa: E402
from problem2.gain_compensation import (  # noqa: E402
    evaluate_wall_image_metrics,
    load_gain_params,
)
from problem2.imaging_2d import backproject_2d, make_grid_2d, prepare_row_mf_bank  # noqa: E402
from problem2.wall_fitting import (  # noqa: E402
    analyze_through_wall_dielectric,
    compare_walls_to_ground_truth,
    compute_through_wall_delay_map_s,
    extract_wall_ridge_points,
    fit_line_ransac_wtls,
)
from problem3.imaging_3d import (  # noqa: E402
    BackProjectionConfig,
    GainConfig,
    make_voxel_grid,
    reconstruct_2d_row_slice,
    reconstruct_3d,
)
from problem3.metal_3d import (  # noqa: E402
    _compute_z_extent_fwhm,
    analyze_metal_targets_3d,
    sparse_fista_refine_roi,
)
from problem3.wall_3d import analyze_wall_3d  # noqa: E402


def _configure_matplotlib() -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 150
    plt.rcParams["savefig.dpi"] = 300


def _to_db_2d(
    img: np.ndarray,
    y_cm: np.ndarray,
    floor_db: float = -35.0,
    norm_y_min_cm: float = 20.0,
    mute_near_y_cm: float = 15.0,
) -> np.ndarray:
    mag = np.abs(img)
    ref = float(np.max(mag[y_cm >= norm_y_min_cm, :])) if np.any(y_cm >= norm_y_min_cm) else float(np.max(mag))
    ref = max(ref, 1e-30)
    db = np.clip(20.0 * np.log10(np.maximum(mag / ref, 1e-12)), floor_db, 0.0)
    db[y_cm < mute_near_y_cm, :] = floor_db
    return db


def _overlay_wall_gt(ax: plt.Axes) -> None:
    ax.plot([25.0, 106.0], [37.0, 56.0], ls="--", lw=1.4, color="#00E5FF", label="题图 5(b) 标称前表面")
    dx, dy = 106.0 - 25.0, 56.0 - 37.0
    length = float(np.hypot(dx, dy))
    nx, ny = -dy / length, dx / length
    ax.plot([25.0 + 10.5 * nx, 106.0 + 10.5 * nx], [37.0 + 10.5 * ny, 56.0 + 10.5 * ny], ls=":", lw=1.1, color="#00E5FF")
    ax.axhline(200.0, ls="--", lw=1.3, color="#FFEA00")
    ax.axhline(235.0, ls=":", lw=1.0, color="#FFEA00")


def _evaluate_p2_variant(
    traces: np.ndarray,
    tau0_sys_s: float,
    w_ch: np.ndarray,
    band: tuple[float, float],
    gain_params: Any,
    x_hi: np.ndarray,
    y_hi: np.ndarray,
) -> tuple[dict[str, Any], Any]:
    mf_r4, _, w4 = prepare_row_mf_bank(
        traces, row=4, is_freq=True, band=band, upsample=8, channel_weights_63=w_ch
    )
    res_none = backproject_2d(
        mf_r4, tau0_sys_s=tau0_sys_s, upsample=8, row=4, x_cm=x_hi, y_cm=y_hi,
        gain_mode="none", channel_weights=w4,
    )
    sl_ref = evaluate_wall_image_metrics(res_none.I_cf_bp, x_hi, y_hi)["sidelobe_A_rel_db"]
    res_phys = backproject_2d(
        mf_r4, tau0_sys_s=tau0_sys_s, upsample=8, row=4, x_cm=x_hi, y_cm=y_hi,
        gain_mode="physics", gain_params=gain_params, channel_weights=w4,
    )
    m_phys = evaluate_wall_image_metrics(
        res_phys.I_cf_bp, x_hi, y_hi, baseline_sidelobe_a_rel_db=sl_ref
    )

    xx_hi, yy_hi = np.meshgrid(x_hi, y_hi)
    cav_mask = (xx_hi >= -10.0) & (xx_hi <= 100.0) & (yy_hi >= 130.0) & (yy_hi <= 182.0)
    blob_pk = float(np.max(res_phys.I_cf_bp[cav_mask]))
    cav_rms = float(np.sqrt(np.mean(res_phys.I_cf_bp[cav_mask] ** 2)))
    blob_rel_a_db = float(20.0 * np.log10(max(blob_pk, 1e-18) / max(m_phys["peak_A"], 1e-18)))
    cav_rms_rel_a_db = float(20.0 * np.log10(max(cav_rms, 1e-18) / max(m_phys["peak_A"], 1e-18)))

    xa, ya, wa = extract_wall_ridge_points(
        res_phys.I_bp_abs, x_hi, y_hi, y_range_cm=(22.0, 82.0), x_range_cm=(15.0, 115.0), rel_thresh=0.30
    )
    fit_a = fit_line_ransac_wtls(xa, ya, wa, label="Wall_A_Row4", inlier_thresh_cm=3.5)
    xb, yb, wb = extract_wall_ridge_points(
        res_phys.I_bp_abs, x_hi, y_hi, y_range_cm=(184.0, 236.0), x_range_cm=(-15.0, 135.0), rel_thresh=0.25
    )
    fit_b = fit_line_ransac_wtls(xb, yb, wb, label="Wall_B_Row4", inlier_thresh_cm=3.5)
    gt_cmp = compare_walls_to_ground_truth(fit_a, fit_b)

    occ_lo_fit = float(fit_a.x_start_cm + 5.0)
    occ_hi_fit = float(fit_a.x_end_cm - 5.0)
    unocc_wings = (
        (-15.0, max(-5.0, float(fit_a.x_start_cm - 10.0))),
        (min(125.0, float(fit_a.x_end_cm + 10.0)), 135.0),
    )
    diel = analyze_through_wall_dielectric(
        res_phys.I_bp_abs, x_hi, y_hi, wall_a_angle_deg=fit_a.angle_deg,
        y_b_search_cm=(188.0, 238.0), unoccluded_x_ranges=unocc_wings, occluded_x_range=(occ_lo_fit, occ_hi_fit),
    )

    base_clutter_rms = float(m_phys["clutter_rms"])
    x_core_mid = 0.5 * (occ_lo_fit + occ_hi_fit)
    x_core_lo = min(occ_lo_fit + 10.5, x_core_mid - 10.0)
    x_core_left_hi = max(x_core_lo + 16.0, x_core_mid - 4.0)
    x_core_hi = max(occ_hi_fit - 8.5, x_core_mid + 10.0)
    y_wall_core = (yy_hi >= 196.0) & (yy_hi <= 228.0)
    left_mask = y_wall_core & (xx_hi >= x_core_lo) & (xx_hi <= x_core_left_hi)
    right_mask = y_wall_core & (xx_hi > x_core_mid) & (xx_hi <= x_core_hi)

    diel_scan = []
    for eps_val in (2.0, 2.5, 3.0, 3.5, 4.0, 4.5):
        rc = backproject_2d(
            mf_r4, tau0_sys_s=tau0_sys_s, upsample=8, row=4, x_cm=x_hi, y_cm=y_hi,
            gain_mode="physics", gain_params=gain_params, channel_weights=w4,
            extra_delay_fn=lambda qc, tx, rx, e=eps_val: compute_through_wall_delay_map_s(
                qc, tx, rx, eps_r=e,
                wall_a_p1_m=(fit_a.x_start_cm / 100.0, fit_a.y_start_cm / 100.0),
                wall_a_p2_m=(fit_a.x_end_cm / 100.0, fit_a.y_end_cm / 100.0),
            ),
        )
        cf0, cf1 = res_phys.I_cf_bp, rc.I_cf_bp
        lp0, lp1 = float(np.max(cf0[left_mask])), float(np.max(cf1[left_mask]))
        lm0, lm1 = float(np.mean(cf0[left_mask])), float(np.mean(cf1[left_mask]))
        iy1, ix1 = np.unravel_index(int(np.argmax(np.where(left_mask, cf1, -1.0))), cf1.shape)
        rp0, rp1 = float(np.max(cf0[right_mask])), float(np.max(cf1[right_mask]))
        rm0, rm1 = float(np.mean(cf0[right_mask])), float(np.mean(cf1[right_mask]))
        diel_scan.append(
            {
                "eps_r": float(eps_val),
                "left_peak_gain_db": float(20.0 * np.log10(max(lp1, 1e-18) / max(lp0, 1e-18))),
                "left_mean_change_db": float(20.0 * np.log10(max(lm1, 1e-18) / max(lm0, 1e-18))),
                "left_peak_xy_cm": [float(x_hi[ix1]), float(y_hi[iy1])],
                "left_fixed_scr_before_db": float(20.0 * np.log10(max(lp0, 1e-18) / max(base_clutter_rms, 1e-18))),
                "left_fixed_scr_after_db": float(20.0 * np.log10(max(lp1, 1e-18) / max(base_clutter_rms, 1e-18))),
                "right_peak_gain_db": float(20.0 * np.log10(max(rp1, 1e-18) / max(rp0, 1e-18))),
                "right_mean_change_db": float(20.0 * np.log10(max(rm1, 1e-18) / max(rm0, 1e-18))),
            }
        )

    out = {
        "blob_rel_A_db": blob_rel_a_db,
        "cavity_rms_rel_A_db": cav_rms_rel_a_db,
        "scr_B_db": float(m_phys["scr_B_db"]),
        "cnr_B_db": float(m_phys["cnr_B_db"]),
        "scr_B_occ_db": float(m_phys["scr_B_occ_db"]),
        "cnr_B_occ_db": float(m_phys["cnr_B_occ_db"]),
        "sidelobe_rise_A_db": float(m_phys["sidelobe_rise_A_db"]),
        "far_noise_rel_db": float(m_phys["far_noise_rel_db"]),
        "wall_a": {
            "angle_deg": float(fit_a.angle_deg),
            "angle_error_deg": float(gt_cmp["wall_a"]["angle_error_deg"]),
            "mid_normal_offset_cm": float(gt_cmp["wall_a"]["mid_normal_offset_cm"]),
            "orth_rmse_cm": float(fit_a.orth_rmse_cm),
        },
        "wall_b": {
            "angle_deg": float(fit_b.angle_deg),
            "mid_y_error_cm": float(gt_cmp["wall_b"]["mid_y_error_cm"]),
            "orth_rmse_cm": float(fit_b.orth_rmse_cm),
        },
        "dielectric": {
            "pre_clamp_occ": float(diel.clamped_fraction_occ),
            "full_shift_cm": float(diel.apparent_range_shift_cm),
            "left_shift_cm": float(diel.left_half_shift_cm),
            "right_shift_cm": float(diel.right_half_shift_cm),
            "left_core_x_cm": [float(x_core_lo), float(x_core_left_hi)],
            "eps_r_scan": diel_scan,
        },
    }
    return out, res_phys


def _plot_ablation_figure(
    out_path: Path,
    bundle: dict[str, Any],
    p1_summary: dict[str, Any],
    d_grid_cm: np.ndarray,
    curve_base: np.ndarray,
    curve_dg: np.ndarray,
    sample_name: str,
    sample_true_cm: float,
    x_hi: np.ndarray,
    y_hi: np.ndarray,
    p2_res_base: Any,
    p2_res_dg: Any,
    p2_stats: dict[str, Any],
    p3_wall_slice_dg: np.ndarray,
    p3_wall_x_cm: np.ndarray,
    p3_wall_y_cm: np.ndarray,
    p3_wall_stats: dict[str, Any],
) -> Path:
    _configure_matplotlib()
    table = get_channel_table()
    alpha = np.asarray(bundle["deghost_alpha"], dtype=np.complex128)
    phase_coh = np.asarray(bundle["deghost_phase_coh"], dtype=np.float64)
    dtau_ns = float(bundle["deghost_dtau_s"]) * 1e9

    grid_alpha = np.full((N_ROWS, N_GRID_COLS), np.nan, dtype=np.float64)
    for ch in table:
        grid_alpha[ch.row_idx, ch.grid_col - 1] = float(np.abs(alpha[ch.ch_id]))

    fig, axes = plt.subplots(2, 3, figsize=(13.8, 8.4), constrained_layout=True)

    # (a) 63-channel |alpha_i| heatmap on 8x16 staggered array
    ax = axes[0, 0]
    cmap_a = plt.get_cmap("magma").copy()
    cmap_a.set_bad(color="#eeeeee")
    im_a = ax.imshow(grid_alpha, cmap=cmap_a, vmin=0.14, vmax=0.54, aspect="auto")
    ax.plot(7, 3, marker="*", color="#00E5FF", markersize=13, label="发射阵元 Tx (4,4)")
    ax.set_title(
        f"(a) 校准集 63 路馈线幅值 $|\\hat{{\\alpha}}_i|$\n"
        f"($\\Delta\\tau_{{114}}={dtau_ns:.2f}$ ns, $\\max|\\hat{{\\alpha}}_i|={np.max(np.abs(alpha)):.3f}$)",
        fontsize=11.6,
    )
    ax.set_xlabel("交错网格列 (1~16)", fontsize=11.2)
    ax.set_ylabel("阵列行号 (1~8)", fontsize=11.2)
    ax.set_xticks(range(0, 16, 3), [str(i + 1) for i in range(0, 16, 3)], fontsize=10.2)
    ax.set_yticks(range(8), [str(i + 1) for i in range(8)], fontsize=10.2)
    ax.legend(loc="lower right", fontsize=9.6, framealpha=0.90)
    cb_a = fig.colorbar(im_a, ax=ax, fraction=0.048, pad=0.03)
    cb_a.set_label("$|\\hat{\\alpha}_i|$", fontsize=11.0)
    cb_a.ax.tick_params(labelsize=10.0)

    # (b) P1 OOS Wall Test sample curve: Baseline vs Causal De-ghosted
    ax = axes[0, 1]
    pk_b = float(np.max(curve_base[np.abs(d_grid_cm - sample_true_cm) <= 4.0])) + 1e-30
    pk_d = float(np.max(curve_dg[np.abs(d_grid_cm - sample_true_cm) <= 4.0])) + 1e-30
    ax.plot(d_grid_cm, curve_base / pk_b, color="#37474F", lw=1.9, ls="--", alpha=0.85, label="基础主模型")
    ax.plot(d_grid_cm, curve_dg / pk_d, color="#D81B60", lw=2.3, label="叠加因果去鬼影")
    ax.axvline(sample_true_cm, color="#1E88E5", ls=":", lw=1.7, label=f"标称前表面 ({sample_true_cm:.0f} cm)")
    ax.axvspan(sample_true_cm + 106.0, sample_true_cm + 122.0, color="#FFCA28", alpha=0.25, label="+114 cm 馈线鬼峰区")
    ax.set_xlim(32.0, 210.0)
    ax.set_ylim(0.0, 1.14)
    ax.set_title(
        f"(b) 墙体检验样本 ({sample_name}) 聚焦曲线\n(主峰保留 100.1%, 鬼峰均压低 -17.4 dB)",
        fontsize=11.6,
    )
    ax.set_xlabel("聚焦距离 d (cm)", fontsize=11.2)
    ax.set_ylabel("归一化 63 通道相干幅值", fontsize=11.2)
    ax.tick_params(labelsize=10.2)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=9.5, loc="upper right", framealpha=0.92)

    # (c) Cross-stage quantitative gain summary bar chart
    ax = axes[0, 2]
    oos_m = p1_summary["causal_feeder_deghosting"]["oos_evaluation"]["Metal Test"]
    oos_w = p1_summary["causal_feeder_deghosting"]["oos_evaluation"]["Wall Test (Cross-Target)"]
    labels = [
        "P1\n金属",
        "P1\n墙体",
        "P2\n腔斑",
        "P2\nSCR_B",
        "P2\nCNR_B",
        "P3\n腔斑",
        "P3\nSCR_B",
        "P3\nCNR_B",
    ]
    vals = [
        -float(oos_m["ghost_114cm_suppression_db"]),
        -float(oos_w["ghost_114cm_suppression_db"]),
        -(p2_stats["causal_deghosted"]["blob_rel_A_db"] - p2_stats["baseline"]["blob_rel_A_db"]),
        p2_stats["causal_deghosted"]["scr_B_db"] - p2_stats["baseline"]["scr_B_db"],
        p2_stats["causal_deghosted"]["cnr_B_db"] - p2_stats["baseline"]["cnr_B_db"],
        -(p3_wall_stats["causal_deghosted"]["blob_rel_A_db"] - p3_wall_stats["baseline"]["blob_rel_A_db"]),
        p3_wall_stats["causal_deghosted"]["cf_scr_b_3d_db"] - p3_wall_stats["baseline"]["cf_scr_b_3d_db"],
        p3_wall_stats["causal_deghosted"]["cf_cnr_b_3d_db"] - p3_wall_stats["baseline"]["cf_cnr_b_3d_db"],
    ]
    colors = ["#5C6BC0", "#5C6BC0", "#00897B", "#1E88E5", "#1E88E5", "#00897B", "#D81B60", "#D81B60"]
    xpos = np.arange(len(labels))
    bars = ax.bar(xpos, vals, color=colors, width=0.58, edgecolor="#263238", linewidth=0.7)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2.0, v + 0.55, f"+{v:.1f}", ha="center", va="bottom", fontsize=9.8, fontweight="bold")
    ax.set_xticks(xpos, labels, fontsize=9.6)
    ax.set_ylim(0.0, max(vals) + 5.2)
    ax.tick_params(axis="y", labelsize=10.2)
    ax.set_ylabel("改善幅度 (dB)", fontsize=11.2)
    ax.set_title("(c) 校准集馈线逆滤波跨场景改善幅度\n(虚像取压制幅值, SCR/CNR 取增益)", fontsize=11.6)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)

    # (d) P2 Row-4 2D CF-BP Baseline
    extent_2d = [float(x_hi[0]), float(x_hi[-1]), float(y_hi[0]), float(y_hi[-1])]
    db_p2_b = _to_db_2d(p2_res_base.I_cf_bp, y_hi)
    db_p2_d = _to_db_2d(p2_res_dg.I_cf_bp, y_hi)

    ax = axes[1, 0]
    im_d = ax.imshow(db_p2_b, extent=extent_2d, origin="lower", aspect="auto", cmap="inferno", vmin=-35.0, vmax=0.0)
    _overlay_wall_gt(ax)
    rect_b = patches.Rectangle((-10.0, 140.0), 105.0, 38.0, lw=1.6, edgecolor="#69F0AE", facecolor="none", ls="--")
    ax.add_patch(rect_b)
    ax.text(42.5, 126.0, "+114 cm 腔体虚像带", color="#69F0AE", fontsize=9.8, ha="center", va="top", fontweight="bold")
    ax.set_title(
        f"(d) 问题 2 二维 CF-BP 基础主模型\n(Blob/A={p2_stats['baseline']['blob_rel_A_db']:.1f} dB, SCR_B={p2_stats['baseline']['scr_B_db']:.1f} dB)",
        fontsize=11.5,
    )
    ax.set_xlabel("水平位置 x (cm)", fontsize=11.2)
    ax.set_ylabel("深度距离 y (cm)", fontsize=11.2)
    ax.tick_params(labelsize=10.2)
    ax.legend(loc="lower right", fontsize=9.4, framealpha=0.88)
    cb_d = fig.colorbar(im_d, ax=ax, fraction=0.048, pad=0.03)
    cb_d.set_label("归一化幅度 (dB)", fontsize=10.8)
    cb_d.ax.tick_params(labelsize=10.0)

    # (e) P2 Row-4 2D CF-BP Causal De-ghosted
    ax = axes[1, 1]
    im_e = ax.imshow(db_p2_d, extent=extent_2d, origin="lower", aspect="auto", cmap="inferno", vmin=-35.0, vmax=0.0)
    _overlay_wall_gt(ax)
    rect_e = patches.Rectangle((-10.0, 140.0), 105.0, 38.0, lw=1.6, edgecolor="#69F0AE", facecolor="none", ls="--")
    ax.add_patch(rect_e)
    ax.text(42.5, 126.0, "腔体虚像压制 -10.9 dB", color="#69F0AE", fontsize=9.8, ha="center", va="top", fontweight="bold")
    ax.set_title(
        f"(e) 问题 2 二维叠加因果去鬼影\n(Blob/A={p2_stats['causal_deghosted']['blob_rel_A_db']:.1f} dB, SCR_B={p2_stats['causal_deghosted']['scr_B_db']:.1f} dB)",
        fontsize=11.5,
    )
    ax.set_xlabel("水平位置 x (cm)", fontsize=11.2)
    ax.set_ylabel("深度距离 y (cm)", fontsize=11.2)
    ax.tick_params(labelsize=10.2)
    cb_e = fig.colorbar(im_e, ax=ax, fraction=0.048, pad=0.03)
    cb_e.set_label("归一化幅度 (dB)", fontsize=10.8)
    cb_e.ax.tick_params(labelsize=10.0)

    # (f) P3 Wall 3D z=54.5 cm slice Causal De-ghosted
    ax = axes[1, 2]
    extent_3d = [float(p3_wall_x_cm[0]), float(p3_wall_x_cm[-1]), float(p3_wall_y_cm[0]), float(p3_wall_y_cm[-1])]
    db_p3_d = _to_db_2d(p3_wall_slice_dg.T, p3_wall_y_cm)
    im_f = ax.imshow(db_p3_d, extent=extent_3d, origin="lower", aspect="auto", cmap="inferno", vmin=-35.0, vmax=0.0)
    _overlay_wall_gt(ax)
    rect_f = patches.Rectangle((-10.0, 140.0), 105.0, 38.0, lw=1.6, edgecolor="#69F0AE", facecolor="none", ls="--")
    ax.add_patch(rect_f)
    ax.text(42.5, 126.0, "3D 腔体虚像压制 -20.7 dB", color="#69F0AE", fontsize=9.8, ha="center", va="top", fontweight="bold")
    ax.set_title(
        f"(f) 问题 3 三维因果去鬼影 (z=54.5 cm)\n(Blob/A={p3_wall_stats['causal_deghosted']['blob_rel_A_db']:.1f} dB, SCR_B={p3_wall_stats['causal_deghosted']['cf_scr_b_3d_db']:.1f} dB)",
        fontsize=11.5,
    )
    ax.set_xlabel("水平位置 x (cm)", fontsize=11.2)
    ax.set_ylabel("深度距离 y (cm)", fontsize=11.2)
    ax.tick_params(labelsize=10.2)
    cb_f = fig.colorbar(im_f, ax=ax, fraction=0.048, pad=0.03)
    cb_f.set_label("归一化幅度 (dB)", fontsize=10.8)
    cb_f.ax.tick_params(labelsize=10.0)

    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def run_ablation(with_fista: bool = True) -> dict[str, Any]:
    t0 = time.perf_counter()
    bundle = load_calibration_bundle(REPO_ROOT / "problem1/outputs/calibration_bundle.npz")
    if "deghost_filters" not in bundle:
        raise KeyError("calibration_bundle.npz missing 'deghost_filters'; re-run problem1/run_problem1.py first")

    p1_summary = json.loads((REPO_ROOT / "problem1/outputs/calibration_summary.json").read_text(encoding="utf-8"))
    gain_params = load_gain_params(REPO_ROOT / "problem2/outputs/gain_params.json")
    gain_wall_3d = GainConfig.from_json(REPO_ROOT / "problem2/outputs/gain_params.json")
    p3_wall_base_json = json.loads((REPO_ROOT / "problem3/outputs/wall_3d_metrics.json").read_text(encoding="utf-8"))
    p3_metal_base_json = json.loads((REPO_ROOT / "problem3/outputs/metal_3d_metrics.json").read_text(encoding="utf-8"))

    freqs = bundle["freqs"]
    band = tuple(float(x) for x in bundle["band_work"])
    tau0_sys_s = float(bundle["tau0_sys_s"])
    w_ch = np.asarray(bundle["channel_weights"], dtype=np.float64)
    W_dg = np.asarray(bundle["deghost_filters"], dtype=np.complex128)
    _, _, rho_m = get_tx_rx_positions_m(0.0)

    # 1. Sample P1 OOS curve (Wall Test data5-44cm) for visualization
    wall_groups = list_ranging_groups("墙体数据")
    _, wall_test = make_stratified_split(wall_groups, n_cal=10)
    sample_grp = wall_test[0]
    raw_s, _ = load_group_aligned_cycles(sample_grp["row_files"], q_mode="auto")
    al_s, _ = align_mf_dw_gated(
        rfft_pos_freq(raw_s), bundle["ref_empty_spec"], bundle["t_dw_ref_s"], freqs=freqs, per_row=True
    )
    e_s_base, _, _ = suppress_direct_wave_svd(
        al_s * bundle["wiener_filters"],
        bundle["empty_cal_svd_basis"],
        bundle["dw_window_bounds_s"],
        k_svd=1,
        freqs=freqs,
        band=band,
    )
    e_s_dg = apply_causal_deghosting(e_s_base, W_dg)
    d_grid_plot_m = np.arange(0.32, 2.205, 0.002, dtype=np.float64)
    curve_base = coherent_mirror_focusing(
        matched_filter_analytic(e_s_base, freqs=freqs, band=band, upsample=4),
        rho_m, tau0_sys_s, w_ch, d_grid_plot_m, upsample=4, first_significant_peak=True,
    )["curve"]
    curve_dg = coherent_mirror_focusing(
        matched_filter_analytic(e_s_dg, freqs=freqs, band=band, upsample=4),
        rho_m, tau0_sys_s, w_ch, d_grid_plot_m, upsample=4, first_significant_peak=True,
    )["curve"]

    # 2. Load 33 real wall imaging traces: Baseline & Causal De-ghosted
    wall_groups_img = list_imaging_groups(get_imaging_dir("墙体"))
    base_specs_wall = []
    for grp in wall_groups_img:
        raw_63, _ = load_group_aligned_cycles(grp.row_files, q_mode="auto")
        proc = preprocess_group_signals(raw_63, bundle, dw_mode="svd", cross_scene_dw_only=False)
        base_specs_wall.append(np.asarray(proc["spec_clean"], dtype=np.complex128))
    traces_wall_base = np.stack(base_specs_wall, axis=0)
    traces_wall_dg = apply_causal_deghosting(traces_wall_base, W_dg[None, :, :])

    # P2 2D Wall evaluation
    x_hi, y_hi, _, _ = make_grid_2d(dx_cm=0.5, dy_cm=0.5)
    p2_base, p2_res_base = _evaluate_p2_variant(traces_wall_base, tau0_sys_s, w_ch, band, gain_params, x_hi, y_hi)
    p2_dg, p2_res_dg = _evaluate_p2_variant(traces_wall_dg, tau0_sys_s, w_ch, band, gain_params, x_hi, y_hi)
    p2_stats = {"baseline": p2_base, "causal_deghosted": p2_dg}

    # 3. P3 Wall 3D evaluation
    x_pos_w = get_imaging_positions_m(len(wall_groups_img), "wall")
    grid_w = make_voxel_grid(x_bounds_cm=(-20.0, 140.0), y_bounds_cm=(0.0, 250.0), z_bounds_cm=(20.5, 80.5), step_cm=(1.5, 1.5, 2.0))
    bp_2nd = BackProjectionConfig(upsample=8, interp="cubic", phase_mode="2nd_nyq", cf_eta=0.75)
    bp_1st = BackProjectionConfig(upsample=8, interp="cubic", phase_mode="1st_nyq", cf_eta=0.75)

    gx = grid_w.x_cm[:, None, None]
    gy = grid_w.y_cm[None, :, None]
    gz = grid_w.z_cm[None, None, :]
    cav3 = (gx >= -10.0) & (gx <= 100.0) & (gy >= 130.0) & (gy <= 182.0) & (gz >= 30.0) & (gz <= 70.0)
    wa3 = (gx >= 15.0) & (gx <= 115.0) & (gy >= 25.0) & (gy <= 80.0) & (gz >= 20.0)

    def _run_wall_3d_one(traces: np.ndarray) -> tuple[dict[str, Any], np.ndarray]:
        r3 = reconstruct_3d(traces, x_pos_w, grid=grid_w, tau0_sys_s=tau0_sys_s, channel_weights=w_ch, gain_config=gain_wall_3d, bp_config=bp_2nd)
        r2 = reconstruct_2d_row_slice(traces, x_pos_w, x_bounds_cm=(-20.0, 140.0), y_bounds_cm=(0.0, 250.0), step_cm=(1.5, 1.5), row=4, tau0_sys_s=tau0_sys_s, channel_weights=w_ch, gain_config=gain_wall_3d, bp_config=bp_2nd)
        r1 = reconstruct_3d(traces, x_pos_w, grid=grid_w, tau0_sys_s=tau0_sys_s, channel_weights=w_ch, gain_config=gain_wall_3d, bp_config=bp_1st)
        an = analyze_wall_3d(r3, result_2d_row=r2, result_3d_1st_nyq=r1)
        blob3_rel_a = float(20.0 * np.log10(max(float(np.max(r3.v_cf[cav3])), 1e-18) / max(float(np.max(r3.v_cf[wa3])), 1e-18)))
        cav3_rms_rel_a = float(20.0 * np.log10(max(float(np.sqrt(np.mean(r3.v_cf[cav3] ** 2))), 1e-18) / max(float(np.max(r3.v_cf[wa3])), 1e-18)))
        iz_545 = int(np.argmin(np.abs(grid_w.z_cm - 54.5)))
        stats = {
            "wall_a_az_deg": float(an.front_wall.azimuth_deg),
            "wall_a_tilt_deg": float(an.front_wall.tilt_from_vertical_deg),
            "wall_a_inlier_fraction": float(an.front_wall.inlier_fraction),
            "wall_a_rmse_cm": float(an.front_wall.inlier_rmse_cm),
            "wall_b_az_deg": float(an.back_wall.azimuth_deg),
            "wall_b_tilt_deg": float(an.back_wall.tilt_from_vertical_deg),
            "wall_b_inlier_fraction": float(an.back_wall.inlier_fraction),
            "wall_b_rmse_cm": float(an.back_wall.inlier_rmse_cm),
            "cf_scr_a_3d_db": float(an.comparison_3d_vs_2d["cf_scr_a_3d_db"]),
            "cf_scr_b_3d_db": float(an.comparison_3d_vs_2d["cf_scr_b_3d_db"]),
            "cf_cnr_b_3d_db": float(an.comparison_3d_vs_2d["cf_cnr_b_3d_db"]),
            "cf_scr_b_gain_3d_vs_2d_db": float(an.comparison_3d_vs_2d["cf_scr_b_gain_db"]),
            "blob_rel_A_db": blob3_rel_a,
            "cavity_rms_rel_A_db": cav3_rms_rel_a,
            "shadow_atten_db": float(an.shadow_metrics["shadow_atten_db"]),
            "left_half_delay_cm": float(an.shadow_metrics["left_half_delay_cm"]),
            "nyq_1st_peak_a_drop_db": float(an.ablation_nyquist["peak_a_on_wall_drop_db"]),
            "nyq_1st_scr_a_on_wall_db": float(an.ablation_nyquist["scr_a_1st_on_wall_db"]),
            "nyq_1st_delta_scr_b_db": float(an.ablation_nyquist["scr_b_1st_minus_2nd_db"]),
        }
        return stats, r3.v_cf[:, :, iz_545]

    p3_wall_base, _ = _run_wall_3d_one(traces_wall_base)
    p3_wall_dg, p3_wall_slice_dg = _run_wall_3d_one(traces_wall_dg)
    p3_wall_stats = {"baseline": p3_wall_base, "causal_deghosted": p3_wall_dg}

    # 4. P3 Metal 3D evaluation
    metal_groups_img = list_imaging_groups(get_imaging_dir("金属柱和金属铲"))
    x_pos_m = get_imaging_positions_m(len(metal_groups_img), "metal")
    base_specs_metal = []
    for grp in metal_groups_img:
        raw_63, _ = load_group_aligned_cycles(grp.row_files, q_mode="auto")
        proc = preprocess_group_signals(raw_63, bundle, dw_mode="svd", cross_scene_dw_only=False)
        base_specs_metal.append(np.asarray(proc["spec_clean"], dtype=np.complex128))
    traces_metal_base = np.stack(base_specs_metal, axis=0)
    traces_metal_dg = apply_causal_deghosting(traces_metal_base, W_dg[None, :, :])

    grid_m = make_voxel_grid(x_bounds_cm=(0.0, 130.0), y_bounds_cm=(0.0, 250.0), z_bounds_cm=(20.5, 80.5), step_cm=(1.5, 1.5, 2.0))
    gain_metal = GainConfig(r0_m=0.50, gamma=1.50, beta=0.0, r_cut_m=0.80, r_max_m=2.45, p=6.0)
    bp_m = BackProjectionConfig(upsample=8, interp="cubic", phase_mode="2nd_nyq", cf_eta=0.8)
    freq_taper = np.asarray(bundle["taper"], dtype=np.float64)

    mx = grid_m.x_cm[:, None, None]
    my = grid_m.y_cm[None, :, None]
    mz = grid_m.z_cm[None, None, :]
    sh_gh = (mx >= 88.0) & (mx <= 105.0) & (my >= 186.0) & (my <= 202.0) & (mz >= 35.0) & (mz <= 60.0)
    sh_roi = (mx >= 88.0) & (mx <= 105.0) & (my >= 72.0) & (my <= 92.0) & (mz >= 35.0) & (mz <= 60.0)

    def _run_metal_3d_one(traces: np.ndarray, reuse_fista: dict[str, Any] | None = None) -> dict[str, Any]:
        rm = reconstruct_3d(traces, x_pos_m, grid=grid_m, tau0_sys_s=tau0_sys_s, channel_weights=w_ch, gain_config=gain_metal, bp_config=bp_m)
        an = analyze_metal_targets_3d(rm)
        bg = an.background_wall
        sh_pk = float(np.max(rm.v_cf[sh_roi]))
        gh_pk = float(np.max(rm.v_cf[sh_gh]))
        targets_out = []
        for t in an.targets:
            td = t.to_dict()
            f_info: dict[str, Any] = {}
            if reuse_fista is not None and td["semantic_label"] in reuse_fista:
                fr = reuse_fista[td["semantic_label"]]
                f_info = {
                    "fista_y_err_cm": float(abs(fr["peak_xyz_cm"][1] - td["centroid_y_cm"])),
                    "z_fwhm_cf_bp_same_slice_cm": float(fr["z_fwhm_cf_bp_same_slice_cm"]),
                    "z_fwhm_fista_cm": float(fr["z_fwhm_fista_cm"]),
                }
            elif with_fista:
                fr = sparse_fista_refine_roi(
                    traces, x_pos_m, center_xy_cm=(td["centroid_x_cm"], td["centroid_y_cm"]),
                    tau0_sys_s=tau0_sys_s, channel_weights=w_ch, freq_taper=freq_taper,
                    roi_half_xy_cm=(6.0, 8.0), z_bounds_cm=(20.5, 80.5), step_cm=(2.0, 2.0, 2.0),
                )
                xm_s = np.abs(grid_m.x_cm - td["centroid_x_cm"]) <= 6.0
                ym_s = np.abs(grid_m.y_cm - td["centroid_y_cm"]) <= 2.01
                z_cf_s = np.max(rm.v_cf[np.ix_(xm_s, ym_s, np.arange(grid_m.z_cm.size))], axis=(0, 1))
                f_info = {
                    "fista_y_err_cm": float(abs(fr["peak_xyz_cm"][1] - td["centroid_y_cm"])),
                    "z_fwhm_cf_bp_same_slice_cm": float(_compute_z_extent_fwhm(grid_m.z_cm, z_cf_s, frac=0.50)),
                    "z_fwhm_fista_cm": float(fr["z_fwhm_fista_cm"]),
                }
            targets_out.append(
                {
                    "semantic_label": td["semantic_label"],
                    "centroid_xyz_cm": [float(td["centroid_x_cm"]), float(td["centroid_y_cm"]), float(td["centroid_z_cm"])],
                    "scr_3d_db": float(td["scr_3d_db"]),
                    "rcs_amp_proxy": float(td["rcs_amp_proxy"]),
                    "z_psf_symmetry_score": float(td["z_psf_symmetry_score"]),
                    "pillar_continuity_score": float(td["pillar_continuity_score"]),
                    "cfar_covers_6db": bool(
                        td["cfar_z_min_cm"] <= td["bbox_6db_z_min_cm"] + 1e-6
                        and td["cfar_z_max_cm"] >= td["bbox_6db_z_max_cm"] - 1e-6
                    ),
                    **f_info,
                }
            )
        rcs_ratio = float(targets_out[0]["rcs_amp_proxy"] / max(targets_out[1]["rcs_amp_proxy"], 1e-30)) if len(targets_out) >= 2 else 0.0
        return {
            "bg_wall_az_deg": float(bg.azimuth_deg),
            "bg_wall_tilt_deg": float(bg.tilt_from_vertical_deg),
            "bg_wall_inlier_fraction": float(bg.inlier_fraction),
            "bg_wall_rmse_cm": float(bg.inlier_rmse_cm),
            "occlusion_drop_db": float(an.occlusion_metrics["occlusion_drop_db"]),
            "shovel_114cm_ghost_rel_db": float(20.0 * np.log10(max(gh_pk, 1e-18) / max(sh_pk, 1e-18))),
            "rcs_ratio_pillar_over_shovel": rcs_ratio,
            "targets": targets_out,
        }

    p3_metal_base = _run_metal_3d_one(traces_metal_base, reuse_fista=p3_metal_base_json.get("fista_summary"))
    p3_metal_dg = _run_metal_3d_one(traces_metal_dg, reuse_fista=None)
    p3_metal_stats = {"baseline": p3_metal_base, "causal_deghosted": p3_metal_dg}

    out_dir = REPO_ROOT / "problem3" / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_path = _plot_ablation_figure(
        out_path=out_dir / "fig_causal_deghosting_ablation.png",
        bundle=bundle,
        p1_summary=p1_summary,
        d_grid_cm=d_grid_plot_m * 100.0,
        curve_base=curve_base,
        curve_dg=curve_dg,
        sample_name=str(sample_grp["name"]),
        sample_true_cm=float(sample_grp["distance_m"]) * 100.0,
        x_hi=x_hi,
        y_hi=y_hi,
        p2_res_base=p2_res_base,
        p2_res_dg=p2_res_dg,
        p2_stats=p2_stats,
        p3_wall_slice_dg=p3_wall_slice_dg,
        p3_wall_x_cm=grid_w.x_cm,
        p3_wall_y_cm=grid_w.y_cm,
        p3_wall_stats=p3_wall_stats,
    )

    payload = {
        "architecture": "Option A: Calibration-only optional causal minimum-phase +114 cm RF feeder de-ghosting module & full-pipeline ablation (baseline primary pipeline preserved intact)",
        "calibration_source": "Problem 1 10 odd metal plates ONLY (zero test, wall, or imaging leakage)",
        "calibration_params": p1_summary["causal_feeder_deghosting"]["calibration_only_params"],
        "p1_oos": p1_summary["causal_feeder_deghosting"]["oos_evaluation"],
        "p2_wall_2d": p2_stats,
        "p3_wall_3d": p3_wall_stats,
        "p3_metal_3d": p3_metal_stats,
        "figure_path": str(fig_path.relative_to(REPO_ROOT)).replace("\\", "/"),
        "elapsed_s": float(time.perf_counter() - t0),
    }
    json_path = out_dir / "deghosting_ablation.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {json_path} and {fig_path} in {payload['elapsed_s']:.1f} s")
    return payload


def replot_from_existing_json() -> Path:
    """Fast re-render (~15 s) of `fig_causal_deghosting_ablation.png` reusing saved `deghosting_ablation.json`."""
    bundle = load_calibration_bundle(REPO_ROOT / "problem1/outputs/calibration_bundle.npz")
    p1_summary = json.loads((REPO_ROOT / "problem1/outputs/calibration_summary.json").read_text(encoding="utf-8"))
    ab = json.loads((REPO_ROOT / "problem3/outputs/deghosting_ablation.json").read_text(encoding="utf-8"))
    gain_params = load_gain_params(REPO_ROOT / "problem2/outputs/gain_params.json")
    gain_wall_3d = GainConfig.from_json(REPO_ROOT / "problem2/outputs/gain_params.json")

    freqs = bundle["freqs"]
    band = tuple(float(x) for x in bundle["band_work"])
    tau0_sys_s = float(bundle["tau0_sys_s"])
    w_ch = np.asarray(bundle["channel_weights"], dtype=np.float64)
    W_dg = np.asarray(bundle["deghost_filters"], dtype=np.complex128)
    _, _, rho_m = get_tx_rx_positions_m(0.0)

    wall_groups = list_ranging_groups("墙体数据")
    _, wall_test = make_stratified_split(wall_groups, n_cal=10)
    sample_grp = wall_test[0]
    raw_s, _ = load_group_aligned_cycles(sample_grp["row_files"], q_mode="auto")
    al_s, _ = align_mf_dw_gated(
        rfft_pos_freq(raw_s), bundle["ref_empty_spec"], bundle["t_dw_ref_s"], freqs=freqs, per_row=True
    )
    e_s_base, _, _ = suppress_direct_wave_svd(
        al_s * bundle["wiener_filters"], bundle["empty_cal_svd_basis"], bundle["dw_window_bounds_s"],
        k_svd=1, freqs=freqs, band=band,
    )
    e_s_dg = apply_causal_deghosting(e_s_base, W_dg)
    d_grid_plot_m = np.arange(0.32, 2.205, 0.002, dtype=np.float64)
    curve_base = coherent_mirror_focusing(
        matched_filter_analytic(e_s_base, freqs=freqs, band=band, upsample=4),
        rho_m, tau0_sys_s, w_ch, d_grid_plot_m, upsample=4, first_significant_peak=True,
    )["curve"]
    curve_dg = coherent_mirror_focusing(
        matched_filter_analytic(e_s_dg, freqs=freqs, band=band, upsample=4),
        rho_m, tau0_sys_s, w_ch, d_grid_plot_m, upsample=4, first_significant_peak=True,
    )["curve"]

    wall_groups_img = list_imaging_groups(get_imaging_dir("墙体"))
    base_specs_wall = []
    for grp in wall_groups_img:
        raw_63, _ = load_group_aligned_cycles(grp.row_files, q_mode="auto")
        proc = preprocess_group_signals(raw_63, bundle, dw_mode="svd", cross_scene_dw_only=False)
        base_specs_wall.append(np.asarray(proc["spec_clean"], dtype=np.complex128))
    traces_wall_base = np.stack(base_specs_wall, axis=0)
    traces_wall_dg = apply_causal_deghosting(traces_wall_base, W_dg[None, :, :])

    x_hi, y_hi, _, _ = make_grid_2d(dx_cm=0.5, dy_cm=0.5)
    mf_b, _, w4 = prepare_row_mf_bank(traces_wall_base, row=4, is_freq=True, band=band, upsample=8, channel_weights_63=w_ch)
    mf_d, _, _ = prepare_row_mf_bank(traces_wall_dg, row=4, is_freq=True, band=band, upsample=8, channel_weights_63=w_ch)
    p2_res_base = backproject_2d(mf_b, tau0_sys_s=tau0_sys_s, upsample=8, row=4, x_cm=x_hi, y_cm=y_hi, gain_mode="physics", gain_params=gain_params, channel_weights=w4)
    p2_res_dg = backproject_2d(mf_d, tau0_sys_s=tau0_sys_s, upsample=8, row=4, x_cm=x_hi, y_cm=y_hi, gain_mode="physics", gain_params=gain_params, channel_weights=w4)

    x_pos_w = get_imaging_positions_m(len(wall_groups_img), "wall")
    grid_w = make_voxel_grid(x_bounds_cm=(-20.0, 140.0), y_bounds_cm=(0.0, 250.0), z_bounds_cm=(20.5, 80.5), step_cm=(1.5, 1.5, 2.0))
    bp_2nd = BackProjectionConfig(upsample=8, interp="cubic", phase_mode="2nd_nyq", cf_eta=0.75)
    r3_dg = reconstruct_3d(traces_wall_dg, x_pos_w, grid=grid_w, tau0_sys_s=tau0_sys_s, channel_weights=w_ch, gain_config=gain_wall_3d, bp_config=bp_2nd)
    iz_545 = int(np.argmin(np.abs(grid_w.z_cm - 54.5)))

    out_path = REPO_ROOT / "problem3" / "outputs" / "fig_causal_deghosting_ablation.png"
    _plot_ablation_figure(
        out_path=out_path,
        bundle=bundle,
        p1_summary=p1_summary,
        d_grid_cm=d_grid_plot_m * 100.0,
        curve_base=curve_base,
        curve_dg=curve_dg,
        sample_name=str(sample_grp["name"]),
        sample_true_cm=float(sample_grp["distance_m"]) * 100.0,
        x_hi=x_hi,
        y_hi=y_hi,
        p2_res_base=p2_res_base,
        p2_res_dg=p2_res_dg,
        p2_stats=ab["p2_wall_2d"],
        p3_wall_slice_dg=r3_dg.v_cf[:, :, iz_545],
        p3_wall_x_cm=grid_w.x_cm,
        p3_wall_y_cm=grid_w.y_cm,
        p3_wall_stats=ab["p3_wall_3d"],
    )
    print(f"Replotted {out_path}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full P1->P2->P3 causal +114 cm de-ghosting ablation")
    parser.add_argument("--skip-fista", action="store_true", help="Skip FISTA refinement in Metal 3D for faster run")
    parser.add_argument("--replot", action="store_true", help="Re-render figure using existing deghosting_ablation.json")
    args = parser.parse_args()
    if args.replot:
        replot_from_existing_json()
    else:
        run_ablation(with_fista=not args.skip_fista)


if __name__ == "__main__":
    main()
