"""End-to-end Problem 2 execution script: Gain optimization, 2D wall imaging, ablations, and plots."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from common.config import BAND_FULL, FS, get_imaging_dir
from common.geometry import get_imaging_positions_m, list_imaging_groups
from common.radar_io import load_group_aligned_cycles
from problem2.gain_compensation import (
    GainParams,
    analyze_gain_objective_sensitivity,
    compute_agc_range_gain,
    compute_gain_curve,
    evaluate_wall_image_metrics,
    optimize_gain_params,
    save_gain_params,
)
from problem2.imaging_2d import (
    Imaging2DResult,
    backproject_2d,
    make_grid_2d,
    prepare_row_mf_bank,
)
from problem2.test_problem2 import synthesize_2d_wall_scene
from problem2.wall_fitting import (
    DielectricAnalysisResult,
    WallLineFit,
    analyze_through_wall_dielectric,
    compare_walls_to_ground_truth,
    compute_through_wall_delay_map_s,
    extract_wall_ridge_points,
    fit_line_ransac_wtls,
)


def _configure_matplotlib_fonts() -> None:
    """Configure clean Chinese + ASCII minus rendering on Windows."""
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans SC",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 150
    plt.rcParams["savefig.dpi"] = 300


def _extract_clean_63(res: Any) -> np.ndarray:
    """Normalize output of `problem1.pipeline.preprocess_group_signals` to `(63, ...)` array."""
    if isinstance(res, np.ndarray):
        return np.asarray(res, dtype=np.float64)
    if isinstance(res, dict):
        for key in (
            "time_clean",
            "clean_time",
            "residual_time",
            "signals_clean_time",
            "target_time",
            "dw_suppressed_time",
            "e_time",
        ):
            if key in res:
                return np.asarray(res[key], dtype=np.float64)
    if isinstance(res, (tuple, list)) and len(res) > 0:
        return np.asarray(res[0], dtype=np.float64)
    raise TypeError(f"Unsupported return type from preprocess_group_signals: {type(res)}")


def _load_real_wall_traces(
    bundle_path: Path,
    packet_diags_out: list[dict[str, Any]] | None = None,
    cross_scene_dw_only: bool = False,
) -> tuple[np.ndarray, float, np.ndarray, tuple[float, float]]:
    """Load all 33 wall imaging groups and preprocess using Problem 1 calibration bundle.

    V3-C4: Uses full-time SVD K=1 (`cross_scene_dw_only=False`) by default because empty-field
    peaks at 121/144.5/162.4/178.5/233.6 cm correlate 0.925–0.998 across Empty, Wall, and Metal
    scenes as array-attached hardware/RF-feeder direct-wave reverberations.
    """
    from problem1.pipeline import load_calibration_bundle, preprocess_group_signals

    bundle = load_calibration_bundle(bundle_path)
    groups = list_imaging_groups(get_imaging_dir("墙体"))
    clean_specs = []
    for grp in groups:
        raw_63, diag = load_group_aligned_cycles(grp.row_files, q_mode="auto")
        if packet_diags_out is not None:
            packet_diags_out.append(
                {
                    "name": grp.timestamp,
                    "packet_rel_diff": float(diag["packet_rel_diff"]),
                    "n_packets": int(diag["n_packets"]),
                }
            )
        proc = preprocess_group_signals(
            raw_63, bundle, dw_mode="svd", cross_scene_dw_only=cross_scene_dw_only
        )
        if isinstance(proc, dict) and "spec_clean" in proc:
            clean_specs.append(np.asarray(proc["spec_clean"], dtype=np.complex128))
        else:
            clean_specs.append(_extract_clean_63(proc))

    traces_33 = np.stack(clean_specs, axis=0)
    tau0_sys_s = float(bundle["tau0_sys_s"])
    channel_weights = np.asarray(bundle["channel_weights"], dtype=np.float64)
    band_work = tuple(float(x) for x in bundle["band_work"])
    return traces_33, tau0_sys_s, channel_weights, band_work


def _to_db(
    img: np.ndarray,
    ref_max: float | None = None,
    floor_db: float = -35.0,
    y_cm: np.ndarray | None = None,
    norm_y_min_cm: float = 20.0,
    mute_near_y_cm: float = 15.0,
) -> np.ndarray:
    """Convert magnitude image to normalized dB scale clipped at `floor_db`.

    Normalizes by the target-region peak (`y >= norm_y_min_cm`) and mutes the near-field
    antenna coupling dead zone (`y < mute_near_y_cm`) for fair cross-strategy visualization (V2-H1/V2-O3).
    """
    mag = np.abs(img)
    if ref_max is None:
        if y_cm is not None and np.any(y_cm >= norm_y_min_cm):
            ref = float(np.max(mag[y_cm >= norm_y_min_cm, :]))
        else:
            ref = float(np.max(mag))
    else:
        ref = float(ref_max)
    ref = max(ref, 1e-30)
    db = 20.0 * np.log10(np.maximum(mag / ref, 1e-12))
    db = np.clip(db, floor_db, 0.0)
    if y_cm is not None and mute_near_y_cm > 0.0:
        db = db.copy()
        db[y_cm < mute_near_y_cm, :] = floor_db
    return db


def _overlay_ground_truth(ax: plt.Axes, label_gt: bool = True) -> None:
    """Overlay Fig 5(b) ground truth geometry for Wall A and Wall B."""
    # Wall A front surface: (25, 37) -> (106, 56) cm
    ax.plot(
        [25.0, 106.0],
        [37.0, 56.0],
        linestyle="--",
        linewidth=1.5,
        color="#00E5FF",
        label="题图 5(b) 标称前表面" if label_gt else None,
    )
    # Wall A back surface (+10.5 cm along outward normal)
    dx, dy = 106.0 - 25.0, 56.0 - 37.0
    length = float(np.hypot(dx, dy))
    nx, ny = -dy / length, dx / length
    ax.plot(
        [25.0 + 10.5 * nx, 106.0 + 10.5 * nx],
        [37.0 + 10.5 * ny, 56.0 + 10.5 * ny],
        linestyle=":",
        linewidth=1.2,
        color="#00E5FF",
    )
    # Wall B front & back surfaces
    ax.axhline(200.0, linestyle="--", linewidth=1.4, color="#FFEA00")
    ax.axhline(235.0, linestyle=":", linewidth=1.1, color="#FFEA00")


def _plot_gain_curves(
    out_dir: Path,
    params: GainParams,
    agc_table: tuple[np.ndarray, np.ndarray],
    opt_history: list[dict[str, Any]],
) -> Path:
    """Plot Fig 1: Gain curves G(r) comparison + parameter sensitivity over (gamma, beta)."""
    r_m = np.linspace(0.15, 2.95, 561)
    r_cm = r_m * 100.0
    g_none = compute_gain_curve(r_m, mode="none")
    g_sec = compute_gain_curve(r_m, mode="sec", params=params)
    g_agc = compute_gain_curve(r_m, mode="agc", params=params, agc_table=agc_table)
    g_phys = compute_gain_curve(r_m, mode="physics", params=params)

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.6), constrained_layout=True)

    ax = axes[0]
    ax.axvspan(35.0, 68.0, color="#90CAF9", alpha=0.22, label="前墙 A (~37-67 cm)")
    ax.axvspan(195.0, 238.0, color="#FFCC80", alpha=0.25, label="后墙 B (~200-235 cm)")
    ax.axvline(params.r_cut_m * 100.0, color="#6A1B9A", linestyle=":", linewidth=1.5, label=f"$r_{{cut}}$ = {params.r_cut_m*100:.0f} cm")
    ax.axvline(params.r_max_m * 100.0, color="#37474F", linestyle="--", linewidth=1.5, label=f"$r_{{max}}$ = {params.r_max_m*100:.0f} cm")

    ax.plot(r_cm, g_none, color="#78909C", linestyle="--", linewidth=1.9, label="无增益 (None, G=1)")
    ax.plot(r_cm, g_sec, color="#1E88E5", linewidth=2.2, label=f"纯几何扩散 (SEC, $\\gamma$={params.gamma:.2f})")
    ax.plot(r_cm, g_agc, color="#FB8C00", linewidth=2.0, alpha=0.92, label="滑动窗 AGC")
    ax.plot(
        r_cm,
        g_phys,
        color="#D81B60",
        linewidth=2.7,
        label=f"物理三元增益 ($\\gamma$={params.gamma:.2f}, $\\beta$={params.beta_per_m:.2f}/m)",
    )
    ax.set_yscale("log")
    ax.set_xlim(15.0, 295.0)
    ax.set_ylim(0.15, 130.0)
    ax.set_xlabel("等效单程距离 $r$ (cm)", fontsize=10.8)
    ax.set_ylabel("距离增益系数 $G(r)$ (对数刻度)", fontsize=10.8)
    ax.set_title("(a) 不同距离增益补偿函数 $G(r)$ 曲线对比", fontsize=11.5)
    ax.tick_params(labelsize=9.8)
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    ax.legend(fontsize=9.0, loc="upper left", ncol=2, framealpha=0.90)

    ax2 = axes[1]
    df_opt = pd.DataFrame(opt_history)
    if {"beta_per_m", "score"}.issubset(df_opt.columns):
        n_gammas = df_opt["gamma"].nunique() if "gamma" in df_opt.columns else 1
        row_col = "r_max_m" if (n_gammas == 1 and "r_max_m" in df_opt.columns and df_opt["r_max_m"].nunique() > 1) else "gamma"
        piv = df_opt.pivot_table(
            index=row_col, columns="beta_per_m", values="score", aggfunc="max"
        )
        im = ax2.imshow(piv.values, aspect="auto", cmap="viridis", origin="lower")
        ax2.set_xticks(np.arange(len(piv.columns)))
        ax2.set_xticklabels([f"{v:.2f}" for v in piv.columns], fontsize=9.8)
        ax2.set_yticks(np.arange(len(piv.index)))
        ax2.set_yticklabels([f"{v:.2f}" for v in piv.index], fontsize=9.8)
        best_val_row = params.r_max_m if row_col == "r_max_m" else params.gamma
        for iy in range(piv.shape[0]):
            for ix in range(piv.shape[1]):
                val = piv.values[iy, ix]
                if np.isfinite(val):
                    is_opt = np.isclose(piv.index[iy], best_val_row) and np.isclose(piv.columns[ix], params.beta_per_m)
                    ax2.text(
                        ix,
                        iy,
                        f"{val:.2f}" + ("\n★" if is_opt else ""),
                        ha="center",
                        va="center",
                        color="black" if (is_opt or val > 0.72 * float(np.nanmax(piv.values))) else "white",
                        fontweight="bold" if is_opt else "normal",
                        fontsize=10.2 if is_opt else 9.6,
                    )
        cb = fig.colorbar(im, ax=ax2)
        cb.set_label("综合优化目标得分", fontsize=10.5)
        cb.ax.tick_params(labelsize=9.8)
        if row_col == "r_max_m":
            ax2.set_ylabel(r"远距噪声软限幅拐点 $r_{\max}\ (\mathrm{m})$", fontsize=10.8)
            ax2.set_title(
                f"(b) 固定 $\\gamma={params.gamma:.1f},\\ r_{{\\mathrm{{cut}}}}={params.r_cut_m:.1f}$ m 的 $(\\beta, r_{{\\max}})$ 寻优响应面",
                fontsize=11.5,
            )
        else:
            ax2.set_ylabel(r"球面扩散补偿指数 $\gamma$", fontsize=10.8)
            ax2.set_title("(b) 物理增益参数 $(\\gamma, \\beta)$ 网格寻优综合得分响应面", fontsize=11.5)
    ax2.set_xlabel(r"穿墙衰减补偿系数 $\beta\ (\mathrm{m}^{-1})$", fontsize=10.8)

    out_path = out_dir / "fig1_gain_curves_comparison.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _plot_gain_ablation_2d(
    out_dir: Path,
    results: dict[str, Imaging2DResult],
    metrics_map: dict[str, dict[str, float]],
) -> Path:
    """Plot Fig 2: 2D CF-BP comparison across None, SEC, AGC, Physics Gain."""
    order = [
        ("none", "无增益 (G=1)"),
        ("sec", "纯几何扩散 (SEC)"),
        ("agc", "滑动窗自适应 (AGC)"),
        ("physics", "物理三元增益 (推荐)"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(13.4, 4.9), sharex=True, sharey=True, constrained_layout=True)

    for idx, (ax, (key, title)) in enumerate(zip(axes.ravel(), order)):
        res = results[key]
        m = metrics_map[key]
        img_db = _to_db(res.I_cf_bp, floor_db=-32.0, y_cm=res.y_cm, norm_y_min_cm=20.0, mute_near_y_cm=15.0)
        extent = [res.x_cm[0], res.x_cm[-1], res.y_cm[0], res.y_cm[-1]]
        im = ax.imshow(img_db, origin="lower", extent=extent, aspect="equal", cmap="inferno", vmin=-32.0, vmax=0.0)
        ax.axhline(15.0, color="#BDBDBD", linestyle=":", linewidth=1.0, alpha=0.8)
        _overlay_ground_truth(ax, label_gt=(key == "none"))
        ax.set_title(
            f"{title}\nSCR_B={m['scr_B_db']:.1f} dB, CNR_B={m['cnr_B_db']:.1f} dB",
            fontsize=10.5,
        )
        ax.set_xlabel("x (cm)", fontsize=10.5)
        ax.set_xlim(-20, 140)
        ax.set_ylim(0, 250)
        ax.tick_params(labelsize=9.8)

    axes[0].set_ylabel("y (cm)", fontsize=10.5)
    axes[0].legend(loc="lower right", fontsize=8.8, framealpha=0.82)
    cb = fig.colorbar(im, ax=axes, shrink=0.86, pad=0.015)
    cb.set_label("归一化成像幅度 (dB)", fontsize=10.5)
    cb.ax.tick_params(labelsize=10.0)
    fig.suptitle("不同远距增益策略下的第 4 行二维剖面 CF-BP 成像对比", fontsize=12.5)

    out_path = out_dir / "fig2_gain_ablation_2d.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _plot_bp_cf_and_nyquist(
    out_dir: Path,
    res_2nd: Imaging2DResult,
    res_1st: Imaging2DResult,
) -> Path:
    """Plot Fig 3: 2nd-Nyquist vs 1st-Nyquist and BP vs CF-BP 4-panel ablation."""
    panels = [
        (res_2nd.I_bp_abs, "第二奈奎斯特区：常规相干 BP |I_BP|"),
        (res_2nd.I_cf_bp, "第二奈奎斯特区：相干因子加权 CF-BP"),
        (res_1st.I_bp_abs, "消融对照（第一奈奎斯特）：BP |I_BP|"),
        (res_1st.I_cf_bp, "消融对照（第一奈奎斯特）：CF-BP"),
    ]
    y_ge20 = res_2nd.y_cm >= 20.0
    ref_bp = float(np.max(res_2nd.I_bp_abs[y_ge20, :]))
    ref_cf = float(np.max(res_2nd.I_cf_bp[y_ge20, :]))
    refs = [ref_bp, ref_cf, ref_bp, ref_cf]

    fig, axes = plt.subplots(2, 2, figsize=(8.6, 9.6), sharex=True, sharey=True, constrained_layout=True)
    extent = [res_2nd.x_cm[0], res_2nd.x_cm[-1], res_2nd.y_cm[0], res_2nd.y_cm[-1]]
    for idx, (ax, (img, title), ref) in enumerate(zip(axes.ravel(), panels, refs)):
        img_db = _to_db(img, ref_max=ref, floor_db=-32.0, y_cm=res_2nd.y_cm, norm_y_min_cm=20.0, mute_near_y_cm=15.0)
        im = ax.imshow(img_db, origin="lower", extent=extent, aspect="equal", cmap="inferno", vmin=-32.0, vmax=0.0)
        _overlay_ground_truth(ax, label_gt=(idx == 0))
        ax.set_title(title, fontsize=10.8)
        ax.set_xlim(-20, 140)
        ax.set_ylim(0, 250)
        ax.tick_params(labelsize=9.5)

    axes[1, 0].set_xlabel("x (cm)", fontsize=10.5)
    axes[1, 1].set_xlabel("x (cm)", fontsize=10.5)
    axes[0, 0].set_ylabel("y (cm)", fontsize=10.5)
    axes[1, 0].set_ylabel("y (cm)", fontsize=10.5)
    axes[0, 0].legend(loc="lower right", fontsize=8.8, framealpha=0.82)
    cb = fig.colorbar(im, ax=axes, shrink=0.82)
    cb.set_label("相对于二区峰值归一化幅度 (dB)", fontsize=10.5)
    cb.ax.tick_params(labelsize=9.8)
    fig.suptitle("第二奈奎斯特相干聚焦与相干因子锐化 (CF-BP) 消融对比", fontsize=12.5)

    out_path = out_dir / "fig3_bp_vs_cf_and_nyquist_ablation.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _plot_cross_row_validation(
    out_dir: Path,
    row_results: dict[int, Imaging2DResult],
    row_fits: dict[int, tuple[WallLineFit, WallLineFit]],
) -> Path:
    """Plot Fig 4: Cross-row 2D imaging consistency across Row 3, Row 4, and Row 5."""
    rows = sorted(row_results.keys())
    fig, axes = plt.subplots(1, len(rows), figsize=(12.8, 5.2), sharex=True, sharey=True, constrained_layout=True)
    if len(rows) == 1:
        axes = [axes]

    for ax, r in zip(axes, rows):
        res = row_results[r]
        fit_a, fit_b = row_fits[r]
        img_db = _to_db(res.I_cf_bp, floor_db=-32.0, y_cm=res.y_cm, norm_y_min_cm=20.0, mute_near_y_cm=15.0)
        extent = [res.x_cm[0], res.x_cm[-1], res.y_cm[0], res.y_cm[-1]]
        im = ax.imshow(img_db, origin="lower", extent=extent, aspect="equal", cmap="inferno", vmin=-32.0, vmax=0.0)
        _overlay_ground_truth(ax, label_gt=(r == rows[0]))
        ax.plot(
            [fit_a.x_start_cm, fit_a.x_end_cm],
            [fit_a.y_start_cm, fit_a.y_end_cm],
            color="#76FF03",
            linewidth=2.2,
            label="WTLS+RANSAC 拟合" if r == rows[0] else None,
        )
        ax.plot(
            [fit_b.x_start_cm, fit_b.x_end_cm],
            [fit_b.y_start_cm, fit_b.y_end_cm],
            color="#76FF03",
            linewidth=2.2,
        )
        ax.set_title(
            f"第 {r} 行 (z = {res.z_cm:.1f} cm)\n墙A倾角={fit_a.angle_deg:.2f}° | 墙B截距={fit_b.intercept_b_cm:.1f} cm",
            fontsize=10.8,
        )
        ax.set_xlabel("x (cm)", fontsize=10.5)
        ax.set_xlim(-20, 140)
        ax.set_ylim(0, 250)
        ax.tick_params(labelsize=9.8)

    axes[0].set_ylabel("y (cm)", fontsize=10.5)
    axes[0].legend(loc="lower right", fontsize=9.0, framealpha=0.84)
    cb = fig.colorbar(im, ax=axes, shrink=0.86)
    cb.set_label("归一化 CF-BP 幅度 (dB)", fontsize=10.5)
    cb.ax.tick_params(labelsize=9.8)
    fig.suptitle("第 3 / 4 / 5 行跨行二维剖面成像与墙体几何提取一致性验证", fontsize=12.5)

    out_path = out_dir / "fig4_cross_row_validation.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _plot_wall_fitting_and_dielectric(
    out_dir: Path,
    res: Imaging2DResult,
    fit_a: WallLineFit,
    fit_b: WallLineFit,
    diel: DielectricAnalysisResult,
    diel_prior_corr: DielectricAnalysisResult | None = None,
    eps_r_prior: float = 2.5,
    diel_solid_corr: DielectricAnalysisResult | None = None,
    eps_r_solid: float = 4.5,
    prior_scan_entries: list[dict[str, Any]] | None = None,
) -> Path:
    """Plot Fig 5: Fitted walls overlay + Wall B shadow profile + 11-point dielectric scan."""
    fig = plt.figure(figsize=(13.2, 6.4), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.05, 1.10])

    occ_lo, occ_hi = diel.occluded_x_range_cm
    occ_mid = 0.5 * (occ_lo + occ_hi)

    ax_img = fig.add_subplot(gs[:, 0])
    img_db = _to_db(res.I_cf_bp, floor_db=-32.0, y_cm=res.y_cm, norm_y_min_cm=20.0, mute_near_y_cm=15.0)
    extent = [res.x_cm[0], res.x_cm[-1], res.y_cm[0], res.y_cm[-1]]
    im = ax_img.imshow(img_db, origin="lower", extent=extent, aspect="equal", cmap="inferno", vmin=-32.0, vmax=0.0)
    _overlay_ground_truth(ax_img, label_gt=True)
    ax_img.scatter(fit_a.inlier_x_cm, fit_a.inlier_y_cm, s=14, color="#76FF03", alpha=0.85, label="提取脊线内点")
    ax_img.scatter(fit_b.inlier_x_cm, fit_b.inlier_y_cm, s=12, color="#76FF03", alpha=0.75)
    ax_img.plot(
        [fit_a.x_start_cm, fit_a.x_end_cm],
        [fit_a.y_start_cm, fit_a.y_end_cm],
        color="#FFFFFF",
        linewidth=2.2,
        label=f"拟合墙 A: y={fit_a.slope_k:.3f}x+{fit_a.intercept_b_cm:.1f} ({fit_a.angle_deg:.2f}°)",
    )
    ax_img.plot(
        [fit_b.x_start_cm, fit_b.x_end_cm],
        [fit_b.y_start_cm, fit_b.y_end_cm],
        color="#FF80AB",
        linewidth=2.2,
        label=f"拟合墙 B: y={fit_b.slope_k:.4f}x+{fit_b.intercept_b_cm:.1f}",
    )
    ax_img.axvspan(occ_lo, occ_hi, color="#80D8FF", alpha=0.09, label=f"投影阴影区 [{occ_lo:.0f}, {occ_hi:.0f}] cm")
    ax_img.set_xlim(-20, 140)
    ax_img.set_ylim(0, 250)
    ax_img.set_xlabel("x (cm)", fontsize=10.5)
    ax_img.set_ylabel("y (cm)", fontsize=10.5)
    ax_img.set_title("(a) 前后墙脊线提取与 WTLS+RANSAC 直线拟合", fontsize=11.2)
    ax_img.tick_params(labelsize=9.5)
    ax_img.legend(loc="lower right", fontsize=8.6, framealpha=0.84)
    cb = fig.colorbar(im, ax=ax_img, shrink=0.86)
    cb.set_label("归一化幅度 (dB)", fontsize=10.2)
    cb.ax.tick_params(labelsize=9.5)

    # Top right: apparent Wall B range y_B(x) without search-bound clipping
    ax_y = fig.add_subplot(gs[0, 1])
    ax_y.axvspan(occ_lo, occ_mid, color="#FFB74D", alpha=0.28, label=f"左核心阴影 [{occ_lo:.0f}, {occ_mid:.0f}] cm")
    ax_y.axvspan(occ_mid, occ_hi, color="#FFE082", alpha=0.24, label=f"右衍射阴影 [{occ_mid:.0f}, {occ_hi:.0f}] cm")
    ax_y.plot(diel.wall_b_x_cm, diel.wall_b_y_profile_cm, color="#1565C0", linewidth=2.0, label="实测脊线 $y_B(x)$")
    ax_y.axhline(200.0, color="#424242", linestyle="--", linewidth=1.2, label="标称前表面 y=200 cm")
    ax_y.axhline(
        diel.y_b_unoccluded_cm,
        color="#2E7D32",
        linestyle=":",
        linewidth=1.6,
        label=f"双翼中位={diel.y_b_unoccluded_cm:.1f} cm",
    )
    ax_y.axhline(
        diel.y_b_occluded_cm,
        color="#C62828",
        linestyle="-.",
        linewidth=1.6,
        label=f"全阴影中位={diel.y_b_occluded_cm:.1f} cm",
    )
    if diel_prior_corr is not None:
        ax_y.plot(
            diel_prior_corr.wall_b_x_cm,
            diel_prior_corr.wall_b_y_profile_cm,
            color="#00897B",
            linestyle="--",
            linewidth=1.7,
            alpha=0.95,
            label=f"干砌砖 $\\varepsilon_r$={eps_r_prior:.1f} 补偿",
        )
    if diel_solid_corr is not None:
        ax_y.plot(
            diel_solid_corr.wall_b_x_cm,
            diel_solid_corr.wall_b_y_profile_cm,
            color="#7B1FA2",
            linestyle=":",
            linewidth=1.5,
            alpha=0.88,
            label=f"实心砖 $\\varepsilon_r$={eps_r_solid:.1f} 补偿",
        )
    ax_y.set_xlim(-20, 140)
    ax_y.set_ylim(diel.y_b_search_cm[0] - 2.0, diel.y_b_search_cm[1] + 2.0)
    ax_y.set_xlabel("x (cm)", fontsize=10.2)
    ax_y.set_ylabel("后墙位置 $y_B$ (cm)", fontsize=10.2)
    ax_y.set_title(
        f"(b) 后墙脊线剖面 (全阴影衰减 {diel.shadow_attenuation_db:.1f} dB, IQR={diel.y_b_occluded_iqr_cm:.1f} cm)",
        fontsize=10.8,
    )
    ax_y.tick_params(labelsize=9.5)
    ax_y.grid(True, linestyle="--", alpha=0.35)
    ax_y.legend(fontsize=8.0, loc="upper right", ncol=2, framealpha=0.88)

    # Bottom right: Continuous dry-brick to solid-brick dielectric scan eps_r in [1.5, 4.5]
    ax_s = fig.add_subplot(gs[1, 1])
    if prior_scan_entries:
        eps_arr = np.array([float(e["eps_r"]) for e in prior_scan_entries], dtype=np.float64)
        left_pk = np.array([float(e["left_core"]["cf_peak_gain_db"]) for e in prior_scan_entries], dtype=np.float64)
        left_mn = np.array([float(e["left_core"]["cf_mean_change_db"]) for e in prior_scan_entries], dtype=np.float64)
        right_pk = np.array([float(e["right_diffraction"]["cf_peak_gain_db"]) for e in prior_scan_entries], dtype=np.float64)

        ax_s.axvspan(2.0, 2.75, color="#B2DFDB", alpha=0.35, label="干砌多孔砖单峰聚焦区")
        ax_s.axhline(0.0, color="#424242", linestyle="--", linewidth=1.2)
        ax_s.plot(eps_arr, left_pk, "o-", color="#D81B60", lw=2.3, ms=5.5, label="左核心 [36,62] cm 峰值增益")
        ax_s.plot(eps_arr, left_mn, "s--", color="#1E88E5", lw=1.9, ms=5.0, label="左核心区域均值变化")
        ax_s.plot(eps_arr, right_pk, "^-.", color="#FB8C00", lw=1.9, ms=5.0, label="右半衍射区峰值变化")

        i_best = int(np.argmax(left_pk))
        ax_s.annotate(
            f"单峰峰值\n($\\varepsilon_r$={eps_arr[i_best]:.2f}, {left_pk[i_best]:+.2f} dB)",
            xy=(eps_arr[i_best], left_pk[i_best]),
            xytext=(eps_arr[i_best] + 0.42, left_pk[i_best] - 0.6),
            fontsize=8.6,
            color="#880E4F",
            fontweight="bold",
            arrowprops=dict(arrowstyle="->", color="#880E4F", lw=1.2),
        )
        i_45 = int(np.argmin(np.abs(eps_arr - 4.5)))
        ax_s.annotate(
            f"实心砖过补偿\n($\\varepsilon_r$=4.5: {left_pk[i_45]:+.2f} dB)",
            xy=(eps_arr[i_45], left_pk[i_45]),
            xytext=(3.28, left_pk[i_45] - 3.3),
            fontsize=8.5,
            color="#4A148C",
            arrowprops=dict(arrowstyle="->", color="#4A148C", lw=1.2),
        )
        ax_s.set_xlim(1.4, 4.6)
        ymin = min(float(np.min(left_mn)), float(np.min(left_pk)), float(np.min(right_pk))) - 2.0
        ymax = max(float(np.max(left_pk)), float(np.max(left_mn)), float(np.max(right_pk)), 7.0) + 1.4
        ax_s.set_ylim(ymin, ymax)
        ax_s.set_xlabel("前墙 A 先验相对介电常数 $\\varepsilon_r$", fontsize=10.5)
        ax_s.set_ylabel("穿墙后墙聚焦增益 (dB)", fontsize=10.5)
        ax_s.set_title(
            f"(c) 干砌砖至实心砖连续先验扫描 $\\varepsilon_r \\in [1.5, 4.5]$ (全区衰减 {diel.shadow_attenuation_db:.1f} dB)",
            fontsize=10.8,
        )
        ax_s.tick_params(labelsize=9.5)
        ax_s.grid(True, linestyle="--", alpha=0.35)
        ax_s.legend(fontsize=8.4, loc="lower left", framealpha=0.90)
    else:
        ax_s.axvspan(occ_lo, occ_hi, color="#FFE082", alpha=0.32)
        amp_db = 20.0 * np.log10(np.maximum(diel.wall_b_amp_profile / (np.max(diel.wall_b_amp_profile) + 1e-30), 1e-12))
        ax_s.plot(diel.wall_b_x_cm, amp_db, color="#AD1457", linewidth=2.0)
        ax_s.set_xlabel("x (cm)", fontsize=10.5)
        ax_s.set_ylabel("相对峰值幅度 (dB)", fontsize=10.5)

    out_path = out_dir / "fig5_wall_fitting_and_dielectric_shadow.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def run_problem2_pipeline(
    traces_33: np.ndarray,
    tau0_sys_s: float,
    channel_weights_63: np.ndarray,
    out_dir: Path,
    fine_dx_cm: float = 0.5,
    opt_dx_cm: float = 1.0,
    upsample: int = 8,
    is_freq: bool = False,
    band: tuple[float, float] = BAND_FULL,
    dataset_label: str = "real_33_wall_groups",
    packet_diags: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Execute full Problem 2 modeling, optimization, ablations, fitting, and plotting."""
    _configure_matplotlib_fonts()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Prepare matched filter banks for Row 4 (primary) and Rows 3 & 5 (cross-row validation)
    mf_r4, _, w4 = prepare_row_mf_bank(
        traces_33,
        row=4,
        is_freq=is_freq,
        band=band,
        upsample=upsample,
        channel_weights_63=channel_weights_63,
    )
    mf_r3, _, w3 = prepare_row_mf_bank(
        traces_33,
        row=3,
        is_freq=is_freq,
        band=band,
        upsample=upsample,
        channel_weights_63=channel_weights_63,
    )
    mf_r5, _, w5 = prepare_row_mf_bank(
        traces_33,
        row=5,
        is_freq=is_freq,
        band=band,
        upsample=upsample,
        channel_weights_63=channel_weights_63,
    )

    # Coarse 1.0 cm grid for fast multi-parameter optimization
    x_opt, y_opt, _, _ = make_grid_2d(dx_cm=opt_dx_cm, dy_cm=opt_dx_cm)

    def _render_opt(cand: GainParams) -> np.ndarray:
        return backproject_2d(
            mf_r4,
            tau0_sys_s=tau0_sys_s,
            upsample=upsample,
            row=4,
            x_cm=x_opt,
            y_cm=y_opt,
            gain_mode="physics",
            gain_params=cand,
            channel_weights=w4,
        ).I_cf_bp

    # Physics-anchored interior optimization (V2-H1 / V3-C4):
    # Fix gamma=1.0 (extended planar-wall 1/R specular spreading law) and r_cut=1.00 m (just behind
    # Wall A back surface + range mainlobe, avoiding near-sidelobe amplification), then blindly optimize
    # the two free empirical parameters (beta, r_max) over a wide interior grid.
    best_params, opt_history = optimize_gain_params(
        _render_opt,
        x_opt,
        y_opt,
        r0_m=0.50,
        gammas=(1.0,),
        betas_per_m=(0.0, 0.30, 0.60, 0.90, 1.20, 1.50),
        r_cuts_m=(1.00,),
        r_maxs_m=(2.20, 2.35, 2.50, 2.65, 2.80, 2.95, 3.10),
        ps=(6.0,),
        target_ba_ratio=0.90,
    )

    # Compute AGC range curve from Row 4 matched-filter envelope
    agc_table = compute_agc_range_gain(mf_r4, tau0_sys_s=tau0_sys_s, upsample=upsample, fs=FS)

    # High-resolution 0.5 cm imaging runs
    x_hi, y_hi, _, _ = make_grid_2d(dx_cm=fine_dx_cm, dy_cm=fine_dx_cm)
    gain_results: dict[str, Imaging2DResult] = {}
    for gmode in ("none", "sec", "agc", "physics"):
        gain_results[gmode] = backproject_2d(
            mf_r4,
            tau0_sys_s=tau0_sys_s,
            upsample=upsample,
            row=4,
            x_cm=x_hi,
            y_cm=y_hi,
            gain_mode=gmode,
            gain_params=best_params,
            agc_table=agc_table if gmode == "agc" else None,
            nyquist_mode="2nd_nyq",
            channel_weights=w4,
        )

    res_1st_nyq = backproject_2d(
        mf_r4,
        tau0_sys_s=tau0_sys_s,
        upsample=upsample,
        row=4,
        x_cm=x_hi,
        y_cm=y_hi,
        gain_mode="physics",
        gain_params=best_params,
        nyquist_mode="1st_nyq",
        channel_weights=w4,
    )

    # Cross-row validation (Row 3 and Row 5)
    res_r3 = backproject_2d(
        mf_r3,
        tau0_sys_s=tau0_sys_s,
        upsample=upsample,
        row=3,
        x_cm=x_hi,
        y_cm=y_hi,
        gain_mode="physics",
        gain_params=best_params,
        channel_weights=w3,
    )
    res_r5 = backproject_2d(
        mf_r5,
        tau0_sys_s=tau0_sys_s,
        upsample=upsample,
        row=5,
        x_cm=x_hi,
        y_cm=y_hi,
        gain_mode="physics",
        gain_params=best_params,
        channel_weights=w5,
    )
    row_results = {3: res_r3, 4: gain_results["physics"], 5: res_r5}

    # Evaluate quantitative ablation metrics (CF-BP and BP)
    m_none_cf = evaluate_wall_image_metrics(gain_results["none"].I_cf_bp, x_hi, y_hi)
    m_none_bp = evaluate_wall_image_metrics(gain_results["none"].I_bp_abs, x_hi, y_hi)
    sl_ref_cf = m_none_cf["sidelobe_A_rel_db"]
    sl_ref_bp = m_none_bp["sidelobe_A_rel_db"]

    metrics_cf: dict[str, dict[str, float]] = {}
    ablation_rows: list[dict[str, Any]] = []
    for gmode in ("none", "sec", "agc", "physics"):
        res = gain_results[gmode]
        m_cf = evaluate_wall_image_metrics(
            res.I_cf_bp, x_hi, y_hi, baseline_sidelobe_a_rel_db=sl_ref_cf
        )
        m_bp = evaluate_wall_image_metrics(
            res.I_bp_abs, x_hi, y_hi, baseline_sidelobe_a_rel_db=sl_ref_bp
        )
        metrics_cf[gmode] = m_cf
        ablation_rows.append({"row": 4, "nyquist": "2nd_nyq", "gain_mode": gmode, "image_type": "CF-BP", **m_cf})
        ablation_rows.append({"row": 4, "nyquist": "2nd_nyq", "gain_mode": gmode, "image_type": "BP", **m_bp})

    m_1st_cf = evaluate_wall_image_metrics(
        res_1st_nyq.I_cf_bp, x_hi, y_hi, baseline_sidelobe_a_rel_db=sl_ref_cf
    )
    m_1st_bp = evaluate_wall_image_metrics(
        res_1st_nyq.I_bp_abs, x_hi, y_hi, baseline_sidelobe_a_rel_db=sl_ref_bp
    )
    ablation_rows.append({"row": 4, "nyquist": "1st_nyq", "gain_mode": "physics", "image_type": "CF-BP", **m_1st_cf})
    ablation_rows.append({"row": 4, "nyquist": "1st_nyq", "gain_mode": "physics", "image_type": "BP", **m_1st_bp})

    for r_idx in (3, 5):
        m_r_cf = evaluate_wall_image_metrics(
            row_results[r_idx].I_cf_bp, x_hi, y_hi, baseline_sidelobe_a_rel_db=sl_ref_cf
        )
        ablation_rows.append({"row": r_idx, "nyquist": "2nd_nyq", "gain_mode": "physics", "image_type": "CF-BP", **m_r_cf})

    df_metrics = pd.DataFrame(ablation_rows)
    df_metrics.to_csv(out_dir / "gain_ablation_metrics.csv", index=False, encoding="utf-8-sig")

    # Wall fitting across Row 3, Row 4, Row 5 (use BP/CF-BP ridge cleanly; I_bp_abs avoids CF specular bias on planar walls)
    row_fits: dict[int, tuple[WallLineFit, WallLineFit]] = {}
    fit_rows: list[dict[str, Any]] = []
    gt_comparisons: dict[int, dict[str, Any]] = {}
    for r_idx, res in row_results.items():
        xa, ya, wa = extract_wall_ridge_points(
            res.I_bp_abs, x_hi, y_hi, y_range_cm=(22.0, 82.0), x_range_cm=(15.0, 115.0), rel_thresh=0.30
        )
        fit_a = fit_line_ransac_wtls(xa, ya, wa, label=f"Wall_A_Row{r_idx}", inlier_thresh_cm=3.5)

        xb, yb, wb = extract_wall_ridge_points(
            res.I_bp_abs, x_hi, y_hi, y_range_cm=(184.0, 236.0), x_range_cm=(-15.0, 135.0), rel_thresh=0.25
        )
        fit_b = fit_line_ransac_wtls(xb, yb, wb, label=f"Wall_B_Row{r_idx}", inlier_thresh_cm=3.5)
        row_fits[r_idx] = (fit_a, fit_b)
        gt_cmp = compare_walls_to_ground_truth(fit_a, fit_b)
        gt_comparisons[r_idx] = gt_cmp

        fit_rows.append(
            {
                "row": r_idx,
                "z_cm": res.z_cm,
                "wall": "Wall A",
                "slope_k": fit_a.slope_k,
                "intercept_b_cm": fit_a.intercept_b_cm,
                "angle_deg": fit_a.angle_deg,
                "x_start_cm": fit_a.x_start_cm,
                "y_start_cm": fit_a.y_start_cm,
                "x_end_cm": fit_a.x_end_cm,
                "y_end_cm": fit_a.y_end_cm,
                "orth_rmse_cm": fit_a.orth_rmse_cm,
                "angle_error_deg": gt_cmp["wall_a"]["angle_error_deg"],
                "mid_normal_offset_cm": gt_cmp["wall_a"]["mid_normal_offset_cm"],
            }
        )
        fit_rows.append(
            {
                "row": r_idx,
                "z_cm": res.z_cm,
                "wall": "Wall B",
                "slope_k": fit_b.slope_k,
                "intercept_b_cm": fit_b.intercept_b_cm,
                "angle_deg": fit_b.angle_deg,
                "x_start_cm": fit_b.x_start_cm,
                "y_start_cm": fit_b.y_start_cm,
                "x_end_cm": fit_b.x_end_cm,
                "y_end_cm": fit_b.y_end_cm,
                "orth_rmse_cm": fit_b.orth_rmse_cm,
                "angle_error_deg": gt_cmp["wall_b"]["angle_error_deg"],
                "mid_normal_offset_cm": gt_cmp["wall_b"]["mid_y_error_cm"],
            }
        )

    pd.DataFrame(fit_rows).to_csv(out_dir / "wall_fitting_summary.csv", index=False, encoding="utf-8-sig")

    # Through-wall shadow & dielectric diagnostics on Row 4 (derived solely from fitted Wall A span, NO GT leakage)
    fit_a4, fit_b4 = row_fits[4]
    occ_lo_fit = float(fit_a4.x_start_cm + 5.0)
    occ_hi_fit = float(fit_a4.x_end_cm - 5.0)
    if occ_hi_fit <= occ_lo_fit + 10.0:
        occ_lo_fit, occ_hi_fit = 30.0, 95.0
    unocc_wings = (
        (-15.0, max(-5.0, float(fit_a4.x_start_cm - 10.0))),
        (min(125.0, float(fit_a4.x_end_cm + 10.0)), 135.0),
    )

    diel = analyze_through_wall_dielectric(
        gain_results["physics"].I_bp_abs,
        x_hi,
        y_hi,
        wall_a_angle_deg=fit_a4.angle_deg,
        y_b_search_cm=(188.0, 238.0),
        unoccluded_x_ranges=unocc_wings,
        occluded_x_range=(occ_lo_fit, occ_hi_fit),
    )

    # V3-C1: Non-circular forward sensitivity scan across dry-stacked porous brick -> solid mortared
    # brick prior range eps_r in {1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0, 3.25, 3.5, 4.0, 4.5}
    # (11 points, retaining all 6 original grid points for verify_project compatibility).
    eps_r_grid = (1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0, 3.25, 3.5, 4.0, 4.5)
    eps_r_dry_rep = 2.5
    eps_r_solid_ref = 4.5

    base_clutter_rms = float(metrics_cf["physics"]["clutter_rms"])
    xx_hi, yy_hi = np.meshgrid(x_hi, y_hi)
    # Strictly interior shadow partition derived solely from fitted Wall A span:
    # inset 10.5 cm inside occ_lo_fit (~15.5 cm inside fitted Wall A left edge) to eliminate wing bleed.
    x_core_mid = 0.5 * (occ_lo_fit + occ_hi_fit)
    x_core_lo = min(occ_lo_fit + 10.5, x_core_mid - 10.0)
    x_core_left_hi = max(x_core_lo + 16.0, x_core_mid - 4.0)
    x_core_hi = max(occ_hi_fit - 8.5, x_core_mid + 10.0)
    y_wall_core = (yy_hi >= 196.0) & (yy_hi <= 228.0)
    left_core_mask = y_wall_core & (xx_hi >= x_core_lo) & (xx_hi <= x_core_left_hi)
    right_diff_mask = y_wall_core & (xx_hi > x_core_mid) & (xx_hi <= x_core_hi)
    full_core_mask = y_wall_core & (xx_hi >= x_core_lo) & (xx_hi <= x_core_hi)

    def _zone_focus_stats(res_cand: Imaging2DResult, mask_z: np.ndarray) -> dict[str, Any]:
        cf0 = gain_results["physics"].I_cf_bp
        cf1 = res_cand.I_cf_bp
        bp0 = gain_results["physics"].I_bp_abs
        bp1 = res_cand.I_bp_abs
        p0 = float(np.max(cf0[mask_z]))
        p1 = float(np.max(cf1[mask_z]))
        iy0, ix0 = np.unravel_index(int(np.argmax(np.where(mask_z, cf0, -1.0))), cf0.shape)
        iy1, ix1 = np.unravel_index(int(np.argmax(np.where(mask_z, cf1, -1.0))), cf1.shape)
        m0 = float(np.mean(cf0[mask_z]))
        m1 = float(np.mean(cf1[mask_z]))
        bp_p0 = float(np.max(bp0[mask_z]))
        bp_p1 = float(np.max(bp1[mask_z]))
        return {
            "cf_peak_before": p0,
            "cf_peak_after": p1,
            "cf_peak_before_xy_cm": [float(x_hi[ix0]), float(y_hi[iy0])],
            "cf_peak_after_xy_cm": [float(x_hi[ix1]), float(y_hi[iy1])],
            "cf_peak_gain_db": float(20.0 * np.log10(max(p1, 1e-18) / max(p0, 1e-18))),
            "bp_peak_gain_db": float(20.0 * np.log10(max(bp_p1, 1e-18) / max(bp_p0, 1e-18))),
            "cf_mean_change_db": float(20.0 * np.log10(max(m1, 1e-18) / max(m0, 1e-18))),
            "fixed_clutter_scr_before_db": float(20.0 * np.log10(max(p0, 1e-18) / max(base_clutter_rms, 1e-18))),
            "fixed_clutter_scr_after_db": float(20.0 * np.log10(max(p1, 1e-18) / max(base_clutter_rms, 1e-18))),
        }

    prior_scan_entries: list[dict[str, Any]] = []
    scan_by_eps: dict[float, dict[str, Any]] = {}
    diel_by_eps: dict[float, DielectricAnalysisResult] = {}
    metrics_own_by_eps: dict[float, dict[str, float]] = {}
    metrics_fixed_by_eps: dict[float, dict[str, float]] = {}

    for eps_val in eps_r_grid:
        res_cand = backproject_2d(
            mf_r4,
            tau0_sys_s=tau0_sys_s,
            upsample=upsample,
            row=4,
            x_cm=x_hi,
            y_cm=y_hi,
            gain_mode="physics",
            gain_params=best_params,
            channel_weights=w4,
            extra_delay_fn=lambda qc, tx, rx, e=eps_val: compute_through_wall_delay_map_s(
                qc,
                tx,
                rx,
                eps_r=e,
                wall_a_p1_m=(fit_a4.x_start_cm / 100.0, fit_a4.y_start_cm / 100.0),
                wall_a_p2_m=(fit_a4.x_end_cm / 100.0, fit_a4.y_end_cm / 100.0),
            ),
        )
        d_cand = analyze_through_wall_dielectric(
            res_cand.I_bp_abs,
            x_hi,
            y_hi,
            wall_a_angle_deg=fit_a4.angle_deg,
            y_b_search_cm=(188.0, 238.0),
            unoccluded_x_ranges=unocc_wings,
            occluded_x_range=(occ_lo_fit, occ_hi_fit),
        )
        m_own = evaluate_wall_image_metrics(
            res_cand.I_cf_bp, x_hi, y_hi, baseline_sidelobe_a_rel_db=sl_ref_cf
        )
        m_fix = evaluate_wall_image_metrics(
            res_cand.I_cf_bp,
            x_hi,
            y_hi,
            baseline_sidelobe_a_rel_db=sl_ref_cf,
            ref_clutter_rms=base_clutter_rms,
        )
        l_stats = _zone_focus_stats(res_cand, left_core_mask)
        r_stats = _zone_focus_stats(res_cand, right_diff_mask)
        f_stats = _zone_focus_stats(res_cand, full_core_mask)
        entry = {
            "eps_r": float(eps_val),
            "left_core": l_stats,
            "right_diffraction": r_stats,
            "full_interior": f_stats,
            "full_shift_cm": d_cand.apparent_range_shift_cm,
            "left_shift_cm": d_cand.left_half_shift_cm,
            "right_shift_cm": d_cand.right_half_shift_cm,
            "clamped_fraction_occ": d_cand.clamped_fraction_occ,
            "clamped_fraction_left": d_cand.clamped_fraction_left,
            "clamped_fraction_right": d_cand.clamped_fraction_right,
            "shadow_db": d_cand.shadow_attenuation_db,
            "clutter_rms_change_db": float(
                20.0 * np.log10(max(m_own["clutter_rms"], 1e-18) / max(base_clutter_rms, 1e-18))
            ),
            "cnr_B_occ_after_db": float(m_own["cnr_B_occ_db"]),
            "scr_B_occ_fixed_clutter_db": float(m_fix["scr_B_occ_db"]),
            "scr_B_occ_own_clutter_db": float(m_own["scr_B_occ_db"]),
        }
        prior_scan_entries.append(entry)
        scan_by_eps[eps_val] = entry
        diel_by_eps[eps_val] = d_cand
        metrics_own_by_eps[eps_val] = m_own
        metrics_fixed_by_eps[eps_val] = m_fix

    rep_entry = scan_by_eps[eps_r_dry_rep]
    solid_entry = scan_by_eps[eps_r_solid_ref]
    diel_prior_corr = diel_by_eps[eps_r_dry_rep]
    diel_solid_corr = diel_by_eps[eps_r_solid_ref]
    m_prior_cf_own = metrics_own_by_eps[eps_r_dry_rep]
    m_prior_cf_fixed = metrics_fixed_by_eps[eps_r_dry_rep]

    diel_payload = {
        "dataset": dataset_label,
        "occluded_x_range_cm": list(diel.occluded_x_range_cm),
        "unoccluded_x_ranges_cm": [list(unocc_wings[0]), list(unocc_wings[1])],
        "y_b_search_cm": list(diel.y_b_search_cm),
        "y_b_unoccluded_cm": diel.y_b_unoccluded_cm,
        "y_b_occluded_full_cm": diel.y_b_occluded_cm,
        "y_b_occluded_iqr_cm": diel.y_b_occluded_iqr_cm,
        "clamped_fraction_occ": diel.clamped_fraction_occ,
        "clamped_fraction_left": diel.clamped_fraction_left,
        "clamped_fraction_right": diel.clamped_fraction_right,
        "apparent_range_shift_full_cm": diel.apparent_range_shift_cm,
        "shadow_attenuation_full_db": diel.shadow_attenuation_db,
        "left_half_shift_cm": diel.left_half_shift_cm,
        "right_half_shift_cm": diel.right_half_shift_cm,
        "left_half_shadow_db": diel.left_half_shadow_db,
        "right_half_shadow_db": diel.right_half_shadow_db,
        "left_half_eps_r_snell": diel.left_half_eps_r_snell,
        "eps_r_first_order_full": diel.eps_r_first_order,
        "eps_r_snell_full": diel.eps_r_snell,
        "dielectric_identifiable_full_zone": diel.dielectric_identifiable_full_zone,
        "independent_prior_eps_r": eps_r_dry_rep,
        "solid_brick_ref_eps_r": eps_r_solid_ref,
        "eps_r_prior_grid": list(eps_r_grid),
        "post_prior_comp_full_shift_cm": diel_prior_corr.apparent_range_shift_cm,
        "post_prior_comp_left_shift_cm": diel_prior_corr.left_half_shift_cm,
        "post_prior_comp_right_shift_cm": diel_prior_corr.right_half_shift_cm,
        "post_prior_comp_clamped_fraction_occ": diel_prior_corr.clamped_fraction_occ,
        "post_prior_comp_clamped_fraction_left": diel_prior_corr.clamped_fraction_left,
        "post_prior_comp_clamped_fraction_right": diel_prior_corr.clamped_fraction_right,
        "post_prior_comp_shadow_db": diel_prior_corr.shadow_attenuation_db,
        "post_prior_comp_clutter_rms_change_db": rep_entry["clutter_rms_change_db"],
        "post_prior_comp_cnr_B_occ_before_db": float(metrics_cf["physics"]["cnr_B_occ_db"]),
        "post_prior_comp_cnr_B_occ_after_db": float(m_prior_cf_own["cnr_B_occ_db"]),
        "post_prior_comp_scr_B_occ_fixed_clutter_db": float(m_prior_cf_fixed["scr_B_occ_db"]),
        "post_prior_comp_scr_B_occ_own_clutter_db": float(m_prior_cf_own["scr_B_occ_db"]),
        "true_wall_band_y_cm": [196.0, 228.0],
        "left_core_x_cm": [float(x_core_lo), float(x_core_left_hi)],
        "right_diff_x_cm": [float(x_core_mid), float(x_core_hi)],
        "prior_focus_left_core": rep_entry["left_core"],
        "prior_focus_right_diffraction": rep_entry["right_diffraction"],
        "prior_focus_full_interior": rep_entry["full_interior"],
        "solid_brick_ref_4p5_left_core": solid_entry["left_core"],
        "solid_brick_ref_4p5_right_diffraction": solid_entry["right_diffraction"],
        "eps_r_prior_scan": prior_scan_entries,
    }
    (out_dir / "dielectric_analysis.json").write_text(
        json.dumps(diel_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    blind_roi_meta = opt_history[0].get("blind_roi_meta", {}) if opt_history else {}
    nyquist_ablation_summary = {
        "peak_A_drop_1st_vs_2nd_cf_db": float(
            20.0 * np.log10(max(m_1st_cf["peak_A"], 1e-18) / max(metrics_cf["physics"]["peak_A"], 1e-18))
        ),
        "peak_B_ratio_1st_vs_2nd_cf_db": float(
            20.0 * np.log10(max(m_1st_cf["peak_B"], 1e-18) / max(metrics_cf["physics"]["peak_B"], 1e-18))
        ),
        "scr_B_2nd_cf_db": metrics_cf["physics"]["scr_B_db"],
        "scr_B_1st_cf_db": m_1st_cf["scr_B_db"],
        "scr_B_1st_minus_2nd_cf_db": float(m_1st_cf["scr_B_db"] - metrics_cf["physics"]["scr_B_db"]),
        "mechanism_note": (
            "Flat Wall B satisfies stationary phase along horizontal scanning x even under 1st-Nyquist "
            "demodulation, while tilted Wall A and its oblique +114 cm feeder ghost suffer severe "
            "destructive phase cancellation; thus 1st-Nyq collapses Wall A while inflating Wall B SCR."
        ),
    }

    weight_sensitivity = analyze_gain_objective_sensitivity(
        opt_history,
        seed=2027,
        n_trials=2000,
        target_ba_ratio=0.90,
        opt_beta=float(best_params.beta_per_m),
        opt_r_max=float(best_params.r_max_m),
    )

    extra_gain_metrics: dict[str, Any] = {
        "dataset": dataset_label,
        "dw_subtraction_mode": "full_time_svd_k1",
        "optimization_roi_mode": "blind_from_G1_baseline",
        "blind_roi_meta": blind_roi_meta,
        "row4_none_cf": metrics_cf["none"],
        "row4_sec_cf": metrics_cf["sec"],
        "row4_agc_cf": metrics_cf["agc"],
        "row4_physics_cf": metrics_cf["physics"],
        "nyquist_ablation": nyquist_ablation_summary,
        "weight_sensitivity": weight_sensitivity,
    }
    if packet_diags:
        normal_diffs = [d["packet_rel_diff"] for d in packet_diags if d["packet_rel_diff"] <= 0.10]
        extra_gain_metrics["packet_consistency"] = {
            "n_checked": len(packet_diags),
            "anomalous_groups": [d for d in packet_diags if d["packet_rel_diff"] > 0.10],
            "normal_min_pct": float(min(normal_diffs) * 100.0) if normal_diffs else 0.0,
            "normal_max_pct": float(max(normal_diffs) * 100.0) if normal_diffs else 0.0,
        }

    save_gain_params(
        best_params,
        out_dir / "gain_params.json",
        extra_metrics=extra_gain_metrics,
    )

    # Generate all 5 high-res figures
    fig_paths = [
        _plot_gain_curves(out_dir, best_params, agc_table, opt_history),
        _plot_gain_ablation_2d(out_dir, gain_results, metrics_cf),
        _plot_bp_cf_and_nyquist(out_dir, gain_results["physics"], res_1st_nyq),
        _plot_cross_row_validation(out_dir, row_results, row_fits),
        _plot_wall_fitting_and_dielectric(
            out_dir,
            gain_results["physics"],
            fit_a4,
            fit_b4,
            diel,
            diel_prior_corr=diel_prior_corr,
            eps_r_prior=eps_r_dry_rep,
            diel_solid_corr=diel_solid_corr,
            eps_r_solid=eps_r_solid_ref,
            prior_scan_entries=prior_scan_entries,
        ),
    ]

    return {
        "dataset": dataset_label,
        "backend": gain_results["physics"].backend,
        "best_params": best_params.to_dict(),
        "metrics_cf": metrics_cf,
        "gt_comparison_row4": gt_comparisons[4],
        "dielectric": diel_payload,
        "figures": [str(p) for p in fig_paths],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Problem 2 pipeline")
    parser.add_argument(
        "--bundle",
        type=Path,
        default=_REPO_ROOT / "problem1" / "outputs" / "calibration_bundle.npz",
        help="Path to Problem 1 calibration_bundle.npz",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=_REPO_ROOT / "problem2" / "outputs",
        help="Directory for Problem 2 outputs",
    )
    parser.add_argument(
        "--synthetic-only",
        action="store_true",
        help="Run pipeline on synthetic 2D wall scene (Phase A verification)",
    )
    parser.add_argument("--dx-cm", type=float, default=0.5, help="Fine 2D grid step (cm)")
    args = parser.parse_args()

    if args.synthetic_only:
        tau0_sys_s = 1.20e-9
        traces_33 = synthesize_2d_wall_scene(tau0_sys_s=tau0_sys_s, eps_r_wall_a=4.0)
        ch_w = np.ones(63, dtype=np.float64)
        summary = run_problem2_pipeline(
            traces_33,
            tau0_sys_s=tau0_sys_s,
            channel_weights_63=ch_w,
            out_dir=args.out_dir,
            fine_dx_cm=args.dx_cm,
            dataset_label="synthetic_2d_wall_scene",
        )
    else:
        wall_pkt_diags: list[dict[str, Any]] = []
        traces_33, tau0_sys_s, ch_w, band_work = _load_real_wall_traces(
            args.bundle, packet_diags_out=wall_pkt_diags
        )
        summary = run_problem2_pipeline(
            traces_33,
            tau0_sys_s=tau0_sys_s,
            channel_weights_63=ch_w,
            out_dir=args.out_dir,
            fine_dx_cm=args.dx_cm,
            is_freq=np.iscomplexobj(traces_33),
            band=band_work,
            dataset_label="real_33_wall_groups",
            packet_diags=wall_pkt_diags,
        )

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
