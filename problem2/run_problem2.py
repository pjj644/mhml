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
) -> tuple[np.ndarray, float, np.ndarray, tuple[float, float]]:
    """Load all 33 wall imaging groups and preprocess using Problem 1 calibration bundle."""
    from problem1.pipeline import load_calibration_bundle, preprocess_group_signals

    bundle = load_calibration_bundle(bundle_path)
    groups = list_imaging_groups(get_imaging_dir("墙体"))
    clean_specs = []
    for grp in groups:
        raw_63, _ = load_group_aligned_cycles(grp.row_files, q_mode="auto")
        proc = preprocess_group_signals(raw_63, bundle, dw_mode="svd")
        if isinstance(proc, dict) and "spec_clean" in proc:
            clean_specs.append(np.asarray(proc["spec_clean"], dtype=np.complex128))
        else:
            clean_specs.append(_extract_clean_63(proc))

    traces_33 = np.stack(clean_specs, axis=0)
    tau0_sys_s = float(bundle["tau0_sys_s"])
    channel_weights = np.asarray(bundle["channel_weights"], dtype=np.float64)
    band_work = tuple(float(x) for x in bundle["band_work"])
    return traces_33, tau0_sys_s, channel_weights, band_work


def _to_db(img: np.ndarray, ref_max: float | None = None, floor_db: float = -35.0) -> np.ndarray:
    """Convert magnitude image to normalized dB scale clipped at `floor_db`."""
    mag = np.abs(img)
    ref = float(np.max(mag)) if ref_max is None else float(ref_max)
    ref = max(ref, 1e-30)
    db = 20.0 * np.log10(np.maximum(mag / ref, 1e-12))
    return np.clip(db, floor_db, 0.0)


def _overlay_ground_truth(ax: plt.Axes, label_gt: bool = True) -> None:
    """Overlay Fig 5(b) ground truth geometry for Wall A and Wall B."""
    # Wall A front surface: (25, 37) -> (106, 56) cm
    ax.plot(
        [25.0, 106.0],
        [37.0, 56.0],
        linestyle="--",
        linewidth=1.5,
        color="#00E5FF",
        label="真值前表面 (图5b)" if label_gt else None,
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
    r_m = np.linspace(0.15, 2.55, 481)
    r_cm = r_m * 100.0
    g_none = compute_gain_curve(r_m, mode="none")
    g_sec = compute_gain_curve(r_m, mode="sec", params=params)
    g_agc = compute_gain_curve(r_m, mode="agc", params=params, agc_table=agc_table)
    g_phys = compute_gain_curve(r_m, mode="physics", params=params)

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0), constrained_layout=True)

    ax = axes[0]
    ax.axvspan(35.0, 68.0, color="#90CAF9", alpha=0.22, label="前墙 A 区域 (~37-67 cm)")
    ax.axvspan(195.0, 238.0, color="#FFCC80", alpha=0.25, label="后墙 B 区域 (~200-235 cm)")
    ax.axvline(params.r_cut_m * 100.0, color="#6A1B9A", linestyle=":", linewidth=1.2, label=f"r_cut = {params.r_cut_m*100:.0f} cm")
    ax.axvline(params.r_max_m * 100.0, color="#37474F", linestyle="--", linewidth=1.2, label=f"r_max = {params.r_max_m*100:.0f} cm")

    ax.plot(r_cm, g_none, color="#78909C", linestyle="--", linewidth=1.6, label="无增益 (None, G=1)")
    ax.plot(r_cm, g_sec, color="#1E88E5", linewidth=2.0, label=f"纯几何扩散 (SEC, γ={params.gamma:.2f})")
    ax.plot(r_cm, g_agc, color="#FB8C00", linewidth=1.8, alpha=0.9, label="滑动窗 AGC")
    ax.plot(
        r_cm,
        g_phys,
        color="#D81B60",
        linewidth=2.5,
        label=f"物理三元增益 (γ={params.gamma:.2f}, β={params.beta_per_m:.2f}/m)",
    )
    ax.set_yscale("log")
    ax.set_xlim(15.0, 255.0)
    ax.set_ylim(0.15, 60.0)
    ax.set_xlabel("等效单程距离 r (cm)")
    ax.set_ylabel("距离增益系数 G(r) (对数刻度)")
    ax.set_title("图 1(a)：不同距离增益补偿函数 G(r) 曲线对比")
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.2, loc="upper left")

    ax2 = axes[1]
    df_opt = pd.DataFrame(opt_history)
    if {"gamma", "beta_per_m", "score"}.issubset(df_opt.columns):
        piv = df_opt.pivot_table(
            index="gamma", columns="beta_per_m", values="cnr_B_db", aggfunc="max"
        )
        im = ax2.imshow(piv.values, aspect="auto", cmap="viridis", origin="lower")
        ax2.set_xticks(np.arange(len(piv.columns)))
        ax2.set_xticklabels([f"{v:.2f}" for v in piv.columns])
        ax2.set_yticks(np.arange(len(piv.index)))
        ax2.set_yticklabels([f"{v:.2f}" for v in piv.index])
        for iy in range(piv.shape[0]):
            for ix in range(piv.shape[1]):
                val = piv.values[iy, ix]
                if np.isfinite(val):
                    ax2.text(ix, iy, f"{val:.1f}", ha="center", va="center", color="white", fontsize=8.5)
        fig.colorbar(im, ax=ax2, label="后墙 B 对比度噪声比 CNR_B (dB)")
    ax2.set_xlabel(r"穿墙衰减补偿系数 $\beta\ (\mathrm{m}^{-1})$")
    ax2.set_ylabel(r"球面扩散补偿指数 $\gamma$")
    ax2.set_title("图 1(b)：物理增益参数 (γ, β) 网格寻优响应面")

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
        ("sec", "纯几何扩散补偿 (SEC)"),
        ("agc", "滑动窗自适应增益 (AGC)"),
        ("physics", "物理三元联合增益 (推荐)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 11.2), sharex=True, sharey=True, constrained_layout=True)

    for ax, (key, title) in zip(axes.ravel(), order):
        res = results[key]
        m = metrics_map[key]
        img_db = _to_db(res.I_cf_bp, floor_db=-32.0)
        extent = [res.x_cm[0], res.x_cm[-1], res.y_cm[0], res.y_cm[-1]]
        im = ax.imshow(img_db, origin="lower", extent=extent, aspect="equal", cmap="inferno", vmin=-32.0, vmax=0.0)
        _overlay_ground_truth(ax, label_gt=(key == "none"))
        ax.set_title(
            f"{title}\nB/A={m['ba_ratio_peak']:.2f} | SCR_B={m['scr_B_db']:.1f} dB | CNR_B={m['cnr_B_db']:.1f} dB",
            fontsize=10.5,
        )
        ax.set_xlim(-20, 140)
        ax.set_ylim(0, 250)

    axes[1, 0].set_xlabel("x (cm)")
    axes[1, 1].set_xlabel("x (cm)")
    axes[0, 0].set_ylabel("y (cm)")
    axes[1, 0].set_ylabel("y (cm)")
    axes[0, 0].legend(loc="lower right", fontsize=8.5, framealpha=0.75)
    fig.colorbar(im, ax=axes, shrink=0.82, label="归一化成像幅度 (dB)")
    fig.suptitle("图 2：不同远距增益策略下的第 4 行二维剖面 CF-BP 成像对比", fontsize=13)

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
        (res_1st.I_bp_abs, "消融对照（第一奈奎斯特假设）：BP |I_BP|"),
        (res_1st.I_cf_bp, "消融对照（第一奈奎斯特假设）：CF-BP"),
    ]
    # Normalize 1st-Nyquist relative to 2nd-Nyquist peak so energy collapse is directly visible
    ref_bp = float(np.max(res_2nd.I_bp_abs))
    ref_cf = float(np.max(res_2nd.I_cf_bp))
    refs = [ref_bp, ref_cf, ref_bp, ref_cf]

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 11.2), sharex=True, sharey=True, constrained_layout=True)
    extent = [res_2nd.x_cm[0], res_2nd.x_cm[-1], res_2nd.y_cm[0], res_2nd.y_cm[-1]]
    for idx, (ax, (img, title), ref) in enumerate(zip(axes.ravel(), panels, refs)):
        img_db = _to_db(img, ref_max=ref, floor_db=-32.0)
        im = ax.imshow(img_db, origin="lower", extent=extent, aspect="equal", cmap="inferno", vmin=-32.0, vmax=0.0)
        _overlay_ground_truth(ax, label_gt=(idx == 0))
        ax.set_title(title, fontsize=10.8)
        ax.set_xlim(-20, 140)
        ax.set_ylim(0, 250)

    axes[1, 0].set_xlabel("x (cm)")
    axes[1, 1].set_xlabel("x (cm)")
    axes[0, 0].set_ylabel("y (cm)")
    axes[1, 0].set_ylabel("y (cm)")
    axes[0, 0].legend(loc="lower right", fontsize=8.5, framealpha=0.75)
    fig.colorbar(im, ax=axes, shrink=0.82, label="相对于二区峰值归一化幅度 (dB)")
    fig.suptitle("图 3：第二奈奎斯特相干聚焦与相干因子锐化 (CF-BP) 消融对比", fontsize=13)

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
    fig, axes = plt.subplots(1, len(rows), figsize=(14.5, 6.2), sharex=True, sharey=True, constrained_layout=True)
    if len(rows) == 1:
        axes = [axes]

    for ax, r in zip(axes, rows):
        res = row_results[r]
        fit_a, fit_b = row_fits[r]
        img_db = _to_db(res.I_cf_bp, floor_db=-32.0)
        extent = [res.x_cm[0], res.x_cm[-1], res.y_cm[0], res.y_cm[-1]]
        im = ax.imshow(img_db, origin="lower", extent=extent, aspect="equal", cmap="inferno", vmin=-32.0, vmax=0.0)
        _overlay_ground_truth(ax, label_gt=(r == rows[0]))
        ax.plot(
            [fit_a.x_start_cm, fit_a.x_end_cm],
            [fit_a.y_start_cm, fit_a.y_end_cm],
            color="#76FF03",
            linewidth=2.0,
            label="WTLS+RANSAC 拟合" if r == rows[0] else None,
        )
        ax.plot(
            [fit_b.x_start_cm, fit_b.x_end_cm],
            [fit_b.y_start_cm, fit_b.y_end_cm],
            color="#76FF03",
            linewidth=2.0,
        )
        ax.set_title(
            f"第 {r} 行 (z = {res.z_cm:.1f} cm)\n墙A倾角={fit_a.angle_deg:.2f}° | 墙B截距={fit_b.intercept_b_cm:.1f} cm",
            fontsize=10.2,
        )
        ax.set_xlabel("x (cm)")
        ax.set_xlim(-20, 140)
        ax.set_ylim(0, 250)

    axes[0].set_ylabel("y (cm)")
    axes[0].legend(loc="lower right", fontsize=8.5, framealpha=0.8)
    fig.colorbar(im, ax=axes, shrink=0.85, label="归一化 CF-BP 幅度 (dB)")
    fig.suptitle("图 4：第 3 / 4 / 5 行跨行二维剖面成像与墙体几何提取一致性验证", fontsize=13)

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
    res_diel_corr: Imaging2DResult | None = None,
) -> Path:
    """Plot Fig 5: Fitted walls overlay + Wall B through-wall dielectric shadow & delay profile."""
    fig = plt.figure(figsize=(14.2, 6.8), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1.0])

    ax_img = fig.add_subplot(gs[:, 0])
    img_db = _to_db(res.I_cf_bp, floor_db=-32.0)
    extent = [res.x_cm[0], res.x_cm[-1], res.y_cm[0], res.y_cm[-1]]
    im = ax_img.imshow(img_db, origin="lower", extent=extent, aspect="equal", cmap="inferno", vmin=-32.0, vmax=0.0)
    _overlay_ground_truth(ax_img, label_gt=True)
    ax_img.scatter(fit_a.inlier_x_cm, fit_a.inlier_y_cm, s=12, color="#76FF03", alpha=0.85, label="提取脊线内点")
    ax_img.scatter(fit_b.inlier_x_cm, fit_b.inlier_y_cm, s=10, color="#76FF03", alpha=0.75)
    ax_img.plot(
        [fit_a.x_start_cm, fit_a.x_end_cm],
        [fit_a.y_start_cm, fit_a.y_end_cm],
        color="#FFFFFF",
        linewidth=2.0,
        label=f"拟合墙 A: y={fit_a.slope_k:.3f}x+{fit_a.intercept_b_cm:.1f} ({fit_a.angle_deg:.2f}°)",
    )
    ax_img.plot(
        [fit_b.x_start_cm, fit_b.x_end_cm],
        [fit_b.y_start_cm, fit_b.y_end_cm],
        color="#FF80AB",
        linewidth=2.0,
        label=f"拟合墙 B: y={fit_b.slope_k:.4f}x+{fit_b.intercept_b_cm:.1f}",
    )
    ax_img.axvspan(25.0, 106.0, color="#80D8FF", alpha=0.08, label="前墙 A 投影遮挡区 [25, 106] cm")
    ax_img.set_xlim(-20, 140)
    ax_img.set_ylim(0, 250)
    ax_img.set_xlabel("x (cm)")
    ax_img.set_ylabel("y (cm)")
    ax_img.set_title("图 5(a)：前后墙脊线提取与 WTLS+RANSAC 直线拟合")
    ax_img.legend(loc="lower right", fontsize=8.0, framealpha=0.82)
    fig.colorbar(im, ax=ax_img, shrink=0.88, label="归一化幅度 (dB)")

    # Top right: apparent Wall B range y_B(x)
    ax_y = fig.add_subplot(gs[0, 1])
    ax_y.axvspan(25.0, 106.0, color="#FFE082", alpha=0.22, label="墙 A 全投影区 [25, 106] cm")
    ax_y.axvspan(30.0, 65.0, color="#FFB74D", alpha=0.35, label="核心遮挡区 [30, 65] cm")
    ax_y.plot(diel.wall_b_x_cm, diel.wall_b_y_profile_cm, color="#1565C0", linewidth=1.8, label="实测墙 B 脊线位置 y_B(x)")
    ax_y.axhline(200.0, color="#424242", linestyle="--", linewidth=1.2, label="真值前表面 y=200 cm")
    ax_y.axhline(diel.y_b_unoccluded_cm, color="#2E7D32", linestyle=":", linewidth=1.4, label=f"非遮挡区中位数={diel.y_b_unoccluded_cm:.1f} cm")
    ax_y.axhline(diel.y_b_occluded_cm, color="#C62828", linestyle="-.", linewidth=1.4, label=f"核心遮挡区={diel.y_b_occluded_cm:.1f} cm")
    if res_diel_corr is not None:
        diel_corr = analyze_through_wall_dielectric(res_diel_corr.I_bp_abs, res_diel_corr.x_cm, res_diel_corr.y_cm, wall_a_angle_deg=fit_a.angle_deg)
        ax_y.plot(diel_corr.wall_b_x_cm, diel_corr.wall_b_y_profile_cm, color="#00897B", linestyle="--", linewidth=1.5, alpha=0.9, label="介电时延一阶补偿后 y_B(x)")
    ax_y.set_xlim(-20, 140)
    ax_y.set_ylim(192, 236)
    ax_y.set_ylabel("后墙 B 成像位置 y_B (cm)")
    ax_y.set_title(
        f"图 5(b)：穿墙介电表观后移 Δy={diel.apparent_range_shift_cm:.1f} cm → 等效 "
        r"$\varepsilon_r\approx$" + f"{diel.eps_r_snell:.2f}"
    )
    ax_y.grid(True, linestyle="--", alpha=0.35)
    ax_y.legend(fontsize=7.5, loc="upper right", ncol=2)

    # Bottom right: Wall B amplitude shadow profile
    ax_a = fig.add_subplot(gs[1, 1], sharex=ax_y)
    ax_a.axvspan(25.0, 106.0, color="#FFE082", alpha=0.35, label="墙 A 遮挡区")
    amp_db = 20.0 * np.log10(np.maximum(diel.wall_b_amp_profile / (np.max(diel.wall_b_amp_profile) + 1e-30), 1e-12))
    ax_a.plot(diel.wall_b_x_cm, amp_db, color="#AD1457", linewidth=1.9, label="后墙 B 脊线相对幅值 (dB)")
    ax_a.set_xlim(-20, 140)
    ax_a.set_ylim(-25, 2)
    ax_a.set_xlabel("x (cm)")
    ax_a.set_ylabel("相对峰值幅度 (dB)")
    ax_a.set_title(f"图 5(c)：前墙 A 双程穿墙幅度阴影衰减 ≈ {diel.shadow_attenuation_db:.1f} dB")
    ax_a.grid(True, linestyle="--", alpha=0.35)
    ax_a.legend(fontsize=8.2, loc="lower right")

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

    best_params, opt_history = optimize_gain_params(
        _render_opt,
        x_opt,
        y_opt,
        r0_m=0.50,
        gammas=(1.0, 1.2, 1.4),
        betas_per_m=(0.0, 0.4, 0.65, 0.85, 1.1, 1.4),
        r_cuts_m=(0.70, 0.80),
        r_maxs_m=(2.35, 2.45),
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

    # Through-wall dielectric shadow & permittivity analysis on Row 4
    fit_a4, fit_b4 = row_fits[4]
    diel = analyze_through_wall_dielectric(
        gain_results["physics"].I_bp_abs,
        x_hi,
        y_hi,
        wall_a_angle_deg=fit_a4.angle_deg,
    )

    # First-order dielectric-compensated Wall B refocusing test
    eps_est = float(np.clip(diel.eps_r_snell, 1.2, 9.0))
    res_diel_corr = backproject_2d(
        mf_r4,
        tau0_sys_s=tau0_sys_s,
        upsample=upsample,
        row=4,
        x_cm=x_hi,
        y_cm=y_hi,
        gain_mode="physics",
        gain_params=best_params,
        channel_weights=w4,
        extra_delay_fn=lambda qc, tx, rx: compute_through_wall_delay_map_s(
            qc,
            tx,
            rx,
            eps_r=eps_est,
            wall_a_p1_m=(fit_a4.x_start_cm / 100.0, fit_a4.y_start_cm / 100.0),
            wall_a_p2_m=(fit_a4.x_end_cm / 100.0, fit_a4.y_end_cm / 100.0),
        ),
    )
    diel_corr = analyze_through_wall_dielectric(
        res_diel_corr.I_bp_abs, x_hi, y_hi, wall_a_angle_deg=fit_a4.angle_deg
    )

    diel_full = analyze_through_wall_dielectric(
        gain_results["physics"].I_bp_abs,
        x_hi,
        y_hi,
        wall_a_angle_deg=fit_a4.angle_deg,
        y_b_search_cm=(200.0, 236.0),
        occluded_x_range=(30.0, 95.0),
    )

    diel_payload = {
        "dataset": dataset_label,
        "y_b_unoccluded_cm": diel.y_b_unoccluded_cm,
        "y_b_occluded_cm": diel.y_b_occluded_cm,
        "apparent_range_shift_cm": diel.apparent_range_shift_cm,
        "one_way_excess_delay_ns": diel.one_way_excess_delay_ns,
        "two_way_excess_delay_ns": diel.two_way_excess_delay_ns,
        "shadow_attenuation_db": diel.shadow_attenuation_db,
        "eps_r_first_order": diel.eps_r_first_order,
        "eps_r_snell": diel.eps_r_snell,
        "post_compensation_apparent_shift_cm": diel_corr.apparent_range_shift_cm,
        "shadow_attenuation_full_30_95_db": diel_full.shadow_attenuation_db,
        "y_b_occluded_full_30_95_cm": diel_full.y_b_occluded_cm,
    }
    (out_dir / "dielectric_analysis.json").write_text(
        json.dumps(diel_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    save_gain_params(
        best_params,
        out_dir / "gain_params.json",
        extra_metrics={
            "dataset": dataset_label,
            "row4_none_cf": metrics_cf["none"],
            "row4_sec_cf": metrics_cf["sec"],
            "row4_agc_cf": metrics_cf["agc"],
            "row4_physics_cf": metrics_cf["physics"],
        },
    )

    # Generate all 5 high-res figures
    fig_paths = [
        _plot_gain_curves(out_dir, best_params, agc_table, opt_history),
        _plot_gain_ablation_2d(out_dir, gain_results, metrics_cf),
        _plot_bp_cf_and_nyquist(out_dir, gain_results["physics"], res_1st_nyq),
        _plot_cross_row_validation(out_dir, row_results, row_fits),
        _plot_wall_fitting_and_dielectric(
            out_dir, gain_results["physics"], fit_a4, fit_b4, diel, res_diel_corr=res_diel_corr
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
        traces_33, tau0_sys_s, ch_w, band_work = _load_real_wall_traces(args.bundle)
        summary = run_problem2_pipeline(
            traces_33,
            tau0_sys_s=tau0_sys_s,
            channel_weights_63=ch_w,
            out_dir=args.out_dir,
            fine_dx_cm=args.dx_cm,
            is_freq=np.iscomplexobj(traces_33),
            band=band_work,
            dataset_label="real_33_wall_groups",
        )

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
