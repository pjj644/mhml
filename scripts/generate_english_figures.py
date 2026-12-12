"""Generate all 18 publication-grade English figures (300 DPI) into paper/figures_en/.

Reuses the verified signal-processing, 2D/3D CF-BP, CA-CFAR, FISTA, and causal feeder
de-ghosting pipelines without modifying any upstream Problem 1/2/3 artifacts or timestamps.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common import (  # noqa: E402
    BAND_WORK,
    C_LIGHT,
    FS,
    NP,
    N_GRID_COLS,
    N_ROWS,
    TS,
    band_mask,
    channel_id_from_rk,
    eval_coherent_2nd_nyquist,
    get_channel_table,
    get_imaging_dir,
    get_imaging_positions_m,
    get_pos_freqs,
    get_tx_rx_positions_m,
    list_imaging_groups,
    list_ranging_groups,
    load_empty_field_dataset,
    load_group_aligned_cycles,
    matched_filter_analytic,
    rfft_pos_freq,
)
from common.config import TX_K, TX_ROW, Z_ROWS_CM  # noqa: E402
from common.geometry import compute_element_coords_cm  # noqa: E402
from problem1.calibration import (  # noqa: E402
    calibrate_channels,
    evaluate_calibration_oos,
    evaluate_empty_field_reference,
    make_stratified_split,
)
from problem1.deghosting import apply_causal_deghosting  # noqa: E402
from problem1.direct_wave import (  # noqa: E402
    build_direct_wave_model,
    evaluate_direct_wave_suppression,
    suppress_direct_wave_svd,
)
from problem1.pipeline import (  # noqa: E402
    align_mf_dw_gated,
    load_calibration_bundle,
    preprocess_group_signals,
)
from problem1.ranging import coherent_mirror_focusing, evaluate_ranging_suite  # noqa: E402
from problem2.gain_compensation import (  # noqa: E402
    GainParams,
    compute_agc_range_gain,
    compute_gain_curve,
    evaluate_wall_image_metrics,
    load_gain_params,
    optimize_gain_params,
)
from problem2.imaging_2d import backproject_2d, make_grid_2d, prepare_row_mf_bank  # noqa: E402
from problem2.wall_fitting import (  # noqa: E402
    analyze_through_wall_dielectric,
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


def configure_english_mpl() -> None:
    plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Liberation Sans"]
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["mathtext.fontset"] = "stix"
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["axes.titlesize"] = 13.0
    plt.rcParams["axes.labelsize"] = 12.0
    plt.rcParams["xtick.labelsize"] = 11.0
    plt.rcParams["ytick.labelsize"] = 11.0
    plt.rcParams["legend.fontsize"] = 10.0
    plt.rcParams["figure.dpi"] = 150
    plt.rcParams["savefig.dpi"] = 300


def _aligned_loader(
    groups: list[dict[str, Any]],
    ref_empty_spec: np.ndarray,
    t_dw_ref_s: np.ndarray,
    freqs: np.ndarray,
) -> list[tuple[dict[str, Any], np.ndarray]]:
    out: list[tuple[dict[str, Any], np.ndarray]] = []
    for grp in groups:
        sig, _ = load_group_aligned_cycles(grp["row_files"], q_mode="auto")
        al_spec, _ = align_mf_dw_gated(
            rfft_pos_freq(sig), ref_empty_spec, t_dw_ref_s, freqs=freqs, per_row=True
        )
        out.append((grp, al_spec))
    return out


def _to_db_2d(
    img: np.ndarray,
    ref_max: float | None = None,
    floor_db: float = -32.0,
    y_cm: np.ndarray | None = None,
    norm_y_min_cm: float = 20.0,
    mute_near_y_cm: float = 15.0,
) -> np.ndarray:
    mag = np.abs(img)
    if ref_max is None:
        if y_cm is not None and np.any(y_cm >= norm_y_min_cm):
            ref = float(np.max(mag[y_cm >= norm_y_min_cm, :]))
        else:
            ref = float(np.max(mag))
    else:
        ref = float(ref_max)
    ref = max(ref, 1e-30)
    db = np.clip(20.0 * np.log10(np.maximum(mag / ref, 1e-12)), floor_db, 0.0)
    if y_cm is not None and mute_near_y_cm > 0.0:
        db = db.copy()
        db[y_cm < mute_near_y_cm, :] = floor_db
    return db


def _overlay_wall_gt_en(ax: plt.Axes, label_gt: bool = True) -> None:
    ax.plot(
        [25.0, 106.0],
        [37.0, 56.0],
        ls="--",
        lw=1.4,
        color="#00E5FF",
        label="Nominal Wall Front (Fig. 5b)" if label_gt else None,
    )
    dx, dy = 106.0 - 25.0, 56.0 - 37.0
    length = float(np.hypot(dx, dy))
    nx, ny = -dy / length, dx / length
    ax.plot(
        [25.0 + 10.5 * nx, 106.0 + 10.5 * nx],
        [37.0 + 10.5 * ny, 56.0 + 10.5 * ny],
        ls=":",
        lw=1.1,
        color="#00E5FF",
    )
    ax.axhline(200.0, ls="--", lw=1.3, color="#FFEA00")
    ax.axhline(235.0, ls=":", lw=1.0, color="#FFEA00")


# ==============================================================================
# Figure 0: Array & Scene Geometry Schematic
# ==============================================================================
def plot_fig0_schematic(out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.4), constrained_layout=True)

    ax = axes[0]
    table = get_channel_table()
    _, tx_x, tx_z = compute_element_coords_cm(TX_ROW, TX_K)

    for z_val in Z_ROWS_CM:
        ax.axhline(z_val, color="#CFD8DC", lw=0.7, ls=":", zorder=1)
    for col_c in range(1, 17):
        x_c = (8 - col_c) * 3.5
        ax.axvline(x_c, color="#ECEFF1", lw=0.6, ls=":", zorder=1)

    rx_x = [ch.x_local_cm for ch in table]
    rx_z = [ch.z_cm for ch in table]
    ax.scatter(
        rx_x, rx_z, s=46, color="#1E88E5", edgecolors="#0D47A1", linewidths=0.6,
        zorder=3, label="Rx Elements (63 channels)",
    )
    ax.scatter(
        [tx_x], [tx_z], s=210, marker="*", color="#E53935", edgecolors="#7F0000",
        linewidths=0.7, zorder=5, label="Tx Element (4,4), c=8, z=54.5 cm",
    )

    ann_specs = [
        (0, "ch0 (1,1)", (0, 8), "center"),
        (26, "ch26 (4,3) Ref", (4, 10), "left"),
        (62, "ch62 (8,8)", (6, 10), "left"),
    ]
    for cid, text, offset, ha in ann_specs:
        ch = table[cid]
        ax.scatter([ch.x_local_cm], [ch.z_cm], s=68, facecolors="none", edgecolors="#FF8F00", lw=1.8, zorder=4)
        ax.annotate(
            text, xy=(ch.x_local_cm, ch.z_cm), xytext=offset, textcoords="offset points",
            ha=ha, fontsize=10.6, fontweight="bold",
            color="#E65100" if cid == 26 else "#263238",
            arrowprops=dict(arrowstyle="-", color="#78909C", lw=0.9), zorder=6,
        )

    ax.annotate(
        "Tx (4,4)\n(0, 54.5)", xy=(tx_x, tx_z), xytext=(-14, -26), textcoords="offset points",
        ha="right", fontsize=10.6, fontweight="bold", color="#B71C1C",
        arrowprops=dict(arrowstyle="->", color="#B71C1C", lw=1.2), zorder=6,
    )
    ax.annotate("", xy=(26.0, 80.5), xytext=(-2.0, 80.5), arrowprops=dict(arrowstyle="->", color="#00695C", lw=2.2))
    ax.text(
        12.0, 81.6, "+x Leading Edge: $x_{r,k}^{(j)} = x_j + (8-c)\\times 3.5$ cm",
        ha="center", va="bottom", fontsize=10.4, color="#00695C", fontweight="bold",
    )
    ax.text(-31.5, 81.6, "$z_r \\in [26.5, 75.5]$ cm ($\\Delta z=7$ cm)", ha="left", va="bottom", fontsize=10.2, color="#37474F")

    ax.set_xlim(-33.0, 31.0)
    ax.set_ylim(20.5, 87.5)
    ax.set_xlabel("Local Element Horizontal Coordinate $x_{\\mathrm{local}}$ (cm, Col 1 at +x)", fontsize=12.0)
    ax.set_ylabel("Element Elevation $z$ (cm)", fontsize=12.0)
    ax.set_title("(a) 64-Element Staggered Planar Array & Right-Handed Frame", fontsize=12.8)
    ax.tick_params(labelsize=11.0)
    ax.legend(loc="lower right", fontsize=10.2, framealpha=0.92)

    ax2 = axes[1]
    ax2.plot([-20.0, 140.0], [0.0, 0.0], color="#263238", lw=3.0, label="Scan Track $y=0$ (Wall $[-20,140]$, Metal $[0,130]$ cm)")
    ax2.scatter([0.0, 60.0, 130.0], [0.0, 0.0, 0.0], s=36, color="#263238", zorder=4)
    ax2.annotate("", xy=(138.0, 6.0), xytext=(105.0, 6.0), arrowprops=dict(arrowstyle="->", color="#263238", lw=1.8))
    ax2.text(121.0, 9.0, "+x Scan", ha="center", fontsize=10.4, color="#263238")

    p1 = np.array([25.0, 37.0])
    p2 = np.array([106.0, 56.0])
    t_vec = p2 - p1
    t_len = float(np.linalg.norm(t_vec))
    n_out = np.array([-t_vec[1] / t_len, t_vec[0] / t_len])
    wall_poly = np.array([p1, p2, p2 + 10.5 * n_out, p1 + 10.5 * n_out])
    ax2.add_patch(
        patches.Polygon(
            wall_poly, closed=True, facecolor="#FFAB91", edgecolor="#BF360C",
            lw=1.6, hatch="///", alpha=0.85, label="Front Wall A (Dry Brick, 13.2°, d=10.5 cm)",
        )
    )
    shadow_poly = np.array([p1 + 10.5 * n_out, p2 + 10.5 * n_out, [106.0, 200.0], [25.0, 200.0]])
    ax2.add_patch(
        patches.Polygon(shadow_poly, closed=True, facecolor="#FFE082", edgecolor="none", alpha=0.28, label="Through-Wall Shadow Zone")
    )
    ax2.plot([48.0, 48.0], [0.0, 200.0], color="#00897B", ls="-.", lw=1.6, alpha=0.85)
    ax2.text(46.0, 120.0, "Left Core\n(Refraction)", fontsize=10.2, color="#00695C", ha="right")
    ax2.plot([106.0, 85.0], [56.0, 200.0], color="#EF6C00", ls=":", lw=1.8, alpha=0.9)
    ax2.text(88.0, 118.0, "Right-Edge\nDiffraction", fontsize=10.2, color="#E65100", ha="left")

    ax2.add_patch(
        patches.Rectangle((-20.0, 200.0), 160.0, 35.0, facecolor="#B0BEC5", edgecolor="#455A64", lw=1.3, alpha=0.65, label="Back Wall B (Concrete, y=200 cm)")
    )
    ax2.add_patch(patches.Rectangle((89.0, 77.0), 14.0, 10.0, facecolor="none", edgecolor="#7B1FA2", lw=1.8, ls="--"))
    ax2.scatter([96.4], [81.9], s=110, marker="s", color="#8E24AA", zorder=5, label="Prob. 3.2 Metal Shovel + Brick ~(96, 82) cm")
    ax2.scatter([29.3], [146.9], s=125, marker="o", color="#1565C0", zorder=5, label="Prob. 3.2 Metal Pillar ~(29, 147) cm")
    ax2.text(96.4, 92.0, "Metal Shovel\n(on Bricks)", ha="center", va="bottom", fontsize=10.2, color="#6A1B9A", fontweight="bold")
    ax2.text(29.3, 156.0, "Metal Pillar", ha="center", va="bottom", fontsize=10.2, color="#0D47A1", fontweight="bold")

    ax2.set_xlim(-22.0, 142.0)
    ax2.set_ylim(-10.0, 292.0)
    ax2.set_xlabel("Horizontal Scan Position $x$ (cm)", fontsize=12.0)
    ax2.set_ylabel("Cross-Range Depth $y$ (cm)", fontsize=12.0)
    ax2.set_title("(b) Top-Down Geometry of Dual-Wall & Metal-Target Scenes (xOy)", fontsize=12.8)
    ax2.tick_params(labelsize=11.0)
    ax2.grid(True, linestyle="--", alpha=0.30)
    ax2.legend(loc="upper right", fontsize=9.4, framealpha=0.92)

    fig.savefig(out_dir / "fig0_array_scene_geometry.png")
    plt.close(fig)


# ==============================================================================
# Problem 1 Figures (fig1_1 .. fig1_5)
# ==============================================================================
def generate_problem1_figures(out_dir: Path) -> None:
    empty_records, _ = load_empty_field_dataset(q_mode="auto")
    freqs = get_pos_freqs()
    empty_info = evaluate_empty_field_reference(empty_records, freqs=freqs, band=BAND_WORK)

    metal_groups = list_ranging_groups("金属板数据")
    wall_groups = list_ranging_groups("墙体数据")
    metal_cal, metal_test = make_stratified_split(metal_groups, n_cal=10)
    wall_cal, wall_test = make_stratified_split(wall_groups, n_cal=10)

    cal_res = calibrate_channels(
        cal_groups=metal_cal, empty_records=empty_records, ref_empty_info=empty_info, per_row_align=True
    )
    dw_model = build_direct_wave_model(
        aligned_empty_specs=empty_info["al_per_row_specs"],
        wiener_filters=cal_res["wiener_filters"],
        t_dw_ref_s=cal_res["t_dw_ref_s"],
        tau0_sys_s=cal_res["tau0_sys_s"],
        freqs=freqs,
        band=BAND_WORK,
        template_indices=cal_res["empty_template_indices"],
    )

    ref_spec = cal_res["ref_empty_spec"]
    t_dw_ref = cal_res["t_dw_ref_s"]
    metal_cal_al = list(zip(metal_cal, cal_res["aligned_cal_specs"]))
    metal_test_al = _aligned_loader(metal_test, ref_spec, t_dw_ref, freqs)
    wall_cal_al = _aligned_loader(wall_cal, ref_spec, t_dw_ref, freqs)
    wall_test_al = _aligned_loader(wall_test, ref_spec, t_dw_ref, freqs)

    oos_metal = evaluate_calibration_oos(metal_test_al, cal_res)
    dw_eval_metal = evaluate_direct_wave_suppression(
        metal_test_al, cal_res["wiener_filters"], dw_model, cal_res["tau0_sys_s"], cal_res["ref_ch_id"], freqs=freqs
    )
    dw_eval_wall = evaluate_direct_wave_suppression(
        wall_cal_al + wall_test_al, cal_res["wiener_filters"], dw_model, cal_res["tau0_sys_s"], cal_res["ref_ch_id"], freqs=freqs
    )
    bundle_p1 = load_calibration_bundle(REPO_ROOT / "problem1/outputs/calibration_bundle.npz")
    ranging_res = evaluate_ranging_suite(
        datasets={
            "Metal Cal": metal_cal_al,
            "Metal Test": metal_test_al,
            "Wall Cal (Cross-Target)": wall_cal_al,
            "Wall Test (Cross-Target)": wall_test_al,
        },
        calibration_bundle=bundle_p1,
        dw_model=dw_model,
    )

    # --- fig1_1 ---
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.1))
    mat = empty_info["pairwise_all_2nd_db"].copy()
    np.fill_diagonal(mat, np.nan)
    im = axes[0].imshow(mat, cmap="viridis_r", vmin=-36, vmax=-2)
    axes[0].set_title("Pairwise Residual (2nd-Nyq, dB)", fontsize=13.0)
    axes[0].set_xlabel("Target Record (data1..data10)", fontsize=12.0)
    axes[0].set_ylabel("Reference Record (data1..data10)", fontsize=12.0)
    axes[0].set_xticks(range(10), [f"d{i+1}" for i in range(10)], fontsize=10.8)
    axes[0].set_yticks(range(10), [f"d{i+1}" for i in range(10)], fontsize=10.8)
    best_idx = empty_info["best_ref_idx"]
    axes[0].axhline(best_idx, color="#ff5252", lw=1.6, ls="--", alpha=0.85)
    cbar = fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)
    cbar.set_label("Residual (dB)", fontsize=11.6)
    cbar.ax.tick_params(labelsize=10.6)

    x = np.arange(1, 11)
    axes[1].plot(x, empty_info["mean_nonref_all_1st_env_db"], "o--", lw=2.0, label="1st-Nyq (Envelope Only)", color="#d95f02")
    axes[1].plot(x, empty_info["mean_nonref_all_1st_db"], "s--", lw=2.0, label="1st-Nyq (Coherent)", color="#7570b3")
    axes[1].plot(x, empty_info["mean_nonref_all_2nd_db"], "^-", lw=2.4, label="2nd-Nyq (Global Align)", color="#1b9e77")
    axes[1].axhline(
        empty_info["mean_nonref_per_row_db"], color="#e7298a", lw=2.4, ls="-.",
        label=f"2nd-Nyq Per-Row ({empty_info['mean_nonref_per_row_db']:.2f} dB)",
    )
    axes[1].axvline(best_idx + 1, color="gray", ls=":", lw=1.4)
    axes[1].set_title("Mean Residual vs. Reference", fontsize=13.0)
    axes[1].set_xlabel("Reference Record (data1..data10)", fontsize=12.0)
    axes[1].set_ylabel("Mean Full-Array Residual (dB)", fontsize=12.0)
    axes[1].set_xticks(x, [f"d{i}" for i in x], fontsize=10.8)
    axes[1].tick_params(axis="y", labelsize=11.0)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=9.8, loc="center right")

    dt_rel_ps = (empty_info["dt_rows_empty_s"] - empty_info["dt_rows_empty_s"][:, 3:4]) * 1e12
    dt_rel_ps = ((dt_rel_ps + 500e3) % 1000e3) - 500e3
    for r_idx in (0, 1, 2, 4, 5, 6, 7):
        axes[2].plot(x, dt_rel_ps[:, r_idx], "o-", lw=2.0, ms=5.0, label=f"Row {r_idx+1}")
    axes[2].set_title("Per-Board Clock Drift vs. Row 4", fontsize=13.0)
    axes[2].set_xlabel("Empty-Field Record (15:40 -> 15:51)", fontsize=12.0)
    axes[2].set_ylabel("Clock Skew Rel. Row 4 (ps)", fontsize=12.0)
    axes[2].set_xticks(x, [f"d{i}" for i in x], fontsize=10.8)
    axes[2].tick_params(axis="y", labelsize=11.0)
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(ncol=2, fontsize=10.0)
    fig.tight_layout()
    fig.savefig(out_dir / "fig1_1_empty_alignment_ablation.png")
    plt.close(fig)

    # --- fig1_2 ---
    table = get_channel_table()
    work_band = tuple(float(v) for v in cal_res["band_work"])
    taper_hz = float(cal_res.get("taper_hz", 50.0e6))
    work_mask = band_mask(freqs, work_band)
    f_ghz = freqs[work_mask] / 1e9

    def to_grid(vals: np.ndarray) -> np.ndarray:
        grid = np.full((N_ROWS, N_GRID_COLS), np.nan, dtype=np.float64)
        for ch in table:
            grid[ch.row_idx, ch.grid_col - 1] = vals[ch.ch_id]
        return grid

    fig = plt.figure(figsize=(14.4, 7.2), constrained_layout=True)
    outer = fig.add_gridspec(2, 1, height_ratios=[0.95, 1.15], hspace=0.14)
    gs_top = outer[0].subgridspec(1, 4, wspace=0.26)
    gs_bot = outer[1].subgridspec(1, 3, wspace=0.22)

    panels = [
        (to_grid(cal_res["delta_tau_s"] * 1e12), "Group Delay $\\Delta\\tau_i$ (ps)", "coolwarm", (-280, 280)),
        (to_grid(cal_res["gain_mean"]), "In-Band Gain Ratio $\\bar{G}_i$", "viridis", (0.35, 1.25)),
        (to_grid(cal_res["phi0_rad"]), "Constant Phase $\\phi_{0,i}$ (rad)", "twilight_shifted", (-np.pi, np.pi)),
        (to_grid(cal_res["phase_resid_rms_rad"]), "Nonlinear Phase $\\psi_{i,\\mathrm{rms}}$ (rad)", "magma", (0.0, 0.24)),
    ]
    for col, (grid, title, cmap, (vmin, vmax)) in enumerate(panels):
        ax = fig.add_subplot(gs_top[0, col])
        cmap_obj = plt.get_cmap(cmap).copy()
        cmap_obj.set_bad(color="#eeeeee")
        im = ax.imshow(grid, cmap=cmap_obj, vmin=vmin, vmax=vmax, aspect="auto")
        ax.plot(7, 3, marker="*", color="red", markersize=13, label="Tx (4,4)")
        ax.set_title(title, fontsize=13.0)
        ax.set_xlabel("Staggered Grid Col (1..16)", fontsize=11.8)
        if col == 0:
            ax.set_ylabel("Array Row (1..8)", fontsize=11.8)
        ax.set_xticks(range(0, 16, 3), [str(i + 1) for i in range(0, 16, 3)], fontsize=10.8)
        ax.set_yticks(range(8), [str(i + 1) for i in range(8)], fontsize=10.8)
        cb = fig.colorbar(im, ax=ax, fraction=0.058, pad=0.03)
        cb.ax.tick_params(labelsize=10.4)

    rep_specs = [
        ("Row4 k=3 (Ref)", channel_id_from_rk(4, 3), "#222222"),
        ("Row4 k=7 (Low G)", channel_id_from_rk(4, 7), "#e41a1c"),
        ("Row8 k=2 (Hi Delay)", channel_id_from_rk(8, 2), "#377eb8"),
        ("Row8 k=6 (Weak)", channel_id_from_rk(8, 6), "#4daf4a"),
        ("Row8 k=7 (Weakest)", channel_id_from_rk(8, 7), "#984ea3"),
    ]
    H_raw = oos_metal["H_oos_raw"]
    H_after = oos_metal["H_oos_cal"]
    W = cal_res["wiener_filters"]
    ax_amp = fig.add_subplot(gs_bot[0, 0])
    ax_ph = fig.add_subplot(gs_bot[0, 1])
    ax_wf = fig.add_subplot(gs_bot[0, 2])

    for ax_b in (ax_amp, ax_ph):
        ax_b.axvspan(work_band[0] / 1e9, (work_band[0] + taper_hz) / 1e9, color="#e0e0e0", alpha=0.55, label="50 MHz Taper")
        ax_b.axvspan((work_band[1] - taper_hz) / 1e9, work_band[1] / 1e9, color="#e0e0e0", alpha=0.55)

    for label, cid, col in rep_specs:
        if cid == rep_specs[0][1]:
            ax_amp.plot(f_ghz, np.abs(H_after[cid, work_mask]), ls="-", lw=2.2, color=col, label=label)
        else:
            ax_amp.plot(f_ghz, np.abs(H_raw[cid, work_mask]), ls="--", lw=1.5, color=col, alpha=0.6)
            ax_amp.plot(f_ghz, np.abs(H_after[cid, work_mask]), ls="-", lw=2.2, color=col, label=label)
        ax_ph.plot(f_ghz, np.unwrap(np.angle(H_raw[cid, work_mask])), ls="--", lw=1.5, color=col, alpha=0.6)
        ax_ph.plot(f_ghz, np.unwrap(np.angle(H_after[cid, work_mask])), ls="-", lw=2.2, color=col, label=label)

    ax_amp.set_title("Test-Set Gain (Dashed=Raw, Solid=Cal)", fontsize=12.8)
    ax_amp.set_xlabel("Digital Frequency $f_D$ (GHz)", fontsize=12.0)
    ax_amp.set_ylabel("Relative Gain $|H_{\\mathrm{test}}|$", fontsize=12.0)
    ax_amp.set_xlim(work_band[0] / 1e9, work_band[1] / 1e9)
    ax_amp.set_ylim(0.05, 1.50)
    ax_amp.tick_params(labelsize=11.0)
    ax_amp.grid(True, alpha=0.3)
    ax_amp.legend(fontsize=9.4, ncol=2, loc="lower center")

    ax_ph.set_title("Test-Set Phase ($\\phi_{0,i}$ Corrected)", fontsize=12.8)
    ax_ph.set_xlabel("Digital Frequency $f_D$ (GHz)", fontsize=12.0)
    ax_ph.set_ylabel("Relative Phase (rad)", fontsize=12.0)
    ax_ph.set_xlim(work_band[0] / 1e9, work_band[1] / 1e9)
    ax_ph.tick_params(labelsize=11.0)
    ax_ph.grid(True, alpha=0.3)
    ax_ph.legend(fontsize=9.4, ncol=2, loc="upper left")

    grp, al_spec = metal_test_al[len(metal_test_al) // 2]
    _, _, rho_m = get_tx_rx_positions_m(0.0)
    r_i = np.hypot(rho_m, 2.0 * float(grp["distance_m"]))
    tau_i = cal_res["tau0_sys_s"] + r_i / C_LIGHT
    diff_raw = al_spec - cal_res["D_spec"]
    diff_cal = diff_raw * W
    mf_raw = matched_filter_analytic(diff_raw, freqs=freqs, band=cal_res["band_work"], upsample=8)
    mf_cal = matched_filter_analytic(diff_cal, freqs=freqs, band=cal_res["band_work"], upsample=8)
    dt_ns = np.linspace(-1.5, 1.5, 121)
    for label, cid, col in rep_specs:
        t_eval = tau_i[cid] + dt_ns * 1e-9
        w_raw = eval_coherent_2nd_nyquist(mf_raw[cid], upsample=8, tau_s=t_eval)
        w_cal = eval_coherent_2nd_nyquist(mf_cal[cid], upsample=8, tau_s=t_eval)
        ax_wf.plot(dt_ns, np.real(w_raw) / (np.max(np.abs(w_raw)) + 1e-12), ls="--", lw=1.4, color=col, alpha=0.55)
        ax_wf.plot(dt_ns, np.real(w_cal) / (np.max(np.abs(w_cal)) + 1e-12), ls="-", lw=2.2, color=col, label=label)
    ax_wf.axvline(0.0, color="k", ls=":", lw=1.3)
    ax_wf.set_title(f"Coherent Real-Part Lock ({grp['name']})", fontsize=12.8)
    ax_wf.set_xlabel("Time Offset $t - \\tau_i(d_m)$ (ns)", fontsize=12.0)
    ax_wf.set_ylabel("Normalized Real Amplitude", fontsize=12.0)
    ax_wf.tick_params(labelsize=11.0)
    ax_wf.grid(True, alpha=0.3)
    ax_wf.legend(fontsize=9.6, loc="upper right")
    fig.savefig(out_dir / "fig1_2_calibration_heatmaps_and_channels.png")
    plt.close(fig)

    # --- fig1_3 ---
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.2))
    r_m = cal_res["r_ref_cal_m"]
    tau_ns = cal_res["tau_ref_obs_s"] * 1e9
    tau0_ns = cal_res["tau0_sys_s"] * 1e9
    slope_ols, intercept_ols = np.polyfit(r_m, tau_ns, 1)
    r_line = np.linspace(r_m.min() - 0.08, r_m.max() + 0.08, 100)
    axes[0].scatter(r_m, tau_ns, color="#1f78b4", s=72, zorder=5, label="Measured Plate Peaks $\\tau_{\\mathrm{ref}}^{(m)}$")
    axes[0].plot(
        r_line, tau0_ns + (r_line / C_LIGHT) * 1e9, "r-", lw=2.5,
        label=f"Fixed-$c$ Fit: $\\tau_{{0,\\mathrm{{sys}}}} = {tau0_ns:.4f} \\pm {cal_res['tau0_sys_std_s']*1e9:.4f}$ ns",
    )
    axes[0].plot(
        r_line, intercept_ols + slope_ols * r_line, color="#1b9e77", ls="--", lw=2.1,
        label=f"Free-Slope OLS ($R^2={cal_res['tau0_fit_r2']:.4f}$)",
    )
    axes[0].set_title("System Zero-Delay Offset $\\tau_{0,\\mathrm{sys}}$ Regression", fontsize=13.2)
    axes[0].set_xlabel("Reference Two-Way Path $R_{\\mathrm{ref}}(d_m)$ (m)", fontsize=12.2)
    axes[0].set_ylabel("Observed Arrival Time $\\tau_{\\mathrm{ref}}^{(m)}$ (ns)", fontsize=12.2)
    axes[0].tick_params(labelsize=11.2)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=10.4, loc="upper left")

    mask_w = band_mask(freqs, (0.28e9, 1.72e9))
    f_ghz_w = freqs[mask_w] / 1e9
    W_sub = cal_res["wiener_filters"][:, mask_w]
    taper_sub = cal_res["taper"][mask_w]
    show_chs = [
        ("Row4 k=3 (Ref)", channel_id_from_rk(4, 3), "#222222"),
        ("Row4 k=7 (Low Gain)", channel_id_from_rk(4, 7), "#e41a1c"),
        ("Row8 k=2 (Edge)", channel_id_from_rk(8, 2), "#377eb8"),
        ("Row8 k=7 (Weakest, Capped)", channel_id_from_rk(8, 7), "#984ea3"),
    ]
    axes[1].plot(f_ghz_w, taper_sub, "k:", lw=2.1, label="Raised-Cosine Taper $T(f_D)$")
    for lbl, cid, col in show_chs:
        axes[1].plot(f_ghz_w, np.abs(W_sub[cid]), lw=2.3, color=col, label=lbl)
    axes[1].axvline(0.35, color="gray", ls="--", lw=1.1)
    axes[1].axvline(1.65, color="gray", ls="--", lw=1.1)
    axes[1].set_title("Adaptive Wiener Inverse Filter Gain $|W_i(f_D)|$", fontsize=13.2)
    axes[1].set_xlabel("Digital Frequency $f_D$ (GHz)", fontsize=12.2)
    axes[1].set_ylabel("Filter Gain $|W_i(f_D)|$", fontsize=12.2)
    axes[1].tick_params(labelsize=11.2)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=10.2, loc="upper right")
    fig.tight_layout()
    fig.savefig(out_dir / "fig1_3_tau0_regression_and_wiener.png")
    plt.close(fig)

    # --- fig1_4 ---
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.2))
    ref_ch = cal_res["ref_ch_id"]
    template_cal = dw_model["empty_cal_template_spec"]
    svd_basis = dw_model["empty_cal_svd_basis"]
    bounds = dw_model["dw_window_bounds_s"]
    t_ns = np.arange(NP * 4, dtype=np.float64) * (TS / 4.0) * 1e9
    win_plot = (t_ns >= 97.5) & (t_ns <= 111.5)

    for ax, (grp, al_spec), title_pfx in [
        (axes[0], wall_cal_al[0], f"Near Wall ({wall_cal_al[0][0]['name']})"),
        (axes[1], wall_test_al[-1], f"Far Wall ({wall_test_al[-1][0]['name']})"),
    ]:
        y_cal = al_spec * W
        e_sub = y_cal - template_cal
        e_svd1, _, _ = suppress_direct_wave_svd(y_cal, svd_basis, bounds, k_svd=1, freqs=freqs, band=BAND_WORK)
        e_svd2_reg, _, _ = suppress_direct_wave_svd(y_cal, svd_basis, bounds, k_svd=2, freqs=freqs, band=BAND_WORK, reg_higher_modes=0.05)
        e_svd2_unreg, _, _ = suppress_direct_wave_svd(y_cal, svd_basis, bounds, k_svd=2, freqs=freqs, band=BAND_WORK, reg_higher_modes=0.0)

        ref_pk = 1.0
        for lbl, spec_x, col, ls in [
            ("Calibrated Raw", y_cal, "#7f7f7f", "-"),
            ("Method A: Mean Template", e_sub, "#ff7f00", "--"),
            ("Method B: SVD K=1 (Main)", e_svd1, "#1f78b4", "-"),
            ("Method B: Reg SVD K=2", e_svd2_reg, "#33a02c", "-."),
            ("Control: Unreg K=2", e_svd2_unreg, "#e41a1c", ":"),
        ]:
            mf = matched_filter_analytic(spec_x[ref_ch : ref_ch + 1], freqs=freqs, band=BAND_WORK, upsample=4)[0]
            if lbl == "Calibrated Raw":
                ref_pk = float(np.max(np.abs(mf[win_plot])))
            db = 20.0 * np.log10(np.maximum(np.abs(mf[win_plot]), 1e5) / ref_pk)
            ax.plot(t_ns[win_plot], db, color=col, ls=ls, lw=2.1, label=lbl)

        ax.axvspan(bounds[ref_ch, 0] * 1e9, bounds[ref_ch, 1] * 1e9, color="#ffcccc", alpha=0.35, label="Early Gate $\\Omega_{\\mathrm{dw}}$")
        t_tgt_ns = (cal_res["tau0_sys_s"] + np.hypot(rho_m[ref_ch], 2.0 * grp["distance_m"]) / C_LIGHT) * 1e9
        ax.axvline(t_tgt_ns, color="green", ls=":", lw=1.9, label=f"Target ({t_tgt_ns:.2f} ns)")
        ax.set_title(f"{title_pfx}", fontsize=13.0)
        ax.set_xlabel("Canonical Time $t$ (ns)", fontsize=12.0)
        ax.set_ylabel("Amplitude Rel. DW Peak (dB)", fontsize=12.0)
        ax.set_ylim(-55, 3)
        ax.tick_params(labelsize=11.0)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9.2, loc="lower right")

    methods = [
        "Method A (Template Sub)",
        "Method B (SVD K=1, Main)",
        "Method B (SVD K=2, Reg)",
        "Method B (SVD K=2, Unreg)",
    ]
    short_names = ["Method A\nTemplate", "Method B\nSVD K=1", "Method B\nReg K=2", "Control\nUnreg K=2"]
    x_m = np.arange(len(methods))
    bw = 0.20
    m_dwsr = [dw_eval_metal["summary"][m]["dwsr_db_mean"] for m in methods]
    w_dwsr = [dw_eval_wall["summary"][m]["dwsr_db_mean"] for m in methods]
    m_tcr = [dw_eval_metal["summary"][m]["tcr_db_mean"] for m in methods]
    w_tcr = [dw_eval_wall["summary"][m]["tcr_db_mean"] for m in methods]
    axes[2].bar(x_m - 1.5 * bw, m_dwsr, width=bw, label="Metal DWSR", color="#1b9e77")
    axes[2].bar(x_m - 0.5 * bw, w_dwsr, width=bw, label="Wall DWSR", color="#66a61e")
    axes[2].bar(x_m + 0.5 * bw, m_tcr, width=bw, label="Metal TCR", color="#7570b3")
    axes[2].bar(x_m + 1.5 * bw, w_tcr, width=bw, label="Wall TCR", color="#e7298a")
    for xi, vals in enumerate(zip(m_dwsr, w_dwsr, m_tcr, w_tcr)):
        for off, val in zip([-1.5 * bw, -0.5 * bw, 0.5 * bw, 1.5 * bw], vals):
            axes[2].text(xi + off, val + 0.6, f"{val:.1f}", ha="center", va="bottom", fontsize=8.5)
    axes[2].set_title("DWSR & TCR Comparison", fontsize=13.0)
    axes[2].set_xticks(x_m, short_names, fontsize=10.4)
    axes[2].set_ylabel("Magnitude / Power Ratio (dB)", fontsize=12.0)
    axes[2].set_ylim(0, 53.0)
    axes[2].tick_params(axis="y", labelsize=11.0)
    axes[2].grid(True, axis="y", alpha=0.3)
    axes[2].legend(fontsize=9.8, ncol=2, loc="upper left")
    fig.tight_layout()
    fig.savefig(out_dir / "fig1_4_direct_wave_suppression.png")
    plt.close(fig)

    # --- fig1_5 ---
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.2))
    curves = ranging_res["sample_curves"]
    wall_keys = [k for k in curves if k.startswith("Wall Test")]
    sample_key = wall_keys[0] if wall_keys else next(iter(curves))
    c_obj = curves[sample_key]
    dg = c_obj["d_grid_cm"]
    axes[0].plot(dg, c_obj["J_single_cal"] / np.max(c_obj["J_single_cal"]), ":", lw=1.8, color="#888888", label="Single-Ch (Row4 k=3)")
    axes[0].plot(dg, c_obj["J_1st_nyq"] / np.max(c_obj["J_1st_nyq"]), "-.", lw=1.8, color="#7570b3", label="63-Ch 1st-Nyq Coh.")
    axes[0].plot(dg, c_obj["J_incoh"] / np.max(c_obj["J_incoh"]), "--", lw=2.0, color="#ff7f00", label="63-Ch Incoherent")
    axes[0].plot(dg, c_obj["J_coh"] / np.max(c_obj["J_coh"]), "-", lw=2.5, color="#e41a1c", label="63-Ch 2nd-Nyq Coh.")
    axes[0].axvline(c_obj["true_cm"], color="green", ls="--", lw=1.9, label=f"Nom {c_obj['true_cm']:.1f} (Est {c_obj['d_hat_cm']:.2f})")
    axes[0].set_title(f"Wall Focusing ({sample_key.split('::')[-1]})", fontsize=13.0)
    axes[0].set_xlabel("Candidate Normal Distance $d$ (cm)", fontsize=12.0)
    axes[0].set_ylabel("Normalized Focusing Amp.", fontsize=12.0)
    axes[0].set_xlim(32, 160)
    axes[0].tick_params(labelsize=11.0)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=9.6, loc="upper right")

    df_det = pd.DataFrame(ranging_res["details"])
    main_df = df_det[df_det["model"] == "63-ch Coherent 2nd-Nyq (Main)"]
    split_styles = [
        ("Metal Cal", "o", "#1b9e77", "Metal Cal (n=10)"),
        ("Metal Test", "s", "#377eb8", "Metal Test (n=10)"),
        ("Wall Cal (Cross-Target)", "^", "#ff7f00", "Wall Cross-Cal (n=10)"),
        ("Wall Test (Cross-Target)", "D", "#e41a1c", "Wall Cross-Test (n=10)"),
    ]
    d_line = np.linspace(38, 126, 100)
    axes[1].plot(d_line, d_line, "k--", lw=1.6, label="Ideal Line ($\\hat{d}=d$)")
    for sp, mk, col, lbl in split_styles:
        sub = main_df[main_df["split"] == sp]
        if len(sub) > 0:
            axes[1].scatter(sub["distance_true_cm"], sub["distance_pred_cm"], marker=mk, color=col, s=60, alpha=0.9, label=lbl)
    axes[1].set_title("Estimated vs. Nominal Distance", fontsize=13.0)
    axes[1].set_xlabel("Nominal Normal Distance $d$ (cm)", fontsize=12.0)
    axes[1].set_ylabel("Estimated Distance $\\hat{d}$ (cm)", fontsize=12.0)
    axes[1].tick_params(labelsize=11.0)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=9.8, loc="upper left")

    df_sum = pd.DataFrame(ranging_res["summary"])
    models = [
        "Single-ch (Uncal)",
        "Single-ch (Cal+SVD)",
        "63-ch Coherent 1st-Nyq",
        "63-ch Incoherent",
        "63-ch Huber WLS-TOA",
        "63-ch Coherent 2nd-Nyq (Main)",
    ]
    short_m = ["1-Ch\nUncal", "1-Ch\nCal", "63-Ch\n1st-Nyq", "63-Ch\nIncoh", "Huber\nWLS", "63-Ch\n2nd-Nyq"]
    xm2 = np.arange(len(models))
    bw2 = 0.37
    m_rmse = [float(df_sum[(df_sum["split"] == "Metal Test") & (df_sum["model"] == m)]["rmse_cm"].iloc[0]) for m in models]
    w_rmse = [float(df_sum[(df_sum["split"] == "Wall Test (Cross-Target)") & (df_sum["model"] == m)]["rmse_cm"].iloc[0]) for m in models]
    axes[2].bar(xm2 - bw2 / 2, m_rmse, width=bw2, color="#377eb8", label="Metal Test RMSE")
    axes[2].bar(xm2 + bw2 / 2, w_rmse, width=bw2, color="#e41a1c", label="Wall Test RMSE")
    for xi, (mv, wv) in enumerate(zip(m_rmse, w_rmse)):
        axes[2].text(xi - bw2 / 2 - 0.03, mv + 0.05, f"{mv:.2f}", ha="center", va="bottom", fontsize=8.8)
        axes[2].text(xi + bw2 / 2 + 0.03, wv + 0.05, f"{wv:.2f}", ha="center", va="bottom", fontsize=8.8)
    axes[2].set_title("Held-Out Ranging RMSE (cm)", fontsize=13.0)
    axes[2].set_xticks(xm2, short_m, fontsize=10.2)
    axes[2].set_ylabel("RMSE (cm)", fontsize=12.0)
    axes[2].set_ylim(0, 2.45)
    axes[2].tick_params(axis="y", labelsize=11.0)
    axes[2].grid(True, axis="y", alpha=0.3)
    axes[2].legend(fontsize=10.0, loc="upper right")
    fig.tight_layout()
    fig.savefig(out_dir / "fig1_5_ranging_focusing_and_errors.png")
    plt.close(fig)


# ==============================================================================
# Problem 2, Problem 3, and Section 5.4 Deghosting Figures
# ==============================================================================
def generate_imaging_and_deghosting_figures(out_dir: Path) -> None:
    bundle = load_calibration_bundle(REPO_ROOT / "problem1/outputs/calibration_bundle.npz")
    p1_summary = json.loads((REPO_ROOT / "problem1/outputs/calibration_summary.json").read_text(encoding="utf-8"))
    diel_json = json.loads((REPO_ROOT / "problem2/outputs/dielectric_analysis.json").read_text(encoding="utf-8"))
    dg_json = json.loads((REPO_ROOT / "problem3/outputs/deghosting_ablation.json").read_text(encoding="utf-8"))

    tau0_sys_s = float(bundle["tau0_sys_s"])
    w_ch = np.asarray(bundle["channel_weights"], dtype=np.float64)
    band_work = tuple(float(x) for x in bundle["band_work"])
    freqs = bundle["freqs"]
    W_dg = np.asarray(bundle["deghost_filters"], dtype=np.complex128)

    # Load 33 real wall imaging groups ONCE
    wall_groups_img = list_imaging_groups(get_imaging_dir("墙体"))
    wall_specs = []
    for grp in wall_groups_img:
        raw_63, _ = load_group_aligned_cycles(grp.row_files, q_mode="auto")
        proc = preprocess_group_signals(raw_63, bundle, dw_mode="svd", cross_scene_dw_only=False)
        wall_specs.append(np.asarray(proc["spec_clean"], dtype=np.complex128))
    traces_33 = np.stack(wall_specs, axis=0)

    # --- Problem 2 ---
    mf_r4, _, w4 = prepare_row_mf_bank(traces_33, row=4, is_freq=True, band=band_work, upsample=8, channel_weights_63=w_ch)
    mf_r3, _, w3 = prepare_row_mf_bank(traces_33, row=3, is_freq=True, band=band_work, upsample=8, channel_weights_63=w_ch)
    mf_r5, _, w5 = prepare_row_mf_bank(traces_33, row=5, is_freq=True, band=band_work, upsample=8, channel_weights_63=w_ch)

    x_opt, y_opt, _, _ = make_grid_2d(dx_cm=1.0, dy_cm=1.0)

    def _render_opt(cand: GainParams) -> np.ndarray:
        return backproject_2d(
            mf_r4, tau0_sys_s=tau0_sys_s, upsample=8, row=4, x_cm=x_opt, y_cm=y_opt,
            gain_mode="physics", gain_params=cand, channel_weights=w4,
        ).I_cf_bp

    best_params, opt_history = optimize_gain_params(
        _render_opt, x_opt, y_opt, r0_m=0.50, gammas=(1.0,),
        betas_per_m=(0.0, 0.30, 0.60, 0.90, 1.20, 1.50),
        r_cuts_m=(1.00,), r_maxs_m=(2.20, 2.35, 2.50, 2.65, 2.80, 2.95, 3.10),
        ps=(6.0,), target_ba_ratio=0.90,
    )
    agc_table = compute_agc_range_gain(mf_r4, tau0_sys_s=tau0_sys_s, upsample=8, fs=FS)

    x_hi, y_hi, _, _ = make_grid_2d(dx_cm=0.5, dy_cm=0.5)
    gain_results = {}
    for gmode in ("none", "sec", "agc", "physics"):
        gain_results[gmode] = backproject_2d(
            mf_r4, tau0_sys_s=tau0_sys_s, upsample=8, row=4, x_cm=x_hi, y_cm=y_hi,
            gain_mode=gmode, gain_params=best_params, agc_table=agc_table if gmode == "agc" else None,
            nyquist_mode="2nd_nyq", channel_weights=w4,
        )
    res_1st_nyq = backproject_2d(
        mf_r4, tau0_sys_s=tau0_sys_s, upsample=8, row=4, x_cm=x_hi, y_cm=y_hi,
        gain_mode="physics", gain_params=best_params, nyquist_mode="1st_nyq", channel_weights=w4,
    )
    res_r3 = backproject_2d(
        mf_r3, tau0_sys_s=tau0_sys_s, upsample=8, row=3, x_cm=x_hi, y_cm=y_hi,
        gain_mode="physics", gain_params=best_params, channel_weights=w3,
    )
    res_r5 = backproject_2d(
        mf_r5, tau0_sys_s=tau0_sys_s, upsample=8, row=5, x_cm=x_hi, y_cm=y_hi,
        gain_mode="physics", gain_params=best_params, channel_weights=w5,
    )
    row_results = {3: res_r3, 4: gain_results["physics"], 5: res_r5}
    sl_ref_cf = evaluate_wall_image_metrics(gain_results["none"].I_cf_bp, x_hi, y_hi)["sidelobe_A_rel_db"]
    metrics_cf = {
        gm: evaluate_wall_image_metrics(gain_results[gm].I_cf_bp, x_hi, y_hi, baseline_sidelobe_a_rel_db=sl_ref_cf)
        for gm in ("none", "sec", "agc", "physics")
    }

    row_fits = {}
    for r_idx, res in row_results.items():
        xa, ya, wa = extract_wall_ridge_points(res.I_bp_abs, x_hi, y_hi, y_range_cm=(22.0, 82.0), x_range_cm=(15.0, 115.0), rel_thresh=0.30)
        fit_a = fit_line_ransac_wtls(xa, ya, wa, label=f"Wall_A_Row{r_idx}", inlier_thresh_cm=3.5)
        xb, yb, wb = extract_wall_ridge_points(res.I_bp_abs, x_hi, y_hi, y_range_cm=(184.0, 236.0), x_range_cm=(-15.0, 135.0), rel_thresh=0.25)
        fit_b = fit_line_ransac_wtls(xb, yb, wb, label=f"Wall_B_Row{r_idx}", inlier_thresh_cm=3.5)
        row_fits[r_idx] = (fit_a, fit_b)

    # --- P2 fig1 ---
    r_m = np.linspace(0.15, 2.95, 561)
    r_cm = r_m * 100.0
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.3), constrained_layout=True)
    ax = axes[0]
    ax.axvspan(35.0, 68.0, color="#90CAF9", alpha=0.22, label="Wall A (~37-67 cm)")
    ax.axvspan(195.0, 238.0, color="#FFCC80", alpha=0.25, label="Wall B (~200-235 cm)")
    ax.axvline(best_params.r_cut_m * 100.0, color="#6A1B9A", ls=":", lw=1.7, label=f"$r_{{cut}}$ = {best_params.r_cut_m*100:.0f} cm")
    ax.axvline(best_params.r_max_m * 100.0, color="#37474F", ls="--", lw=1.7, label=f"$r_{{max}}$ = {best_params.r_max_m*100:.0f} cm")
    ax.plot(r_cm, compute_gain_curve(r_m, mode="none"), color="#78909C", ls="--", lw=2.1, label="No Gain (G=1)")
    ax.plot(r_cm, compute_gain_curve(r_m, mode="sec", params=best_params), color="#1E88E5", lw=2.4, label=f"SEC ($\\gamma$={best_params.gamma:.2f})")
    ax.plot(r_cm, compute_gain_curve(r_m, mode="agc", params=best_params, agc_table=agc_table), color="#FB8C00", lw=2.2, alpha=0.92, label="Sliding AGC")
    ax.plot(r_cm, compute_gain_curve(r_m, mode="physics", params=best_params), color="#D81B60", lw=2.8, label=f"Piecewise ($\\beta$={best_params.beta_per_m:.2f}/m)")
    ax.set_yscale("log")
    ax.set_xlim(15.0, 295.0)
    ax.set_ylim(0.15, 130.0)
    ax.set_xlabel("Equivalent One-Way Range $r$ (cm)", fontsize=12.2)
    ax.set_ylabel("Range Gain $G(r)$ (Log Scale)", fontsize=12.2)
    ax.set_title("(a) Comparison of Range Gain Functions $G(r)$", fontsize=13.0)
    ax.tick_params(labelsize=11.2)
    ax.grid(True, which="both", ls="--", alpha=0.35)
    ax.legend(fontsize=9.8, loc="upper left", ncol=2, framealpha=0.92)

    ax2 = axes[1]
    df_opt = pd.DataFrame(opt_history)
    piv = df_opt.pivot_table(index="r_max_m", columns="beta_per_m", values="score", aggfunc="max")
    im = ax2.imshow(piv.values, aspect="auto", cmap="viridis", origin="lower")
    ax2.set_xticks(np.arange(len(piv.columns)), [f"{v:.2f}" for v in piv.columns], fontsize=11.2)
    ax2.set_yticks(np.arange(len(piv.index)), [f"{v:.2f}" for v in piv.index], fontsize=11.2)
    for iy in range(piv.shape[0]):
        for ix in range(piv.shape[1]):
            val = piv.values[iy, ix]
            if np.isfinite(val):
                is_opt = np.isclose(piv.index[iy], best_params.r_max_m) and np.isclose(piv.columns[ix], best_params.beta_per_m)
                ax2.text(
                    ix, iy, f"{val:.2f}" + ("\n*" if is_opt else ""),
                    ha="center", va="center",
                    color="black" if (is_opt or val > 0.72 * float(np.nanmax(piv.values))) else "white",
                    fontweight="bold" if is_opt else "normal", fontsize=11.4 if is_opt else 10.8,
                )
    cb = fig.colorbar(im, ax=ax2)
    cb.set_label("Objective Score $J_{\\mathrm{gain}}$", fontsize=12.0)
    cb.ax.tick_params(labelsize=11.0)
    ax2.set_xlabel(r"Through-Wall Attenuation $\beta\ (\mathrm{m}^{-1})$", fontsize=12.2)
    ax2.set_ylabel(r"Far-Range Soft Roll-Off $r_{\max}\ (\mathrm{m})$", fontsize=12.2)
    ax2.set_title(f"(b) Blind $(\\beta, r_{{\\max}})$ Grid Score ($\\gamma={best_params.gamma:.1f}, r_{{\\mathrm{{cut}}}}={best_params.r_cut_m:.1f}$ m)", fontsize=13.0)
    fig.savefig(out_dir / "fig1_gain_curves_comparison.png")
    plt.close(fig)

    # --- P2 fig2 ---
    order = [
        ("none", "No Gain (G=1)"),
        ("sec", "Spreading Only (SEC)"),
        ("agc", "Sliding-Window AGC"),
        ("physics", "Piecewise Gain (Prop.)"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(14.0, 4.3), sharex=True, sharey=True, constrained_layout=True)
    for ax, (key, title) in zip(axes.ravel(), order):
        res = gain_results[key]
        m = metrics_cf[key]
        img_db = _to_db_2d(res.I_cf_bp, floor_db=-32.0, y_cm=res.y_cm)
        im = ax.imshow(img_db, origin="lower", extent=[res.x_cm[0], res.x_cm[-1], res.y_cm[0], res.y_cm[-1]], aspect="equal", cmap="inferno", vmin=-32.0, vmax=0.0)
        ax.axhline(15.0, color="#BDBDBD", ls=":", lw=1.1, alpha=0.8)
        _overlay_wall_gt_en(ax, label_gt=(key == "none"))
        ax.set_title(f"{title}\nSCR_B={m['scr_B_db']:.1f}, CNR_B={m['cnr_B_db']:.1f} dB", fontsize=11.8)
        ax.set_xlabel("x (cm)", fontsize=12.0)
        ax.set_xlim(-20, 140)
        ax.set_ylim(0, 250)
        ax.tick_params(labelsize=11.0)
    axes[0].set_ylabel("y (cm)", fontsize=12.0)
    axes[0].legend(loc="lower right", fontsize=9.6, framealpha=0.88)
    cb = fig.colorbar(im, ax=axes, shrink=0.90, pad=0.015)
    cb.set_label("Normalized Magnitude (dB)", fontsize=12.0)
    cb.ax.tick_params(labelsize=11.0)
    fig.savefig(out_dir / "fig2_gain_ablation_2d.png")
    plt.close(fig)

    # --- P2 fig3 (1x4 horizontal row for crisp full-width stacked layout in Fig 10a) ---
    res_2nd = gain_results["physics"]
    y_ge20 = res_2nd.y_cm >= 20.0
    ref_bp = float(np.max(res_2nd.I_bp_abs[y_ge20, :]))
    ref_cf = float(np.max(res_2nd.I_cf_bp[y_ge20, :]))
    panels3 = [
        (res_2nd.I_bp_abs, "2nd-Nyq: Standard BP\n|I_BP|", ref_bp),
        (res_2nd.I_cf_bp, "2nd-Nyq: Coherence\nCF-BP (Main)", ref_cf),
        (res_1st_nyq.I_bp_abs, "1st-Nyq Control:\nStandard BP", ref_bp),
        (res_1st_nyq.I_cf_bp, "1st-Nyq Control:\nCF-BP (Wall A Lost)", ref_cf),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(14.0, 4.3), sharex=True, sharey=True, constrained_layout=True)
    for idx, (ax, (img, title, ref)) in enumerate(zip(axes.ravel(), panels3)):
        img_db = _to_db_2d(img, ref_max=ref, floor_db=-32.0, y_cm=res_2nd.y_cm)
        im = ax.imshow(img_db, origin="lower", extent=[res_2nd.x_cm[0], res_2nd.x_cm[-1], res_2nd.y_cm[0], res_2nd.y_cm[-1]], aspect="equal", cmap="inferno", vmin=-32.0, vmax=0.0)
        _overlay_wall_gt_en(ax, label_gt=(idx == 0))
        ax.set_title(title, fontsize=11.8)
        ax.set_xlabel("x (cm)", fontsize=12.0)
        ax.set_xlim(-20, 140)
        ax.set_ylim(0, 250)
        ax.tick_params(labelsize=11.0)
    axes[0].set_ylabel("y (cm)", fontsize=12.0)
    axes[0].legend(loc="lower right", fontsize=9.6, framealpha=0.88)
    cb = fig.colorbar(im, ax=axes, shrink=0.90, pad=0.015)
    cb.set_label("Rel. 2nd-Nyquist Peak (dB)", fontsize=12.0)
    cb.ax.tick_params(labelsize=11.0)
    fig.savefig(out_dir / "fig3_bp_vs_cf_and_nyquist_ablation.png")
    plt.close(fig)

    # --- P2 fig4 ---
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.3), sharex=True, sharey=True, constrained_layout=True)
    for ax, r in zip(axes, (3, 4, 5)):
        res = row_results[r]
        fa, fb = row_fits[r]
        img_db = _to_db_2d(res.I_cf_bp, floor_db=-32.0, y_cm=res.y_cm)
        im = ax.imshow(img_db, origin="lower", extent=[res.x_cm[0], res.x_cm[-1], res.y_cm[0], res.y_cm[-1]], aspect="equal", cmap="inferno", vmin=-32.0, vmax=0.0)
        _overlay_wall_gt_en(ax, label_gt=(r == 3))
        ax.plot([fa.x_start_cm, fa.x_end_cm], [fa.y_start_cm, fa.y_end_cm], color="#76FF03", lw=2.4, label="WTLS+RANSAC Fit" if r == 3 else None)
        ax.plot([fb.x_start_cm, fb.x_end_cm], [fb.y_start_cm, fb.y_end_cm], color="#76FF03", lw=2.4)
        ax.set_title(f"Row {r} (z={res.z_cm:.1f} cm)\nA={fa.angle_deg:.2f}° | B y0={fb.intercept_b_cm:.1f}", fontsize=12.0, pad=6)
        ax.set_xlabel("x (cm)", fontsize=12.0)
        ax.set_xlim(-20, 140)
        ax.set_ylim(0, 250)
        ax.tick_params(labelsize=11.0)
    axes[0].set_ylabel("y (cm)", fontsize=12.0)
    axes[0].legend(loc="lower right", fontsize=10.0, framealpha=0.88)
    cb = fig.colorbar(im, ax=axes, shrink=0.90)
    cb.set_label("Normalized CF-BP Magnitude (dB)", fontsize=12.0)
    cb.ax.tick_params(labelsize=11.0)
    fig.savefig(out_dir / "fig4_cross_row_validation.png")
    plt.close(fig)

    # --- P2 fig5 ---
    fit_a4, fit_b4 = row_fits[4]
    occ_lo_fit = float(fit_a4.x_start_cm + 5.0)
    occ_hi_fit = float(fit_a4.x_end_cm - 5.0)
    unocc_wings = ((-15.0, max(-5.0, float(fit_a4.x_start_cm - 10.0))), (min(125.0, float(fit_a4.x_end_cm + 10.0)), 135.0))
    diel = analyze_through_wall_dielectric(
        res_2nd.I_bp_abs, x_hi, y_hi, wall_a_angle_deg=fit_a4.angle_deg,
        y_b_search_cm=(188.0, 238.0), unoccluded_x_ranges=unocc_wings, occluded_x_range=(occ_lo_fit, occ_hi_fit),
    )
    res_corr_25 = backproject_2d(
        mf_r4, tau0_sys_s=tau0_sys_s, upsample=8, row=4, x_cm=x_hi, y_cm=y_hi,
        gain_mode="physics", gain_params=best_params, channel_weights=w4,
        extra_delay_fn=lambda qc, tx, rx: compute_through_wall_delay_map_s(
            qc, tx, rx, eps_r=2.5,
            wall_a_p1_m=(fit_a4.x_start_cm / 100.0, fit_a4.y_start_cm / 100.0),
            wall_a_p2_m=(fit_a4.x_end_cm / 100.0, fit_a4.y_end_cm / 100.0),
        ),
    )
    res_corr_45 = backproject_2d(
        mf_r4, tau0_sys_s=tau0_sys_s, upsample=8, row=4, x_cm=x_hi, y_cm=y_hi,
        gain_mode="physics", gain_params=best_params, channel_weights=w4,
        extra_delay_fn=lambda qc, tx, rx: compute_through_wall_delay_map_s(
            qc, tx, rx, eps_r=4.5,
            wall_a_p1_m=(fit_a4.x_start_cm / 100.0, fit_a4.y_start_cm / 100.0),
            wall_a_p2_m=(fit_a4.x_end_cm / 100.0, fit_a4.y_end_cm / 100.0),
        ),
    )
    diel_25 = analyze_through_wall_dielectric(
        res_corr_25.I_bp_abs, x_hi, y_hi, wall_a_angle_deg=fit_a4.angle_deg,
        y_b_search_cm=(188.0, 238.0), unoccluded_x_ranges=unocc_wings, occluded_x_range=(occ_lo_fit, occ_hi_fit),
    )
    diel_45 = analyze_through_wall_dielectric(
        res_corr_45.I_bp_abs, x_hi, y_hi, wall_a_angle_deg=fit_a4.angle_deg,
        y_b_search_cm=(188.0, 238.0), unoccluded_x_ranges=unocc_wings, occluded_x_range=(occ_lo_fit, occ_hi_fit),
    )
    prior_scan_entries = next(
        (v for v in diel_json.values() if isinstance(v, list) and len(v) >= 6 and isinstance(v[0], dict) and "eps_r" in v[0]),
        [],
    )

    fig = plt.figure(figsize=(14.0, 6.2), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.02, 1.15])
    occ_lo, occ_hi = diel.occluded_x_range_cm
    occ_mid = 0.5 * (occ_lo + occ_hi)

    ax_img = fig.add_subplot(gs[:, 0])
    img_db = _to_db_2d(res_2nd.I_cf_bp, floor_db=-32.0, y_cm=res_2nd.y_cm)
    im = ax_img.imshow(img_db, origin="lower", extent=[res_2nd.x_cm[0], res_2nd.x_cm[-1], res_2nd.y_cm[0], res_2nd.y_cm[-1]], aspect="equal", cmap="inferno", vmin=-32.0, vmax=0.0)
    _overlay_wall_gt_en(ax_img, label_gt=True)
    ax_img.scatter(fit_a4.inlier_x_cm, fit_a4.inlier_y_cm, s=16, color="#76FF03", alpha=0.85, label="Ridge Inliers")
    ax_img.scatter(fit_b4.inlier_x_cm, fit_b4.inlier_y_cm, s=14, color="#76FF03", alpha=0.75)
    ax_img.plot([fit_a4.x_start_cm, fit_a4.x_end_cm], [fit_a4.y_start_cm, fit_a4.y_end_cm], color="#FFFFFF", lw=2.4, label=f"Wall A: y={fit_a4.slope_k:.3f}x+{fit_a4.intercept_b_cm:.1f} ({fit_a4.angle_deg:.2f}°)")
    ax_img.plot([fit_b4.x_start_cm, fit_b4.x_end_cm], [fit_b4.y_start_cm, fit_b4.y_end_cm], color="#FF80AB", lw=2.4, label=f"Wall B: y={fit_b4.slope_k:.4f}x+{fit_b4.intercept_b_cm:.1f}")
    ax_img.axvspan(occ_lo, occ_hi, color="#80D8FF", alpha=0.09, label=f"Shadow [{occ_lo:.0f}, {occ_hi:.0f}] cm")
    ax_img.set_xlim(-20, 140)
    ax_img.set_ylim(0, 250)
    ax_img.set_xlabel("x (cm)", fontsize=12.0)
    ax_img.set_ylabel("y (cm)", fontsize=12.0)
    ax_img.set_title("(a) Wall Ridge Extraction & WTLS+RANSAC Fits", fontsize=12.6, pad=6)
    ax_img.tick_params(labelsize=11.0)
    ax_img.legend(loc="lower right", fontsize=9.4, framealpha=0.88)
    cb = fig.colorbar(im, ax=ax_img, shrink=0.90)
    cb.set_label("Normalized Magnitude (dB)", fontsize=11.8)
    cb.ax.tick_params(labelsize=10.8)

    ax_y = fig.add_subplot(gs[0, 1])
    ax_y.axvspan(occ_lo, occ_mid, color="#FFB74D", alpha=0.28, label=f"Left Core [{occ_lo:.0f}, {occ_mid:.0f}]")
    ax_y.axvspan(occ_mid, occ_hi, color="#FFE082", alpha=0.24, label=f"Right Diffr. [{occ_mid:.0f}, {occ_hi:.0f}]")
    ax_y.plot(diel.wall_b_x_cm, diel.wall_b_y_profile_cm, color="#1565C0", lw=2.2, label="Measured $y_B(x)$")
    ax_y.axhline(200.0, color="#424242", ls="--", lw=1.3, label="Nominal y=200 cm")
    ax_y.axhline(diel.y_b_unoccluded_cm, color="#2E7D32", ls=":", lw=1.8, label=f"Flank Med={diel.y_b_unoccluded_cm:.1f}")
    ax_y.axhline(diel.y_b_occluded_cm, color="#C62828", ls="-.", lw=1.8, label=f"Shadow Med={diel.y_b_occluded_cm:.1f}")
    ax_y.plot(diel_25.wall_b_x_cm, diel_25.wall_b_y_profile_cm, color="#00897B", ls="--", lw=1.9, label="Dry Brick $\\varepsilon_r$=2.5")
    ax_y.plot(diel_45.wall_b_x_cm, diel_45.wall_b_y_profile_cm, color="#7B1FA2", ls=":", lw=1.7, label="Solid Brick $\\varepsilon_r$=4.5")
    ax_y.set_xlim(-20, 140)
    ax_y.set_ylim(diel.y_b_search_cm[0] - 2.0, diel.y_b_search_cm[1] + 2.0)
    ax_y.set_xlabel("x (cm)", fontsize=11.8)
    ax_y.set_ylabel("Wall B Ridge $y_B$ (cm)", fontsize=11.8)
    ax_y.set_title(f"(b) Wall B Ridge (Shadow {diel.shadow_attenuation_db:.1f} dB, IQR={diel.y_b_occluded_iqr_cm:.1f} cm)", fontsize=12.6)
    ax_y.tick_params(labelsize=11.0)
    ax_y.grid(True, ls="--", alpha=0.35)
    ax_y.legend(fontsize=9.0, loc="upper right", ncol=2, framealpha=0.90)

    ax_s = fig.add_subplot(gs[1, 1])
    eps_arr = np.array([float(e["eps_r"]) for e in prior_scan_entries], dtype=np.float64)
    left_pk = np.array([float(e["left_core"]["cf_peak_gain_db"]) for e in prior_scan_entries], dtype=np.float64)
    left_mn = np.array([float(e["left_core"]["cf_mean_change_db"]) for e in prior_scan_entries], dtype=np.float64)
    right_pk = np.array([float(e["right_diffraction"]["cf_peak_gain_db"]) for e in prior_scan_entries], dtype=np.float64)
    ax_s.axvspan(2.0, 2.75, color="#B2DFDB", alpha=0.35, label="2D Core Focusing Band [2.0, 2.75]")
    ax_s.axhline(0.0, color="#424242", ls="--", lw=1.3)
    ax_s.plot(eps_arr, left_pk, "o-", color="#D81B60", lw=2.5, ms=6.2, label="Left Core [36,62] Peak Gain")
    ax_s.plot(eps_arr, left_mn, "s--", color="#1E88E5", lw=2.1, ms=5.5, label="Left Core Area Mean")
    ax_s.plot(eps_arr, right_pk, "^-.", color="#FB8C00", lw=2.1, ms=5.5, label="Right Diffr. Peak")
    i_best = int(np.argmax(left_pk))
    ax_s.annotate(
        f"Interior Peak\n($\\varepsilon_r$={eps_arr[i_best]:.2f}, {left_pk[i_best]:+.2f} dB)",
        xy=(eps_arr[i_best], left_pk[i_best]), xytext=(eps_arr[i_best] + 0.42, left_pk[i_best] - 0.8),
        fontsize=10.2, color="#880E4F", fontweight="bold", arrowprops=dict(arrowstyle="->", color="#880E4F", lw=1.4),
    )
    i_45 = int(np.argmin(np.abs(eps_arr - 4.5)))
    ax_s.annotate(
        f"Over-Compensated\n($\\varepsilon_r$=4.5: {left_pk[i_45]:+.2f} dB)",
        xy=(eps_arr[i_45], left_pk[i_45]), xytext=(3.05, left_pk[i_45] - 3.6),
        fontsize=10.0, color="#4A148C", arrowprops=dict(arrowstyle="->", color="#4A148C", lw=1.4),
    )
    ax_s.set_xlim(1.4, 4.6)
    ax_s.set_ylim(min(float(np.min(left_mn)), float(np.min(left_pk)), float(np.min(right_pk))) - 2.0, max(float(np.max(left_pk)), 7.0) + 1.8)
    ax_s.set_xlabel("Assumed Relative Permittivity $\\varepsilon_r$ of Front Wall A", fontsize=11.8)
    ax_s.set_ylabel("Refraction Focusing Gain (dB)", fontsize=11.8)
    ax_s.set_title("(c) 11-Point Dielectric Scan $\\varepsilon_r \\in [1.5, 4.5]$", fontsize=12.6)
    ax_s.tick_params(labelsize=11.0)
    ax_s.grid(True, ls="--", alpha=0.35)
    ax_s.legend(fontsize=9.4, loc="lower left", framealpha=0.90)
    fig.savefig(out_dir / "fig5_wall_fitting_and_dielectric_shadow.png")
    plt.close(fig)

    # --- Problem 3.1: Wall 3D ---
    x_pos_w = get_imaging_positions_m(len(wall_groups_img), "wall")
    grid_w = make_voxel_grid(x_bounds_cm=(-20.0, 140.0), y_bounds_cm=(0.0, 250.0), z_bounds_cm=(20.5, 80.5), step_cm=(1.5, 1.5, 2.0))
    gain_wall_3d = GainConfig.from_json(REPO_ROOT / "problem2/outputs/gain_params.json")
    bp_w_2nd = BackProjectionConfig(upsample=8, interp="cubic", phase_mode="2nd_nyq", cf_eta=0.75)
    bp_w_1st = BackProjectionConfig(upsample=8, interp="cubic", phase_mode="1st_nyq", cf_eta=0.75)

    res_w3d = reconstruct_3d(traces_33, x_pos_w, grid=grid_w, tau0_sys_s=tau0_sys_s, channel_weights=w_ch, gain_config=gain_wall_3d, bp_config=bp_w_2nd)
    res_w2d = reconstruct_2d_row_slice(traces_33, x_pos_w, x_bounds_cm=(-20.0, 140.0), y_bounds_cm=(0.0, 250.0), step_cm=(1.5, 1.5), row=4, tau0_sys_s=tau0_sys_s, channel_weights=w_ch, gain_config=gain_wall_3d, bp_config=bp_w_2nd)
    res_w1st = reconstruct_3d(traces_33, x_pos_w, grid=grid_w, tau0_sys_s=tau0_sys_s, channel_weights=w_ch, gain_config=gain_wall_3d, bp_config=bp_w_1st)
    an_w = analyze_wall_3d(res_w3d, result_2d_row=res_w2d, result_3d_1st_nyq=res_w1st)

    vol_w = res_w3d.v_cf
    xw, yw, zw = grid_w.x_cm, grid_w.y_cm, grid_w.z_cm
    vol_w_ref = float(np.max(vol_w[:, yw >= 20.0, :]))
    vol_w_db = 20.0 * np.log10(np.maximum(vol_w, 1e-12) / (vol_w_ref + 1e-18))
    vol_w_db[:, yw < 15.0, :] = -60.0
    leg_kw = dict(facecolor="#1a1a1a", edgecolor="#cccccc", labelcolor="white", framealpha=0.82)

    # wall_3d_multiview.png
    fig = plt.figure(figsize=(14.4, 6.4), dpi=300)
    gs = fig.add_gridspec(2, 4, width_ratios=[1.0, 1.0, 1.0, 0.042], wspace=0.26, hspace=0.35)
    for idx_col, z_t in enumerate([34.5, 54.5, 74.5]):
        iz = int(np.argmin(np.abs(zw - z_t)))
        ax = fig.add_subplot(gs[0, idx_col])
        ax.imshow(vol_w_db[:, :, iz].T, origin="lower", aspect="auto", extent=[xw[0], xw[-1], yw[0], yw[-1]], cmap="inferno", vmin=-30, vmax=0)
        for wall, color, lbl in ((an_w.front_wall, "cyan", "Fitted Wall A"), (an_w.back_wall, "lime", "Fitted Wall B")):
            xs = np.linspace(wall.bbox_cm["x_min_cm"], wall.bbox_cm["x_max_cm"], 50)
            ys = -(wall.a * (xs / 100.0) + wall.c * (zw[iz] / 100.0) + wall.d_m) / wall.b * 100.0
            ax.plot(xs, ys, color=color, lw=2.3, label=lbl)
        ax.plot([25, 106], [37, 56], "w--", lw=1.5, alpha=0.88, label="Nominal (Fig. 5b)")
        ax.plot([-20, 140], [200, 200], "w--", lw=1.5, alpha=0.88)
        ax.set_title(f"Horizontal Slice xOy (z = {zw[iz]:.1f} cm)", fontsize=12.6)
        ax.set_xlabel("x (cm)", fontsize=11.8)
        ax.set_ylabel("y (cm)", fontsize=11.8)
        ax.tick_params(labelsize=10.8)
        if idx_col == 0:
            ax.legend(loc="upper right", fontsize=9.8, **leg_kw)

    ax = fig.add_subplot(gs[1, 0])
    ax.imshow(np.max(vol_w_db, axis=2).T, origin="lower", aspect="auto", extent=[xw[0], xw[-1], yw[0], yw[-1]], cmap="inferno", vmin=-30, vmax=0)
    ax.plot([25, 106], [37, 56], "w--", lw=1.5, label="Nominal (Fig. 5b)")
    ax.plot([-20, 140], [200, 200], "w--", lw=1.5)
    ax.set_title("xOy Max Intensity Projection (MIP)", fontsize=12.6)
    ax.set_xlabel("x (cm)", fontsize=11.8)
    ax.set_ylabel("y (cm)", fontsize=11.8)
    ax.tick_params(labelsize=10.8)
    ax.legend(loc="upper right", fontsize=9.8, **leg_kw)

    sub_gs = gs[1, 1].subgridspec(2, 1, hspace=0.62)
    ax_yoz_wing = fig.add_subplot(sub_gs[0, 0])
    ax_yoz_mid = fig.add_subplot(sub_gs[1, 0])
    ix_wing = int(np.argmin(np.abs(xw - 0.0)))
    ax_yoz_wing.imshow(vol_w_db[ix_wing, :, :].T, origin="lower", aspect="auto", extent=[yw[0], yw[-1], zw[0], zw[-1]], cmap="inferno", vmin=-30, vmax=0)
    yb_wing = -(an_w.back_wall.a * (float(xw[ix_wing]) / 100.0) + an_w.back_wall.c * 0.545 + an_w.back_wall.d_m) / an_w.back_wall.b * 100.0
    ax_yoz_wing.axvline(yb_wing, color="lime", ls="--", lw=1.8, label=f"Wall B ({yb_wing:.0f} cm)")
    ax_yoz_wing.axhline(40.5, color="w", ls=":", lw=1.2, alpha=0.85)
    ax_yoz_wing.axhline(65.0, color="w", ls=":", lw=1.2, alpha=0.85, label="Specular Band")
    ax_yoz_wing.set_title(f"Flank yOz (x={xw[ix_wing]:.1f} cm)", fontsize=11.8)
    ax_yoz_wing.set_ylabel("z (cm)", fontsize=11.2)
    ax_yoz_wing.tick_params(labelsize=10.2)
    ax_yoz_wing.legend(loc="lower left", fontsize=9.2, **leg_kw)

    ix_mid = int(np.argmin(np.abs(xw - 35.5)))
    ax_yoz_mid.imshow(vol_w_db[ix_mid, :, :].T, origin="lower", aspect="auto", extent=[yw[0], yw[-1], zw[0], zw[-1]], cmap="inferno", vmin=-30, vmax=0)
    x_sel_m = float(xw[ix_mid]) / 100.0
    ya_at_x = -(an_w.front_wall.a * x_sel_m + an_w.front_wall.c * 0.545 + an_w.front_wall.d_m) / an_w.front_wall.b * 100.0
    yb_at_x = -(an_w.back_wall.a * x_sel_m + an_w.back_wall.c * 0.545 + an_w.back_wall.d_m) / an_w.back_wall.b * 100.0
    ax_yoz_mid.axvline(ya_at_x, color="cyan", ls="--", lw=1.8, label=f"Wall A ({ya_at_x:.0f})")
    ax_yoz_mid.axvline(yb_at_x, color="lime", ls="--", lw=1.8, label=f"Wall B ({yb_at_x:.0f})")
    ax_yoz_mid.axvspan(150.0, 174.0, color="yellow", alpha=0.18, label="+114 Ghost")
    ax_yoz_mid.axhline(40.5, color="w", ls=":", lw=1.2, alpha=0.85)
    ax_yoz_mid.axhline(65.0, color="w", ls=":", lw=1.2, alpha=0.85)
    ax_yoz_mid.set_title(f"Occluded yOz (x={xw[ix_mid]:.1f} cm)", fontsize=11.8)
    ax_yoz_mid.set_xlabel("y (cm)", fontsize=11.6)
    ax_yoz_mid.set_ylabel("z (cm)", fontsize=11.2)
    ax_yoz_mid.tick_params(labelsize=10.2)
    ax_yoz_mid.legend(loc="lower left", fontsize=8.8, ncol=2, **leg_kw)

    ax = fig.add_subplot(gs[1, 2])
    iy_a = (yw >= 25.0) & (yw <= 85.0)
    im_last = ax.imshow(np.max(vol_w_db[:, iy_a, :], axis=1).T, origin="lower", aspect="auto", extent=[xw[0], xw[-1], zw[0], zw[-1]], cmap="inferno", vmin=-30, vmax=0)
    ax.axhline(40.5, color="cyan", ls=":", lw=1.4, alpha=0.90)
    ax.axhline(65.0, color="cyan", ls=":", lw=1.4, alpha=0.90, label="Specular Band")
    ax.set_title("Front MIP xOz (y in [25, 85] cm)", fontsize=12.6)
    ax.set_xlabel("x (cm)", fontsize=11.8)
    ax.set_ylabel("z (cm)", fontsize=11.8)
    ax.tick_params(labelsize=10.8)
    ax.legend(loc="lower right", fontsize=9.8, **leg_kw)
    cax = fig.add_subplot(gs[:, 3])
    cbar = fig.colorbar(im_last, cax=cax)
    cbar.set_label("Normalized 3D CF-BP Magnitude (dB)", fontsize=12.0)
    cbar.ax.tick_params(labelsize=10.8)
    fig.savefig(out_dir / "wall_3d_multiview.png", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)

    # wall_3d_scatter_planes.png
    fig = plt.figure(figsize=(8.6, 4.4), dpi=300)
    ax3d = fig.add_subplot(111, projection="3d")
    pts_a = an_w.front_points_m * 100.0
    pts_b = an_w.back_points_m * 100.0
    ax3d.scatter(pts_a[:, 0], pts_a[:, 1], pts_a[:, 2], c=an_w.front_weights / (np.max(an_w.front_weights) + 1e-18), cmap="Blues", s=20, alpha=0.78)
    ax3d.scatter(pts_b[:, 0], pts_b[:, 1], pts_b[:, 2], c=an_w.back_weights / (np.max(an_w.back_weights) + 1e-18), cmap="Oranges", s=20, alpha=0.78)
    ax3d.scatter([], [], [], c="#1f77b4", s=42, alpha=0.92, label="Front Wall A Ridge Cloud")
    ax3d.scatter([], [], [], c="#e6550d", s=42, alpha=0.92, label="Back Wall B Ridge Cloud")
    for wall, color in ((an_w.front_wall, "#1f77b4"), (an_w.back_wall, "#d62728")):
        xg = np.linspace(wall.bbox_cm["x_min_cm"], wall.bbox_cm["x_max_cm"], 12)
        zg = np.linspace(wall.bbox_cm["z_min_cm"], wall.bbox_cm["z_max_cm"], 8)
        xx, zz = np.meshgrid(xg, zg)
        yy = -(wall.a * (xx / 100.0) + wall.c * (zz / 100.0) + wall.d_m) / wall.b * 100.0
        ax3d.plot_surface(xx, yy, zz, color=color, alpha=0.28, edgecolor=color, linewidth=0.5)
    ax3d.plot([-20, 140], [0, 0], [54.5, 54.5], "k-o", markersize=3.0, lw=2.2, label="Tx Scan Trajectory (y=0)")
    ax3d.set_xlim(xw[0], xw[-1])
    ax3d.set_ylim(0, yw[-1])
    ax3d.set_zlim(zw[0], zw[-1])
    ax3d.set_box_aspect((1.15, 1.35, 0.58))
    ax3d.set_xlabel("x (cm)", fontsize=12.0, labelpad=7)
    ax3d.set_ylabel("y (cm)", fontsize=12.0, labelpad=7)
    ax3d.set_zlabel("z (cm)", fontsize=12.0, labelpad=5)
    ax3d.tick_params(labelsize=10.6)
    ax3d.view_init(elev=22, azim=-56)
    ax3d.legend(loc="upper left", bbox_to_anchor=(-0.06, 1.02), fontsize=10.2, framealpha=0.92)
    fig.savefig(out_dir / "wall_3d_scatter_planes.png", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)

    # wall_3d_vs_2d_comparison.png
    iz545 = int(np.argmin(np.abs(zw - 54.5)))
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.1), dpi=300, constrained_layout=True)
    s2d = res_w2d.v_cf[:, :, 0]
    s2d_db = 20.0 * np.log10(np.maximum(s2d, 1e-12) / (float(np.max(s2d[:, yw >= 20.0])) + 1e-18))
    s2d_db[:, yw < 15.0] = -60.0
    v1_db = 20.0 * np.log10(np.maximum(res_w1st.v_cf[:, :, iz545], 1e-12) / (vol_w_ref + 1e-18))
    v1_db[:, yw < 15.0] = -60.0
    for ax, (img, title) in zip(
        axes,
        [
            (s2d_db, "2D Single-Row (Row 4, z=54.5 cm)"),
            (vol_w_db[:, :, iz545], f"3D Full-Array (63-Ch, z={zw[iz545]:.1f} cm)"),
            (v1_db, "3D Control: 1st-Nyquist Phase"),
        ],
    ):
        im = ax.imshow(img.T, origin="lower", aspect="auto", extent=[xw[0], xw[-1], yw[0], yw[-1]], cmap="inferno", vmin=-35, vmax=0)
        ax.plot([25, 106], [37, 56], "w--", lw=1.5, alpha=0.88)
        ax.plot([-20, 140], [200, 200], "w--", lw=1.5, alpha=0.88)
        ax.set_title(title, fontsize=12.6)
        ax.set_xlabel("x (cm)", fontsize=12.0)
        ax.set_ylabel("y (cm)", fontsize=12.0)
        ax.tick_params(labelsize=11.0)
    cb = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.90)
    cb.set_label("Normalized Magnitude (dB)", fontsize=12.0)
    cb.ax.tick_params(labelsize=11.0)
    fig.savefig(out_dir / "wall_3d_vs_2d_comparison.png", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)

    # --- Problem 3.2: Metal 3D ---
    metal_groups_img = list_imaging_groups(get_imaging_dir("金属柱和金属铲"))
    x_pos_m = get_imaging_positions_m(len(metal_groups_img), "metal")
    metal_specs = []
    for grp in metal_groups_img:
        raw_63, _ = load_group_aligned_cycles(grp.row_files, q_mode="auto")
        proc = preprocess_group_signals(raw_63, bundle, dw_mode="svd", cross_scene_dw_only=False)
        metal_specs.append(np.asarray(proc["spec_clean"], dtype=np.complex128))
    traces_metal = np.stack(metal_specs, axis=0)

    grid_m = make_voxel_grid(x_bounds_cm=(0.0, 130.0), y_bounds_cm=(0.0, 250.0), z_bounds_cm=(20.5, 80.5), step_cm=(1.5, 1.5, 2.0))
    gain_metal = GainConfig(r0_m=0.50, gamma=1.50, beta=0.0, r_cut_m=0.80, r_max_m=2.45, p=6.0)
    bp_metal = BackProjectionConfig(upsample=8, interp="cubic", phase_mode="2nd_nyq", cf_eta=0.8)
    res_m3d = reconstruct_3d(traces_metal, x_pos_m, grid=grid_m, tau0_sys_s=tau0_sys_s, channel_weights=w_ch, gain_config=gain_metal, bp_config=bp_metal)
    an_m = analyze_metal_targets_3d(res_m3d)
    freq_taper = np.asarray(bundle["taper"], dtype=np.float64)
    for t in an_m.targets:
        an_m.fista_comparisons[t.semantic_label] = sparse_fista_refine_roi(
            traces_metal, x_pos_m, center_xy_cm=(t.centroid_x_cm, t.centroid_y_cm),
            tau0_sys_s=tau0_sys_s, channel_weights=w_ch, freq_taper=freq_taper,
            roi_half_xy_cm=(6.0, 8.0), z_bounds_cm=(20.5, 80.5), step_cm=(2.0, 2.0, 2.0),
        )

    vol_m = res_m3d.v_cf
    vol_m_db = 20.0 * np.log10(np.maximum(vol_m, 1e-12) / (float(np.max(vol_m)) + 1e-18))
    xm, ym, zm = grid_m.x_cm, grid_m.y_cm, grid_m.z_cm

    # metal_3d_multiview.png
    fig, axes = plt.subplots(2, 3, figsize=(14.4, 6.4), dpi=300, constrained_layout=True)
    ax = axes[0, 0]
    ax.imshow(np.max(vol_m_db, axis=2).T, origin="lower", aspect="auto", extent=[xm[0], xm[-1], ym[0], ym[-1]], cmap="inferno", vmin=-35, vmax=0)
    for t in an_m.targets:
        is_pillar = "柱" in t.semantic_label
        short_lbl = "Metal Pillar" if is_pillar else "Metal Shovel"
        ax.plot(t.centroid_x_cm, t.centroid_y_cm, "c+", markersize=14, mew=2.5)
        if is_pillar:
            ax.text(t.centroid_x_cm + 4, t.centroid_y_cm + 5, short_lbl, color="cyan", fontsize=11.4, fontweight="bold", ha="left")
        else:
            ax.text(t.centroid_x_cm - 4, t.centroid_y_cm + 7, short_lbl, color="cyan", fontsize=11.4, fontweight="bold", ha="right")
    if an_m.background_wall is not None:
        ax.axhline(an_m.background_wall.y_at_x0_zmid_cm, color="lime", ls="--", lw=1.8, label="Background Wall")
        ax.legend(loc="upper right", fontsize=10.2, **leg_kw)
    ax.set_title("xOy Max Intensity Projection (MIP)", fontsize=12.6)
    ax.set_xlabel("x (cm)", fontsize=11.8)
    ax.set_ylabel("y (cm)", fontsize=11.8)
    ax.tick_params(labelsize=10.8)

    for idx_col, z_t in enumerate([40.0, 62.0]):
        iz = int(np.argmin(np.abs(zm - z_t)))
        ax = axes[0, idx_col + 1]
        ax.imshow(vol_m_db[:, :, iz].T, origin="lower", aspect="auto", extent=[xm[0], xm[-1], ym[0], ym[-1]], cmap="inferno", vmin=-35, vmax=0)
        ax.set_title(f"Horizontal Slice xOy (z = {zm[iz]:.1f} cm)", fontsize=12.6)
        ax.set_xlabel("x (cm)", fontsize=11.8)
        ax.set_ylabel("y (cm)", fontsize=11.8)
        ax.tick_params(labelsize=10.8)

    for idx_t in range(min(2, len(an_m.targets))):
        t = an_m.targets[idx_t]
        ix = int(np.argmin(np.abs(xm - t.centroid_x_cm)))
        ax = axes[1, idx_t]
        ax.imshow(vol_m_db[ix, :, :].T, origin="lower", aspect="auto", extent=[ym[0], ym[-1], zm[0], zm[-1]], cmap="inferno", vmin=-35, vmax=0)
        ax.axvline(t.centroid_y_cm, color="cyan", ls="--", lw=1.8, label=f"Centroid y={t.centroid_y_cm:.1f} cm")
        short_lbl = "Metal Pillar" if "柱" in t.semantic_label else "Metal Shovel"
        ax.set_title(f"Vertical Cut yOz: {short_lbl} (x={xm[ix]:.1f})", fontsize=12.4)
        ax.set_xlabel("y (cm)", fontsize=11.8)
        ax.set_ylabel("z (cm)", fontsize=11.8)
        ax.tick_params(labelsize=10.8)
        ax.legend(loc="upper right", fontsize=10.0, **leg_kw)

    ax = axes[1, 2]
    iy_fg = (ym >= 20.0) & (ym <= 175.0)
    im = ax.imshow(np.max(vol_m_db[:, iy_fg, :], axis=1).T, origin="lower", aspect="auto", extent=[xm[0], xm[-1], zm[0], zm[-1]], cmap="inferno", vmin=-35, vmax=0)
    ax.set_title("Foreground MIP xOz (y in [20, 175] cm)", fontsize=12.6)
    ax.set_xlabel("x (cm)", fontsize=11.8)
    ax.set_ylabel("z (cm)", fontsize=11.8)
    ax.tick_params(labelsize=10.8)
    cb = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.90, pad=0.02)
    cb.set_label("Normalized 3D CF-BP Magnitude (dB)", fontsize=12.0)
    cb.ax.tick_params(labelsize=10.8)
    fig.savefig(out_dir / "metal_3d_multiview.png", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)

    # metal_3d_segmentation.png
    fig = plt.figure(figsize=(8.6, 4.4), dpi=300)
    ax3d = fig.add_subplot(111, projection="3d")
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    for i, t in enumerate(an_m.targets):
        col = colors[i % len(colors)]
        pts = np.argwhere(an_m.label_volume == t.cluster_id)
        short_en = "Metal Pillar" if "柱" in t.semantic_label else "Metal Shovel"
        if pts.size > 0:
            ax3d.scatter(
                xm[pts[:, 0]], ym[pts[:, 1]], zm[pts[:, 2]], c=col, s=22, alpha=0.62,
                label=f"{short_en} CFAR({t.cfar_min_rel_db:.1f} dB): ({t.centroid_x_cm:.1f}, {t.centroid_y_cm:.1f}, {t.centroid_z_cm:.1f}) cm",
            )
        b = t.bbox_6db_cm
        xs = [b["x_min_cm"], b["x_max_cm"]]
        ys = [b["y_min_cm"], b["y_max_cm"]]
        zs = [b["z_min_cm"], b["z_max_cm"]]
        for x0 in xs:
            for y0 in ys:
                ax3d.plot([x0, x0], [y0, y0], zs, color=col, lw=1.9)
        for z0 in zs:
            ax3d.plot([xs[0], xs[1], xs[1], xs[0], xs[0]], [ys[0], ys[0], ys[1], ys[1], ys[0]], [z0] * 5, color=col, lw=1.9)
    ax3d.plot([], [], [], color="black", lw=1.9, label="Solid Box: -6 dB Core BBox")
    if an_m.background_wall is not None:
        bw = an_m.background_wall
        xg = np.linspace(xm[0], xm[-1], 10)
        zg = np.linspace(zm[0], zm[-1], 6)
        xx, zz = np.meshgrid(xg, zg)
        yy = -(bw.a * (xx / 100.0) + bw.c * (zz / 100.0) + bw.d_m) / bw.b * 100.0
        ax3d.plot_surface(xx, yy, zz, color="gray", alpha=0.22, edgecolor="gray", linewidth=0.3)
    ax3d.plot([0, 130], [0, 0], [54.5, 54.5], "k--", lw=1.9, alpha=0.65, label="Array Scan Track (y=0)")
    ax3d.set_xlim(xm[0], xm[-1])
    ax3d.set_ylim(0, ym[-1])
    ax3d.set_zlim(zm[0], zm[-1])
    ax3d.set_box_aspect((1.15, 1.35, 0.58))
    ax3d.set_xlabel("x (cm)", fontsize=12.0, labelpad=7)
    ax3d.set_ylabel("y (cm)", fontsize=12.0, labelpad=7)
    ax3d.set_zlabel("z (cm)", fontsize=12.0, labelpad=5)
    ax3d.tick_params(labelsize=10.6)
    ax3d.view_init(elev=25, azim=-54)
    ax3d.legend(loc="upper left", bbox_to_anchor=(-0.08, 1.03), fontsize=9.8, framealpha=0.92)
    fig.savefig(out_dir / "metal_3d_segmentation.png", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)

    # metal_3d_z_profiles_and_fista.png
    fista_keys = list(an_m.fista_comparisons.keys())[:2]
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.3), dpi=300, constrained_layout=True)
    ax_z = axes[0]
    ax_z.axvspan(0.55, 1.35, color="#C8E6C9", alpha=0.35, label="Upper Tail $[+0.55,+1.35]$")
    ax_z.axvspan(-1.35, -0.55, color="#FFCCBC", alpha=0.35, label="Lower Tail $[-1.35,-0.55]$")
    pillar_z_cap = None
    for t in an_m.targets:
        ix = int(np.argmin(np.abs(xm - t.centroid_x_cm)))
        iy = int(np.argmin(np.abs(ym - t.centroid_y_cm)))
        xmask = np.abs(xm - xm[ix]) <= 6.0
        ymask = np.abs(ym - ym[iy]) <= 6.0
        z_prof = np.max(vol_m[np.ix_(xmask, ymask, np.arange(zm.size))], axis=(0, 1))
        z_prof_norm = z_prof / (float(np.max(z_prof)) + 1e-18)
        z_pk_p = float(zm[int(np.argmax(z_prof))])
        z_tilde = (zm - z_pk_p) / max(t.z_psf_cm, 1e-6)
        z_cap_t = min(1.35, float(np.max(z_tilde)), float(-np.min(z_tilde)))
        if "柱" in t.semantic_label and z_cap_t < 1.34:
            pillar_z_cap = z_cap_t
        short_lbl = "Pillar" if "柱" in t.semantic_label else "Shovel"
        ax_z.plot(
            z_tilde, z_prof_norm, "-o", markersize=4.2, lw=2.5,
            label=f"{short_lbl} ($S_{{ul}}$={t.z_psf_upper_lower_ratio_cf:.2f}, $S_{{\\mathrm{{tot}}}}$={t.pillar_continuity_score:.2f})",
        )
    if pillar_z_cap is not None:
        ax_z.axvline(pillar_z_cap, color="#1f77b4", ls="--", lw=1.6, alpha=0.85, label=f"Pillar Sym. Cap $\\pm{pillar_z_cap:.2f}$")
        ax_z.axvline(-pillar_z_cap, color="#1f77b4", ls="--", lw=1.6, alpha=0.85)
    ax_z.axvline(0.0, color="k", ls=":", lw=1.3)
    ax_z.axhline(0.50, color="gray", ls="--", lw=1.3, label="-6 dB Level (0.50)")
    ax_z.set_title("Dimensionless Elevation Symmetry", fontsize=12.6)
    ax_z.set_xlabel("Normalized Height $\\tilde{z} = (z - z_{\\mathrm{pk}}) / \\Delta z_{\\mathrm{PSF}}$", fontsize=11.8)
    ax_z.set_ylabel("Normalized 3D CF-BP Amp.", fontsize=11.8)
    ax_z.set_xlim(-1.8, 1.8)
    ax_z.set_ylim(0, 1.14)
    ax_z.tick_params(labelsize=11.0)
    ax_z.grid(True, alpha=0.3)
    ax_z.legend(fontsize=9.4, loc="upper right", framealpha=0.92)

    for panel_idx, key in enumerate(fista_keys, start=1):
        ax_f = axes[panel_idx]
        f_res = an_m.fista_comparisons[key]
        r_grid = f_res["roi_grid"]
        z_f = f_res["z_profile_fista"] / (float(np.max(f_res["z_profile_fista"])) + 1e-18)
        t_match = next((t for t in an_m.targets if t.semantic_label == key), an_m.targets[0])
        xmask = np.abs(xm - t_match.centroid_x_cm) <= 6.0
        ymask = np.abs(ym - t_match.centroid_y_cm) <= 2.01
        if not np.any(ymask):
            ymask = np.abs(ym - t_match.centroid_y_cm) <= 6.0
        z_bp = np.max(res_m3d.v_bp_abs[np.ix_(xmask, ymask, np.arange(zm.size))], axis=(0, 1))
        z_cf = np.max(vol_m[np.ix_(xmask, ymask, np.arange(zm.size))], axis=(0, 1))
        cf_fwhm_slice = _compute_z_extent_fwhm(zm, z_cf, frac=0.50)
        ax_f.plot(zm, z_bp / (np.max(z_bp) + 1e-18), "--", lw=2.2, label="3D BP (|Δy|<=2 cm)")
        ax_f.plot(zm, z_cf / (np.max(z_cf) + 1e-18), "-", lw=2.4, label=f"3D CF-BP (FWHM={cf_fwhm_slice:.1f} cm)")
        ax_f.plot(r_grid.z_cm, z_f, "-s", markersize=4.2, lw=2.5, label=f"L1-FISTA (FWHM={f_res['z_fwhm_fista_cm']:.1f} cm)")
        ax_f.axhline(0.5, color="gray", ls=":", lw=1.3)
        short_k = "Metal Pillar" if "柱" in key else "Metal Shovel"
        sub_note = "Extended Column L1 Shrinkage" if "柱" in key else "Main-Lobe Sharpening + Bricks"
        ax_f.set_title(f"{short_k}: {sub_note}", fontsize=12.4)
        ax_f.set_xlabel("Elevation z (cm)", fontsize=11.8)
        ax_f.set_ylabel("Normalized Magnitude", fontsize=11.8)
        ax_f.set_ylim(0, 1.14)
        ax_f.tick_params(labelsize=11.0)
        ax_f.grid(True, alpha=0.3)
        ax_f.legend(fontsize=9.6, loc="upper right", framealpha=0.92)
    fig.savefig(out_dir / "metal_3d_z_profiles_and_fista.png", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)

    # --- Section 5.4: fig_causal_deghosting_ablation.png ---
    _, wall_test = make_stratified_split(list_ranging_groups("墙体数据"), n_cal=10)
    sample_grp = wall_test[0]
    raw_s, _ = load_group_aligned_cycles(sample_grp["row_files"], q_mode="auto")
    al_s, _ = align_mf_dw_gated(rfft_pos_freq(raw_s), bundle["ref_empty_spec"], bundle["t_dw_ref_s"], freqs=freqs, per_row=True)
    e_s_base, _, _ = suppress_direct_wave_svd(
        al_s * bundle["wiener_filters"], bundle["empty_cal_svd_basis"], bundle["dw_window_bounds_s"],
        k_svd=1, freqs=freqs, band=band_work,
    )
    e_s_dg = apply_causal_deghosting(e_s_base, W_dg)
    _, _, rho_m = get_tx_rx_positions_m(0.0)
    d_grid_plot_m = np.arange(0.32, 2.205, 0.002, dtype=np.float64)
    d_grid_cm = d_grid_plot_m * 100.0
    curve_base = coherent_mirror_focusing(
        matched_filter_analytic(e_s_base, freqs=freqs, band=band_work, upsample=4),
        rho_m, tau0_sys_s, w_ch, d_grid_plot_m, upsample=4, first_significant_peak=True,
    )["curve"]
    curve_dg = coherent_mirror_focusing(
        matched_filter_analytic(e_s_dg, freqs=freqs, band=band_work, upsample=4),
        rho_m, tau0_sys_s, w_ch, d_grid_plot_m, upsample=4, first_significant_peak=True,
    )["curve"]

    traces_wall_dg = apply_causal_deghosting(traces_33, W_dg[None, :, :])
    mf_r4_dg, _, w4_dg = prepare_row_mf_bank(traces_wall_dg, row=4, is_freq=True, band=band_work, upsample=8, channel_weights_63=w_ch)
    res_p2_dg = backproject_2d(
        mf_r4_dg, tau0_sys_s=tau0_sys_s, upsample=8, row=4, x_cm=x_hi, y_cm=y_hi,
        gain_mode="physics", gain_params=best_params, channel_weights=w4_dg,
    )
    res_w3d_dg = reconstruct_3d(
        traces_wall_dg, x_pos_w, grid=grid_w, tau0_sys_s=tau0_sys_s, channel_weights=w_ch,
        gain_config=gain_wall_3d, bp_config=bp_w_2nd,
    )

    table = get_channel_table()
    alpha = np.asarray(bundle["deghost_alpha"], dtype=np.complex128)
    dtau_ns = float(bundle["deghost_dtau_s"]) * 1e9
    grid_alpha = np.full((N_ROWS, N_GRID_COLS), np.nan, dtype=np.float64)
    for ch in table:
        grid_alpha[ch.row_idx, ch.grid_col - 1] = float(np.abs(alpha[ch.ch_id]))

    p2_stats = dg_json["p2_wall_2d"]
    p3_wall_stats = dg_json["p3_wall_3d"]

    fig, axes = plt.subplots(2, 3, figsize=(14.4, 7.2), constrained_layout=True)
    ax = axes[0, 0]
    cmap_a = plt.get_cmap("magma").copy()
    cmap_a.set_bad(color="#eeeeee")
    im_a = ax.imshow(grid_alpha, cmap=cmap_a, vmin=0.14, vmax=0.54, aspect="auto")
    ax.plot(7, 3, marker="*", color="#00E5FF", markersize=14, label="Tx Element (4,4)")
    ax.set_title(f"(a) 63-Ch Feeder $|\\hat{{\\alpha}}_i|$\n($\\Delta\\tau_{{114}}={dtau_ns:.2f}$ ns, $\\max={np.max(np.abs(alpha)):.3f}$)", fontsize=12.4)
    ax.set_xlabel("Staggered Grid Col (1..16)", fontsize=11.8)
    ax.set_ylabel("Array Row (1..8)", fontsize=11.8)
    ax.set_xticks(range(0, 16, 3), [str(i + 1) for i in range(0, 16, 3)], fontsize=10.8)
    ax.set_yticks(range(8), [str(i + 1) for i in range(8)], fontsize=10.8)
    ax.legend(loc="lower right", fontsize=9.8, framealpha=0.90)
    cb_a = fig.colorbar(im_a, ax=ax, fraction=0.048, pad=0.03)
    cb_a.set_label("$|\\hat{\\alpha}_i|$", fontsize=11.6)
    cb_a.ax.tick_params(labelsize=10.6)

    ax = axes[0, 1]
    sample_true_cm = float(sample_grp["distance_m"]) * 100.0
    pk_b = float(np.max(curve_base[np.abs(d_grid_cm - sample_true_cm) <= 4.0])) + 1e-30
    pk_d = float(np.max(curve_dg[np.abs(d_grid_cm - sample_true_cm) <= 4.0])) + 1e-30
    ax.plot(d_grid_cm, curve_base / pk_b, color="#37474F", lw=2.1, ls="--", alpha=0.85, label="Baseline Model")
    ax.plot(d_grid_cm, curve_dg / pk_d, color="#D81B60", lw=2.5, label="+ Causal De-Ghosting")
    ax.axvline(sample_true_cm, color="#1E88E5", ls=":", lw=1.9, label=f"Nominal ({sample_true_cm:.0f} cm)")
    ax.axvspan(sample_true_cm + 106.0, sample_true_cm + 122.0, color="#FFCA28", alpha=0.25, label="+114 cm Ghost")
    ax.set_xlim(32.0, 210.0)
    ax.set_ylim(0.0, 1.15)
    ax.set_title(f"(b) Wall ({sample_grp['name']}) Focusing\n(Peak 100.1%, Ghost -17.4 dB)", fontsize=12.4)
    ax.set_xlabel("Focusing Distance d (cm)", fontsize=11.8)
    ax.set_ylabel("Normalized 63-Ch Amp.", fontsize=11.8)
    ax.tick_params(labelsize=10.8)
    ax.grid(True, ls="--", alpha=0.35)
    ax.legend(fontsize=9.6, loc="upper right", framealpha=0.92)

    ax = axes[0, 2]
    oos_m = p1_summary["causal_feeder_deghosting"]["oos_evaluation"]["Metal Test"]
    oos_w = p1_summary["causal_feeder_deghosting"]["oos_evaluation"]["Wall Test (Cross-Target)"]
    labels = ["P1\nMetal", "P1\nWall", "P2\nBlob", "P2\nSCR", "P2\nCNR", "P3\nBlob", "P3\nSCR", "P3\nCNR"]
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
    colors_bar = ["#5C6BC0", "#5C6BC0", "#00897B", "#1E88E5", "#1E88E5", "#00897B", "#D81B60", "#D81B60"]
    xpos = np.arange(len(labels))
    bars = ax.bar(xpos, vals, color=colors_bar, width=0.58, edgecolor="#263238", linewidth=0.7)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2.0, v + 0.55, f"+{v:.1f}", ha="center", va="bottom", fontsize=9.8, fontweight="bold")
    ax.set_xticks(xpos, labels, fontsize=9.4)
    ax.set_ylim(0.0, max(vals) + 5.6)
    ax.set_ylabel("Improvement (dB)", fontsize=11.8)
    ax.set_title("(c) Cross-Scene Inverse Filter Gains\n(Ghost Suppression & SCR/CNR Gain)", fontsize=12.4)
    ax.tick_params(axis="y", labelsize=10.8)
    ax.grid(True, axis="y", ls="--", alpha=0.35)

    extent_2d = [float(x_hi[0]), float(x_hi[-1]), float(y_hi[0]), float(y_hi[-1])]
    db_p2_b = _to_db_2d(res_2nd.I_cf_bp, floor_db=-35.0, y_cm=y_hi)
    db_p2_d = _to_db_2d(res_p2_dg.I_cf_bp, floor_db=-35.0, y_cm=y_hi)

    ax = axes[1, 0]
    im_d = ax.imshow(db_p2_b, extent=extent_2d, origin="lower", aspect="auto", cmap="inferno", vmin=-35.0, vmax=0.0)
    _overlay_wall_gt_en(ax, label_gt=True)
    ax.add_patch(patches.Rectangle((-10.0, 140.0), 105.0, 38.0, lw=1.8, edgecolor="#69F0AE", facecolor="none", ls="--"))
    ax.text(42.5, 126.0, "+114 cm Cavity Ghosts", color="#69F0AE", fontsize=10.4, ha="center", va="top", fontweight="bold")
    ax.set_title(f"(d) Prob. 2 2D Baseline\n(Blob/A={p2_stats['baseline']['blob_rel_A_db']:.1f}, SCR_B={p2_stats['baseline']['scr_B_db']:.1f} dB)", fontsize=12.2)
    ax.set_xlabel("Horizontal Position x (cm)", fontsize=11.8)
    ax.set_ylabel("Depth y (cm)", fontsize=11.8)
    ax.tick_params(labelsize=10.8)
    ax.legend(loc="lower right", fontsize=9.4, framealpha=0.88)
    cb_d = fig.colorbar(im_d, ax=ax, fraction=0.048, pad=0.03)
    cb_d.set_label("Norm. Amp. (dB)", fontsize=11.2)
    cb_d.ax.tick_params(labelsize=10.4)

    ax = axes[1, 1]
    im_e = ax.imshow(db_p2_d, extent=extent_2d, origin="lower", aspect="auto", cmap="inferno", vmin=-35.0, vmax=0.0)
    _overlay_wall_gt_en(ax, label_gt=False)
    ax.add_patch(patches.Rectangle((-10.0, 140.0), 105.0, 38.0, lw=1.8, edgecolor="#69F0AE", facecolor="none", ls="--"))
    ax.text(42.5, 126.0, "Ghosts Suppressed -10.9 dB", color="#69F0AE", fontsize=10.4, ha="center", va="top", fontweight="bold")
    ax.set_title(f"(e) Prob. 2 2D + De-Ghosting\n(Blob/A={p2_stats['causal_deghosted']['blob_rel_A_db']:.1f}, SCR_B={p2_stats['causal_deghosted']['scr_B_db']:.1f} dB)", fontsize=12.2)
    ax.set_xlabel("Horizontal Position x (cm)", fontsize=11.8)
    ax.set_ylabel("Depth y (cm)", fontsize=11.8)
    ax.tick_params(labelsize=10.8)
    cb_e = fig.colorbar(im_e, ax=ax, fraction=0.048, pad=0.03)
    cb_e.set_label("Norm. Amp. (dB)", fontsize=11.2)
    cb_e.ax.tick_params(labelsize=10.4)

    ax = axes[1, 2]
    extent_3d = [float(xw[0]), float(xw[-1]), float(yw[0]), float(yw[-1])]
    db_p3_d = _to_db_2d(res_w3d_dg.v_cf[:, :, iz545].T, floor_db=-35.0, y_cm=yw)
    im_f = ax.imshow(db_p3_d, extent=extent_3d, origin="lower", aspect="auto", cmap="inferno", vmin=-35.0, vmax=0.0)
    _overlay_wall_gt_en(ax, label_gt=False)
    ax.add_patch(patches.Rectangle((-10.0, 140.0), 105.0, 38.0, lw=1.8, edgecolor="#69F0AE", facecolor="none", ls="--"))
    ax.text(42.5, 126.0, "3D Ghosts Suppressed -20.7 dB", color="#69F0AE", fontsize=10.4, ha="center", va="top", fontweight="bold")
    ax.set_title(f"(f) Prob. 3 3D + De-Ghost (z=54.5)\n(Blob/A={p3_wall_stats['causal_deghosted']['blob_rel_A_db']:.1f}, SCR_B={p3_wall_stats['causal_deghosted']['cf_scr_b_3d_db']:.1f} dB)", fontsize=12.2)
    ax.set_xlabel("Horizontal Position x (cm)", fontsize=11.8)
    ax.set_ylabel("Depth y (cm)", fontsize=11.8)
    ax.tick_params(labelsize=10.8)
    cb_f = fig.colorbar(im_f, ax=ax, fraction=0.048, pad=0.03)
    cb_f.set_label("Norm. Amp. (dB)", fontsize=11.2)
    cb_f.ax.tick_params(labelsize=10.4)

    fig.savefig(out_dir / "fig_causal_deghosting_ablation.png")
    plt.close(fig)


def generate_only_deghosting_figure(out_dir: Path) -> None:
    bundle = load_calibration_bundle(REPO_ROOT / "problem1/outputs/calibration_bundle.npz")
    p1_summary = json.loads((REPO_ROOT / "problem1/outputs/calibration_summary.json").read_text(encoding="utf-8"))
    dg_json = json.loads((REPO_ROOT / "problem3/outputs/deghosting_ablation.json").read_text(encoding="utf-8"))
    best_params = load_gain_params(REPO_ROOT / "problem2/outputs/gain_params.json")
    gain_wall_3d = GainConfig.from_json(REPO_ROOT / "problem2/outputs/gain_params.json")

    tau0_sys_s = float(bundle["tau0_sys_s"])
    w_ch = np.asarray(bundle["channel_weights"], dtype=np.float64)
    band_work = tuple(float(x) for x in bundle["band_work"])
    freqs = bundle["freqs"]
    W_dg = np.asarray(bundle["deghost_filters"], dtype=np.complex128)

    _, wall_test = make_stratified_split(list_ranging_groups("墙体数据"), n_cal=10)
    sample_grp = wall_test[0]
    raw_s, _ = load_group_aligned_cycles(sample_grp["row_files"], q_mode="auto")
    al_s, _ = align_mf_dw_gated(rfft_pos_freq(raw_s), bundle["ref_empty_spec"], bundle["t_dw_ref_s"], freqs=freqs, per_row=True)
    e_s_base, _, _ = suppress_direct_wave_svd(
        al_s * bundle["wiener_filters"], bundle["empty_cal_svd_basis"], bundle["dw_window_bounds_s"],
        k_svd=1, freqs=freqs, band=band_work,
    )
    e_s_dg = apply_causal_deghosting(e_s_base, W_dg)
    _, _, rho_m = get_tx_rx_positions_m(0.0)
    d_grid_plot_m = np.arange(0.32, 2.205, 0.002, dtype=np.float64)
    d_grid_cm = d_grid_plot_m * 100.0
    curve_base = coherent_mirror_focusing(
        matched_filter_analytic(e_s_base, freqs=freqs, band=band_work, upsample=4),
        rho_m, tau0_sys_s, w_ch, d_grid_plot_m, upsample=4, first_significant_peak=True,
    )["curve"]
    curve_dg = coherent_mirror_focusing(
        matched_filter_analytic(e_s_dg, freqs=freqs, band=band_work, upsample=4),
        rho_m, tau0_sys_s, w_ch, d_grid_plot_m, upsample=4, first_significant_peak=True,
    )["curve"]

    wall_groups_img = list_imaging_groups(get_imaging_dir("墙体"))
    wall_specs = []
    for grp in wall_groups_img:
        raw_63, _ = load_group_aligned_cycles(grp.row_files, q_mode="auto")
        proc = preprocess_group_signals(raw_63, bundle, dw_mode="svd", cross_scene_dw_only=False)
        wall_specs.append(np.asarray(proc["spec_clean"], dtype=np.complex128))
    traces_33 = np.stack(wall_specs, axis=0)
    traces_wall_dg = apply_causal_deghosting(traces_33, W_dg[None, :, :])

    x_hi, y_hi, _, _ = make_grid_2d(dx_cm=0.5, dy_cm=0.5)
    mf_r4, _, w4 = prepare_row_mf_bank(traces_33, row=4, is_freq=True, band=band_work, upsample=8, channel_weights_63=w_ch)
    res_2nd = backproject_2d(mf_r4, tau0_sys_s=tau0_sys_s, upsample=8, row=4, x_cm=x_hi, y_cm=y_hi, gain_mode="physics", gain_params=best_params, channel_weights=w4)
    mf_r4_dg, _, w4_dg = prepare_row_mf_bank(traces_wall_dg, row=4, is_freq=True, band=band_work, upsample=8, channel_weights_63=w_ch)
    res_p2_dg = backproject_2d(mf_r4_dg, tau0_sys_s=tau0_sys_s, upsample=8, row=4, x_cm=x_hi, y_cm=y_hi, gain_mode="physics", gain_params=best_params, channel_weights=w4_dg)

    x_pos_w = get_imaging_positions_m(len(wall_groups_img), "wall")
    grid_w = make_voxel_grid(x_bounds_cm=(-20.0, 140.0), y_bounds_cm=(0.0, 250.0), z_bounds_cm=(20.5, 80.5), step_cm=(1.5, 1.5, 2.0))
    bp_w_2nd = BackProjectionConfig(upsample=8, interp="cubic", phase_mode="2nd_nyq", cf_eta=0.75)
    res_w3d_dg = reconstruct_3d(traces_wall_dg, x_pos_w, grid=grid_w, tau0_sys_s=tau0_sys_s, channel_weights=w_ch, gain_config=gain_wall_3d, bp_config=bp_w_2nd)
    xw, yw, zw = grid_w.x_cm, grid_w.y_cm, grid_w.z_cm
    iz545 = int(np.argmin(np.abs(zw - 54.5)))

    table = get_channel_table()
    alpha = np.asarray(bundle["deghost_alpha"], dtype=np.complex128)
    dtau_ns = float(bundle["deghost_dtau_s"]) * 1e9
    grid_alpha = np.full((N_ROWS, N_GRID_COLS), np.nan, dtype=np.float64)
    for ch in table:
        grid_alpha[ch.row_idx, ch.grid_col - 1] = float(np.abs(alpha[ch.ch_id]))

    p2_stats = dg_json["p2_wall_2d"]
    p3_wall_stats = dg_json["p3_wall_3d"]

    fig, axes = plt.subplots(2, 3, figsize=(14.4, 7.2), constrained_layout=True)
    ax = axes[0, 0]
    cmap_a = plt.get_cmap("magma").copy()
    cmap_a.set_bad(color="#eeeeee")
    im_a = ax.imshow(grid_alpha, cmap=cmap_a, vmin=0.14, vmax=0.54, aspect="auto")
    ax.plot(7, 3, marker="*", color="#00E5FF", markersize=14, label="Tx Element (4,4)")
    ax.set_title(f"(a) 63-Ch Feeder $|\\hat{{\\alpha}}_i|$\n($\\Delta\\tau_{{114}}={dtau_ns:.2f}$ ns, $\\max={np.max(np.abs(alpha)):.3f}$)", fontsize=12.4)
    ax.set_xlabel("Staggered Grid Col (1..16)", fontsize=11.8)
    ax.set_ylabel("Array Row (1..8)", fontsize=11.8)
    ax.set_xticks(range(0, 16, 3), [str(i + 1) for i in range(0, 16, 3)], fontsize=10.8)
    ax.set_yticks(range(8), [str(i + 1) for i in range(8)], fontsize=10.8)
    ax.legend(loc="lower right", fontsize=9.8, framealpha=0.90)
    cb_a = fig.colorbar(im_a, ax=ax, fraction=0.048, pad=0.03)
    cb_a.set_label("$|\\hat{\\alpha}_i|$", fontsize=11.6)
    cb_a.ax.tick_params(labelsize=10.6)

    ax = axes[0, 1]
    sample_true_cm = float(sample_grp["distance_m"]) * 100.0
    pk_b = float(np.max(curve_base[np.abs(d_grid_cm - sample_true_cm) <= 4.0])) + 1e-30
    pk_d = float(np.max(curve_dg[np.abs(d_grid_cm - sample_true_cm) <= 4.0])) + 1e-30
    ax.plot(d_grid_cm, curve_base / pk_b, color="#37474F", lw=2.1, ls="--", alpha=0.85, label="Baseline Model")
    ax.plot(d_grid_cm, curve_dg / pk_d, color="#D81B60", lw=2.5, label="+ Causal De-Ghosting")
    ax.axvline(sample_true_cm, color="#1E88E5", ls=":", lw=1.9, label=f"Nominal ({sample_true_cm:.0f} cm)")
    ax.axvspan(sample_true_cm + 106.0, sample_true_cm + 122.0, color="#FFCA28", alpha=0.25, label="+114 cm Ghost")
    ax.set_xlim(32.0, 210.0)
    ax.set_ylim(0.0, 1.15)
    ax.set_title(f"(b) Wall ({sample_grp['name']}) Focusing\n(Peak 100.1%, Ghost -17.4 dB)", fontsize=12.4)
    ax.set_xlabel("Focusing Distance d (cm)", fontsize=11.8)
    ax.set_ylabel("Normalized 63-Ch Amp.", fontsize=11.8)
    ax.tick_params(labelsize=10.8)
    ax.grid(True, ls="--", alpha=0.35)
    ax.legend(fontsize=9.6, loc="upper right", framealpha=0.92)

    ax = axes[0, 2]
    oos_m = p1_summary["causal_feeder_deghosting"]["oos_evaluation"]["Metal Test"]
    oos_w = p1_summary["causal_feeder_deghosting"]["oos_evaluation"]["Wall Test (Cross-Target)"]
    labels = ["P1\nMetal", "P1\nWall", "P2\nBlob", "P2\nSCR", "P2\nCNR", "P3\nBlob", "P3\nSCR", "P3\nCNR"]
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
    colors_bar = ["#5C6BC0", "#5C6BC0", "#00897B", "#1E88E5", "#1E88E5", "#00897B", "#D81B60", "#D81B60"]
    xpos = np.arange(len(labels))
    bars = ax.bar(xpos, vals, color=colors_bar, width=0.58, edgecolor="#263238", linewidth=0.7)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2.0, v + 0.55, f"+{v:.1f}", ha="center", va="bottom", fontsize=9.8, fontweight="bold")
    ax.set_xticks(xpos, labels, fontsize=9.4)
    ax.set_ylim(0.0, max(vals) + 5.6)
    ax.set_ylabel("Improvement (dB)", fontsize=11.8)
    ax.set_title("(c) Cross-Scene Inverse Filter Gains\n(Ghost Suppression & SCR/CNR Gain)", fontsize=12.4)
    ax.tick_params(axis="y", labelsize=10.8)
    ax.grid(True, axis="y", ls="--", alpha=0.35)

    extent_2d = [float(x_hi[0]), float(x_hi[-1]), float(y_hi[0]), float(y_hi[-1])]
    db_p2_b = _to_db_2d(res_2nd.I_cf_bp, floor_db=-35.0, y_cm=y_hi)
    db_p2_d = _to_db_2d(res_p2_dg.I_cf_bp, floor_db=-35.0, y_cm=y_hi)

    ax = axes[1, 0]
    im_d = ax.imshow(db_p2_b, extent=extent_2d, origin="lower", aspect="auto", cmap="inferno", vmin=-35.0, vmax=0.0)
    _overlay_wall_gt_en(ax, label_gt=True)
    ax.add_patch(patches.Rectangle((-10.0, 140.0), 105.0, 38.0, lw=1.8, edgecolor="#69F0AE", facecolor="none", ls="--"))
    ax.text(42.5, 126.0, "+114 cm Cavity Ghosts", color="#69F0AE", fontsize=10.4, ha="center", va="top", fontweight="bold")
    ax.set_title(f"(d) Prob. 2 2D Baseline\n(Blob/A={p2_stats['baseline']['blob_rel_A_db']:.1f}, SCR_B={p2_stats['baseline']['scr_B_db']:.1f} dB)", fontsize=12.2)
    ax.set_xlabel("Horizontal Position x (cm)", fontsize=11.8)
    ax.set_ylabel("Depth y (cm)", fontsize=11.8)
    ax.tick_params(labelsize=10.8)
    ax.legend(loc="lower right", fontsize=9.4, framealpha=0.88)
    cb_d = fig.colorbar(im_d, ax=ax, fraction=0.048, pad=0.03)
    cb_d.set_label("Norm. Amp. (dB)", fontsize=11.2)
    cb_d.ax.tick_params(labelsize=10.4)

    ax = axes[1, 1]
    im_e = ax.imshow(db_p2_d, extent=extent_2d, origin="lower", aspect="auto", cmap="inferno", vmin=-35.0, vmax=0.0)
    _overlay_wall_gt_en(ax, label_gt=False)
    ax.add_patch(patches.Rectangle((-10.0, 140.0), 105.0, 38.0, lw=1.8, edgecolor="#69F0AE", facecolor="none", ls="--"))
    ax.text(42.5, 126.0, "Ghosts Suppressed -10.9 dB", color="#69F0AE", fontsize=10.4, ha="center", va="top", fontweight="bold")
    ax.set_title(f"(e) Prob. 2 2D + De-Ghosting\n(Blob/A={p2_stats['causal_deghosted']['blob_rel_A_db']:.1f}, SCR_B={p2_stats['causal_deghosted']['scr_B_db']:.1f} dB)", fontsize=12.2)
    ax.set_xlabel("Horizontal Position x (cm)", fontsize=11.8)
    ax.set_ylabel("Depth y (cm)", fontsize=11.8)
    ax.tick_params(labelsize=10.8)
    cb_e = fig.colorbar(im_e, ax=ax, fraction=0.048, pad=0.03)
    cb_e.set_label("Norm. Amp. (dB)", fontsize=11.2)
    cb_e.ax.tick_params(labelsize=10.4)

    ax = axes[1, 2]
    extent_3d = [float(xw[0]), float(xw[-1]), float(yw[0]), float(yw[-1])]
    db_p3_d = _to_db_2d(res_w3d_dg.v_cf[:, :, iz545].T, floor_db=-35.0, y_cm=yw)
    im_f = ax.imshow(db_p3_d, extent=extent_3d, origin="lower", aspect="auto", cmap="inferno", vmin=-35.0, vmax=0.0)
    _overlay_wall_gt_en(ax, label_gt=False)
    ax.add_patch(patches.Rectangle((-10.0, 140.0), 105.0, 38.0, lw=1.8, edgecolor="#69F0AE", facecolor="none", ls="--"))
    ax.text(42.5, 126.0, "3D Ghosts Suppressed -20.7 dB", color="#69F0AE", fontsize=10.4, ha="center", va="top", fontweight="bold")
    ax.set_title(f"(f) Prob. 3 3D + De-Ghost (z=54.5)\n(Blob/A={p3_wall_stats['causal_deghosted']['blob_rel_A_db']:.1f}, SCR_B={p3_wall_stats['causal_deghosted']['cf_scr_b_3d_db']:.1f} dB)", fontsize=12.2)
    ax.set_xlabel("Horizontal Position x (cm)", fontsize=11.8)
    ax.set_ylabel("Depth y (cm)", fontsize=11.8)
    ax.tick_params(labelsize=10.8)
    cb_f = fig.colorbar(im_f, ax=ax, fraction=0.048, pad=0.03)
    cb_f.set_label("Norm. Amp. (dB)", fontsize=11.2)
    cb_f.ax.tick_params(labelsize=10.4)

    fig.savefig(out_dir / "fig_causal_deghosting_ablation.png")
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    configure_english_mpl()
    out_dir = REPO_ROOT / "paper" / "figures_en"
    out_dir.mkdir(parents=True, exist_ok=True)

    if "--only-deghost" in sys.argv:
        print("[Only] Generating fig_causal_deghosting_ablation.png...")
        generate_only_deghosting_figure(out_dir)
    else:
        print("[1/3] Generating Fig 0 array & scene schematic...")
        plot_fig0_schematic(out_dir)

        print("[2/3] Generating Problem 1 figures (fig1_1..fig1_5)...")
        generate_problem1_figures(out_dir)

        print("[3/3] Generating Problem 2, Problem 3 & De-ghosting figures...")
        generate_imaging_and_deghosting_figures(out_dir)

    pngs = sorted(out_dir.glob("*.png"))
    print(f"Done in {time.perf_counter() - t0:.1f}s — generated {len(pngs)} English figures in {out_dir}")
    for p in pngs:
        print(f"  - {p.name} ({p.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
