"""End-to-end execution, evaluation, bundle export, and plotting script for Problem 1."""

from __future__ import annotations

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

from common import (  # noqa: E402
    BAND_WORK,
    C_LIGHT,
    NP,
    N_GRID_COLS,
    N_ROWS,
    TS,
    band_mask,
    channel_id_from_rk,
    get_channel_table,
    get_pos_freqs,
    get_tx_rx_positions_m,
    irfft_from_pos_freq,
    list_ranging_groups,
    load_empty_field_dataset,
    load_group_aligned_cycles,
    matched_filter_analytic,
    rfft_pos_freq,
)
from problem1.calibration import (  # noqa: E402
    calibrate_channels,
    evaluate_calibration_oos,
    evaluate_empty_field_reference,
    export_calibration_table_csv,
    make_stratified_split,
)
from problem1.direct_wave import (  # noqa: E402
    build_direct_wave_model,
    evaluate_direct_wave_suppression,
    suppress_direct_wave_svd,
)
from problem1.deghosting import (  # noqa: E402
    calibrate_feeder_deghosting,
    evaluate_p1_deghosting_oos,
)
from problem1.pipeline import (  # noqa: E402
    align_mf_dw_gated,
    load_calibration_bundle,
    preprocess_group_signals,
    save_calibration_bundle,
)
from problem1.ranging import detect_first_significant_peak, evaluate_ranging_suite  # noqa: E402


def _configure_matplotlib() -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 150
    plt.rcParams["savefig.dpi"] = 300


def _aligned_loader(
    groups: list[dict[str, Any]],
    ref_empty_spec: np.ndarray,
    t_dw_ref_s: np.ndarray,
    freqs: np.ndarray,
    per_row: bool = True,
    packet_diags_out: list[dict[str, Any]] | None = None,
) -> list[tuple[dict[str, Any], np.ndarray]]:
    out: list[tuple[dict[str, Any], np.ndarray]] = []
    for grp in groups:
        sig, diag = load_group_aligned_cycles(grp["row_files"], q_mode="auto")
        if packet_diags_out is not None:
            packet_diags_out.append({"name": grp["name"], "packet_rel_diff": diag["packet_rel_diff"], "n_packets": diag["n_packets"]})
        al_spec, _ = align_mf_dw_gated(
            rfft_pos_freq(sig), ref_empty_spec, t_dw_ref_s, freqs=freqs, per_row=per_row
        )
        out.append((grp, al_spec))
    return out


def _plot_empty_alignment(empty_info: dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.4))

    # Panel A: Pairwise 2nd-Nyquist full-array residual matrix
    mat = empty_info["pairwise_all_2nd_db"].copy()
    np.fill_diagonal(mat, np.nan)
    im = axes[0].imshow(mat, cmap="viridis_r", vmin=-36, vmax=-2)
    axes[0].set_title("空场两两对齐残差矩阵 (2nd-Nyq, dB)", fontsize=12.0)
    axes[0].set_xlabel("目标组索引 (data1~data10)", fontsize=11.2)
    axes[0].set_ylabel("参考组索引 (data1~data10)", fontsize=11.2)
    axes[0].set_xticks(range(10), [f"d{i+1}" for i in range(10)], fontsize=10.2)
    axes[0].set_yticks(range(10), [f"d{i+1}" for i in range(10)], fontsize=10.2)
    best_idx = empty_info["best_ref_idx"]
    axes[0].axhline(best_idx, color="#ff5252", lw=1.4, ls="--", alpha=0.85)
    cbar = fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)
    cbar.set_label("残差 (dB)", fontsize=10.8)
    cbar.ax.tick_params(labelsize=10.0)

    # Panel B: Mean non-reference residual by reference choice
    x = np.arange(1, 11)
    axes[1].plot(x, empty_info["mean_nonref_all_1st_env_db"], "o--", lw=1.8, label="1st-Nyq (仅群延时)", color="#d95f02")
    axes[1].plot(x, empty_info["mean_nonref_all_1st_db"], "s--", lw=1.8, label="1st-Nyq (常规相干)", color="#7570b3")
    axes[1].plot(x, empty_info["mean_nonref_all_2nd_db"], "^-", lw=2.3, label="2nd-Nyq (全局对齐)", color="#1b9e77")
    axes[1].axhline(
        empty_info["mean_nonref_per_row_db"],
        color="#e7298a",
        lw=2.3,
        ls="-.",
        label=f"2nd-Nyq 分行对齐 ({empty_info['mean_nonref_per_row_db']:.2f} dB)",
    )
    axes[1].axvline(best_idx + 1, color="gray", ls=":", lw=1.3)
    axes[1].set_title("不同参考空场记录的平均对齐残差", fontsize=12.0)
    axes[1].set_xlabel("参考记录编号 (data1~data10)", fontsize=11.2)
    axes[1].set_ylabel("全阵列带内残差均值 (dB)", fontsize=11.2)
    axes[1].set_xticks(x, [f"d{i}" for i in x], fontsize=10.2)
    axes[1].tick_params(axis="y", labelsize=10.2)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=9.5, loc="center right")

    # Panel C: Per-row board clock skew relative to Row 4 across empty data1..data10
    dt_rel_ps = (empty_info["dt_rows_empty_s"] - empty_info["dt_rows_empty_s"][:, 3:4]) * 1e12
    # Unwrap modulo TP
    dt_rel_ps = ((dt_rel_ps + 500e3) % 1000e3) - 500e3
    for r_idx in (0, 1, 2, 4, 5, 6, 7):
        axes[2].plot(x, dt_rel_ps[:, r_idx], "o-", lw=1.8, ms=4.8, label=f"Row {r_idx+1}")
    axes[2].set_title("各行接收板相对 Row 4 时钟漂移", fontsize=12.0)
    axes[2].set_xlabel("空场记录编号 (15:40 → 15:51)", fontsize=11.2)
    axes[2].set_ylabel("相对 Row 4 时延漂移 (ps)", fontsize=11.2)
    axes[2].set_xticks(x, [f"d{i}" for i in x], fontsize=10.2)
    axes[2].tick_params(axis="y", labelsize=10.2)
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(ncol=2, fontsize=9.5)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_calibration_heatmaps_and_channels(
    cal_res: dict[str, Any],
    oos_metal: dict[str, Any],
    sample_group: tuple[dict[str, Any], np.ndarray],
    out_path: Path,
) -> None:
    table = get_channel_table()
    freqs = cal_res["freqs"]
    work_band = tuple(float(x) for x in cal_res["band_work"])
    taper_hz = float(cal_res.get("taper_hz", 50.0e6))
    work_mask = band_mask(freqs, work_band)
    f_ghz = freqs[work_mask] / 1e9

    # Build 8x16 staggered grid maps (NaN for unpopulated grid cells & Tx)
    def to_grid(vals: np.ndarray) -> np.ndarray:
        grid = np.full((N_ROWS, N_GRID_COLS), np.nan, dtype=np.float64)
        for ch in table:
            grid[ch.row_idx, ch.grid_col - 1] = vals[ch.ch_id]
        return grid

    fig = plt.figure(figsize=(13.8, 8.4), constrained_layout=True)
    outer = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.15], hspace=0.15)
    gs_top = outer[0].subgridspec(1, 4, wspace=0.28)
    gs_bot = outer[1].subgridspec(1, 3, wspace=0.25)

    # Top row: 4 heatmaps across 8x16 staggered array (including dominant constant phase offset phi0_i)
    panels = [
        (to_grid(cal_res["delta_tau_s"] * 1e12), "时延差 $\\Delta\\tau_i$ (ps)", "coolwarm", (-280, 280)),
        (to_grid(cal_res["gain_mean"]), "带内增益比 $\\bar{G}_i$", "viridis", (0.35, 1.25)),
        (to_grid(cal_res["phi0_rad"]), "常相位偏置 $\\phi_{0,i}$ (rad)", "twilight_shifted", (-np.pi, np.pi)),
        (to_grid(cal_res["phase_resid_rms_rad"]), "非线性相偏 $\\psi_{i,\\mathrm{rms}}$ (rad)", "magma", (0.0, 0.24)),
    ]
    for col, (grid, title, cmap, (vmin, vmax)) in enumerate(panels):
        ax = fig.add_subplot(gs_top[0, col])
        cmap_obj = plt.get_cmap(cmap).copy()
        cmap_obj.set_bad(color="#eeeeee")
        im = ax.imshow(grid, cmap=cmap_obj, vmin=vmin, vmax=vmax, aspect="auto")
        ax.plot(7, 3, marker="*", color="red", markersize=12, label="Tx (4,4)")
        ax.set_title(title, fontsize=12.2)
        ax.set_xlabel("交错网格列 (1~16)", fontsize=11.2)
        if col == 0:
            ax.set_ylabel("阵列行号 (1~8)", fontsize=11.2)
        ax.set_xticks(range(0, 16, 3), [str(i + 1) for i in range(0, 16, 3)], fontsize=10.2)
        ax.set_yticks(range(8), [str(i + 1) for i in range(8)], fontsize=10.2)
        cb = fig.colorbar(im, ax=ax, fraction=0.055, pad=0.03)
        cb.ax.tick_params(labelsize=9.8)

    # Bottom row: TRUE out-of-sample (Metal Test) responses across full working band [0.35, 1.65] GHz
    rep_specs = [
        ("Row4 k=3 (参考)", channel_id_from_rk(4, 3), "#222222"),
        ("Row4 k=7 (低增益)", channel_id_from_rk(4, 7), "#e41a1c"),
        ("Row8 k=2 (大时延)", channel_id_from_rk(8, 2), "#377eb8"),
        ("Row8 k=6 (弱响应)", channel_id_from_rk(8, 6), "#4daf4a"),
        ("Row8 k=7 (极弱)", channel_id_from_rk(8, 7), "#984ea3"),
    ]
    H_raw = oos_metal["H_oos_raw"]
    H_after = oos_metal["H_oos_cal"]
    W = cal_res["wiener_filters"]

    ax_amp = fig.add_subplot(gs_bot[0, 0])
    ax_ph = fig.add_subplot(gs_bot[0, 1])
    ax_wf = fig.add_subplot(gs_bot[0, 2])

    # Shade exact 50 MHz raised-cosine transition bands [0.35, 0.40] & [1.60, 1.65] GHz (V3-O1)
    for ax_b in (ax_amp, ax_ph):
        ax_b.axvspan(
            work_band[0] / 1e9,
            (work_band[0] + taper_hz) / 1e9,
            color="#e0e0e0",
            alpha=0.55,
            label="50 MHz 过渡带",
        )
        ax_b.axvspan(
            (work_band[1] - taper_hz) / 1e9,
            work_band[1] / 1e9,
            color="#e0e0e0",
            alpha=0.55,
        )

    for label, cid, col in rep_specs:
        if cid == rep_specs[0][1]:
            ax_amp.plot(f_ghz, np.abs(H_after[cid, work_mask]), ls="-", lw=2.0, color=col, label=f"{label}")
        else:
            ax_amp.plot(f_ghz, np.abs(H_raw[cid, work_mask]), ls="--", lw=1.4, color=col, alpha=0.6)
            ax_amp.plot(f_ghz, np.abs(H_after[cid, work_mask]), ls="-", lw=2.0, color=col, label=f"{label} 校准后")

        ph_before = np.unwrap(np.angle(H_raw[cid, work_mask]))
        ph_after = np.unwrap(np.angle(H_after[cid, work_mask]))
        ax_ph.plot(f_ghz, ph_before, ls="--", lw=1.4, color=col, alpha=0.6)
        ax_ph.plot(f_ghz, ph_after, ls="-", lw=2.0, color=col, label=label)

    ax_amp.set_title("检验集带内幅频 (虚=前, 实=后)", fontsize=12.2)
    ax_amp.set_xlabel("数字频率 $f_D$ (GHz)", fontsize=11.2)
    ax_amp.set_ylabel("检验集相对增益 $|H_{\\mathrm{test}}|$", fontsize=11.2)
    ax_amp.set_xlim(work_band[0] / 1e9, work_band[1] / 1e9)
    ax_amp.set_ylim(0.05, 1.48)
    ax_amp.tick_params(labelsize=10.2)
    ax_amp.grid(True, alpha=0.3)
    ax_amp.legend(fontsize=9.2, ncol=2, loc="lower center")

    ax_ph.set_title("检验集带内相频 ($\\phi_{0,i}$ 归零)", fontsize=12.2)
    ax_ph.set_xlabel("数字频率 $f_D$ (GHz)", fontsize=11.2)
    ax_ph.set_ylabel("实测相对相位 (rad)", fontsize=11.2)
    ax_ph.set_xlim(work_band[0] / 1e9, work_band[1] / 1e9)
    ax_ph.tick_params(labelsize=10.2)
    ax_ph.grid(True, alpha=0.3)
    ax_ph.legend(fontsize=9.2, ncol=2, loc="upper left")

    # Panel 6: Time-domain normalized MF waveforms aligned to theoretical tau_i(d_m)
    grp, al_spec = sample_group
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
        from common import eval_coherent_2nd_nyquist

        w_raw = eval_coherent_2nd_nyquist(mf_raw[cid], upsample=8, tau_s=t_eval)
        w_cal = eval_coherent_2nd_nyquist(mf_cal[cid], upsample=8, tau_s=t_eval)
        norm_r = np.max(np.abs(w_raw)) + 1e-12
        norm_c = np.max(np.abs(w_cal)) + 1e-12
        ax_wf.plot(dt_ns, np.real(w_raw) / norm_r, ls="--", lw=1.3, color=col, alpha=0.55)
        ax_wf.plot(dt_ns, np.real(w_cal) / norm_c, ls="-", lw=2.0, color=col, label=label)

    ax_wf.axvline(0.0, color="k", ls=":", lw=1.2)
    ax_wf.set_title(f"校准前后脉压实部对齐 ({grp['name']})", fontsize=12.2)
    ax_wf.set_xlabel("理论到达时刻偏移 $t - \\tau_i(d_m)$ (ns)", fontsize=11.2)
    ax_wf.set_ylabel("归一化相干实部幅值", fontsize=11.2)
    ax_wf.tick_params(labelsize=10.2)
    ax_wf.grid(True, alpha=0.3)
    ax_wf.legend(fontsize=9.4, loc="upper right")

    fig.savefig(out_path)
    plt.close(fig)


def _plot_tau0_and_wiener(cal_res: dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5))

    # Left: Fixed-c zero-offset calibration line vs unconstrained 2-param OLS dashed line
    r_m = cal_res["r_ref_cal_m"]
    tau_ns = cal_res["tau_ref_obs_s"] * 1e9
    tau0_ns = cal_res["tau0_sys_s"] * 1e9
    slope_ols, intercept_ols = np.polyfit(r_m, tau_ns, 1)
    r_line = np.linspace(r_m.min() - 0.08, r_m.max() + 0.08, 100)
    axes[0].scatter(r_m, tau_ns, color="#1f78b4", s=65, zorder=5, label="金属板实测主回波峰 $\\tau_{\\mathrm{ref}}^{(m)}$")
    axes[0].plot(
        r_line,
        tau0_ns + (r_line / C_LIGHT) * 1e9,
        "r-",
        lw=2.3,
        label=(
            f"固定真空光速 $c$ 零偏标定\n"
            f"$\\tau_{{0,\\mathrm{{sys}}}} = {tau0_ns:.4f} \\pm {cal_res['tau0_sys_std_s']*1e9:.4f}$ ns"
        ),
    )
    axes[0].plot(
        r_line,
        intercept_ols + slope_ols * r_line,
        color="#1b9e77",
        ls="--",
        lw=1.9,
        label=f"单通道自由斜率拟合 ($R^2={cal_res['tau0_fit_r2']:.4f}$)",
    )
    axes[0].set_title("参照通道系统零偏 $\\tau_{0,\\mathrm{sys}}$ 标定回归", fontsize=12.0)
    axes[0].set_xlabel("参照通道理论双程几何路径 $R_{\\mathrm{ref}}(d_m)$ (m)", fontsize=11.2)
    axes[0].set_ylabel("实测主回波到达时刻 $\\tau_{\\mathrm{ref}}^{(m)}$ (ns)", fontsize=11.2)
    axes[0].tick_params(labelsize=10.2)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=9.8, loc="upper left")

    # Right: Wiener filter magnitude |W_i(f_D)| and cosine edge taper
    freqs = cal_res["freqs"]
    mask = band_mask(freqs, (0.28e9, 1.72e9))
    f_ghz = freqs[mask] / 1e9
    W = cal_res["wiener_filters"][:, mask]
    taper = cal_res["taper"][mask]

    show_chs = [
        ("Row4 k=3 (参照)", channel_id_from_rk(4, 3), "#222222"),
        ("Row4 k=7 (低增益)", channel_id_from_rk(4, 7), "#e41a1c"),
        ("Row8 k=2 (边缘)", channel_id_from_rk(8, 2), "#377eb8"),
        ("Row8 k=7 (极弱+限幅)", channel_id_from_rk(8, 7), "#984ea3"),
    ]
    axes[1].plot(f_ghz, taper, "k:", lw=1.9, label="带边升余弦渐变窗 $T(f_D)$")
    for lbl, cid, col in show_chs:
        axes[1].plot(f_ghz, np.abs(W[cid]), lw=2.1, color=col, label=lbl)
    axes[1].axvline(0.35, color="gray", ls="--", lw=1.0)
    axes[1].axvline(1.65, color="gray", ls="--", lw=1.0)
    axes[1].set_title("自适应 Wiener 逆滤波幅频 $|W_i(f_D)|$", fontsize=12.0)
    axes[1].set_xlabel("数字频率 $f_D$ (GHz)", fontsize=11.2)
    axes[1].set_ylabel("逆滤波器增益 $|W_i(f_D)|$", fontsize=11.2)
    axes[1].tick_params(labelsize=10.2)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=9.6, loc="upper right")

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_direct_wave_suppression(
    wall_near: tuple[dict[str, Any], np.ndarray],
    wall_far: tuple[dict[str, Any], np.ndarray],
    cal_res: dict[str, Any],
    dw_model: dict[str, Any],
    dw_eval_metal: dict[str, Any],
    dw_eval_wall: dict[str, Any],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.4))
    freqs = cal_res["freqs"]
    band = cal_res["band_work"]
    ref_ch = cal_res["ref_ch_id"]
    W = cal_res["wiener_filters"]
    template_cal = dw_model["empty_cal_template_spec"]
    svd_basis = dw_model["empty_cal_svd_basis"]
    bounds = dw_model["dw_window_bounds_s"]

    t_up = np.arange(NP * 4, dtype=np.float64) * (TS / 4.0)
    t_ns = t_up * 1e9
    t_lo_ns, t_hi_ns = 97.5, 111.5
    win_plot = (t_ns >= t_lo_ns) & (t_ns <= t_hi_ns)

    for ax, (grp, al_spec), title_pfx in [
        (axes[0], wall_near, f"近距墙体 {wall_near[0]['name']}"),
        (axes[1], wall_far, f"远距墙体 {wall_far[0]['name']}"),
    ]:
        y_cal = al_spec * W
        e_sub = y_cal - template_cal
        e_svd1, _, _ = suppress_direct_wave_svd(y_cal, svd_basis, bounds, k_svd=1, freqs=freqs, band=band)
        e_svd2_reg, _, _ = suppress_direct_wave_svd(
            y_cal, svd_basis, bounds, k_svd=2, freqs=freqs, band=band, reg_higher_modes=0.05
        )
        e_svd2_unreg, _, _ = suppress_direct_wave_svd(
            y_cal, svd_basis, bounds, k_svd=2, freqs=freqs, band=band, reg_higher_modes=0.0
        )

        for lbl, spec_x, col, ls in [
            ("校准后原始信号", y_cal, "#7f7f7f", "-"),
            ("方案 A: 直接空场相减", e_sub, "#ff7f00", "--"),
            ("方案 B: 早时 SVD K=1 (主)", e_svd1, "#1f78b4", "-"),
            ("方案 B: 正则 SVD K=2", e_svd2_reg, "#33a02c", "-."),
            ("对照: 无正则 K=2", e_svd2_unreg, "#e41a1c", ":"),
        ]:
            mf = matched_filter_analytic(spec_x[ref_ch : ref_ch + 1], freqs=freqs, band=band, upsample=4)[0]
            if lbl == "校准后原始信号":
                ref_pk = np.max(np.abs(mf[win_plot]))
            db = 20.0 * np.log10(np.maximum(np.abs(mf[win_plot]), 1e5) / ref_pk)
            ax.plot(t_ns[win_plot], db, color=col, ls=ls, lw=1.9, label=lbl)

        ax.axvspan(bounds[ref_ch, 0] * 1e9, bounds[ref_ch, 1] * 1e9, color="#ffcccc", alpha=0.35, label="早时窗 $\\Omega_{\\mathrm{dw}}$")
        _, _, rho_m = get_tx_rx_positions_m(0.0)
        t_tgt_ns = (cal_res["tau0_sys_s"] + np.hypot(rho_m[ref_ch], 2.0 * grp["distance_m"]) / C_LIGHT) * 1e9
        ax.axvline(t_tgt_ns, color="green", ls=":", lw=1.7, label=f"理论主回波 ({t_tgt_ns:.2f} ns)")
        ax.set_title(f"{title_pfx} 直射波抑制", fontsize=12.0)
        ax.set_xlabel("规范时间 $t$ (ns)", fontsize=11.2)
        ax.set_ylabel("相对直波峰值幅度 (dB)", fontsize=11.2)
        ax.set_ylim(-55, 3)
        ax.tick_params(labelsize=10.2)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9.2, loc="lower right")

    # Panel C: Quantitative DWSR & TCR comparison bars + out-of-window late noise annotation
    methods = [
        "Method A (Template Sub)",
        "Method B (SVD K=1, Main)",
        "Method B (SVD K=2, Reg)",
        "Method B (SVD K=2, Unreg)",
    ]
    short_names = ["方案A\n模板相减", "方案B(主)\nSVD K=1", "方案B\n正则K=2", "对照\n无正则K=2"]
    x = np.arange(len(methods))
    w = 0.20
    m_dwsr = [dw_eval_metal["summary"][m]["dwsr_db_mean"] for m in methods]
    w_dwsr = [dw_eval_wall["summary"][m]["dwsr_db_mean"] for m in methods]
    m_tcr = [dw_eval_metal["summary"][m]["tcr_db_mean"] for m in methods]
    w_tcr = [dw_eval_wall["summary"][m]["tcr_db_mean"] for m in methods]

    axes[2].bar(x - 1.5 * w, m_dwsr, width=w, label="金属板 DWSR", color="#1b9e77")
    axes[2].bar(x - 0.5 * w, w_dwsr, width=w, label="墙体 DWSR", color="#66a61e")
    axes[2].bar(x + 0.5 * w, m_tcr, width=w, label="金属板 TCR", color="#7570b3")
    axes[2].bar(x + 1.5 * w, w_tcr, width=w, label="墙体 TCR", color="#e7298a")
    for xi, vals in enumerate(zip(m_dwsr, w_dwsr, m_tcr, w_tcr)):
        for off, val in zip([-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w], vals):
            axes[2].text(xi + off, val + 0.6, f"{val:.1f}", ha="center", va="bottom", fontsize=9.2)
    axes[2].set_title("直射波抑制比 DWSR 与信杂比 TCR", fontsize=12.0)
    axes[2].set_xticks(x, short_names, fontsize=10.0)
    axes[2].tick_params(axis="y", labelsize=10.2)
    axes[2].set_ylabel("分贝 (dB)", fontsize=11.2)
    axes[2].set_ylim(0, 51.0)
    axes[2].grid(True, axis="y", alpha=0.3)
    axes[2].legend(fontsize=9.4, ncol=2, loc="upper left")

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_ranging_results(ranging_res: dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.4))
    curves = ranging_res["sample_curves"]

    # Panel A: Representative focusing curves on a near Wall test record
    wall_keys = [k for k in curves if k.startswith("Wall Test")]
    sample_key = wall_keys[0] if wall_keys else next(iter(curves))
    c_obj = curves[sample_key]
    dg = c_obj["d_grid_cm"]
    axes[0].plot(dg, c_obj["J_single_cal"] / np.max(c_obj["J_single_cal"]), ":", lw=1.6, color="#888888", label="单通道 (Row4 k=3)")
    axes[0].plot(dg, c_obj["J_1st_nyq"] / np.max(c_obj["J_1st_nyq"]), "-.", lw=1.6, color="#7570b3", label="63通道 1st-Nyq 相干")
    axes[0].plot(dg, c_obj["J_incoh"] / np.max(c_obj["J_incoh"]), "--", lw=1.8, color="#ff7f00", label="63通道非相干叠加")
    axes[0].plot(dg, c_obj["J_coh"] / np.max(c_obj["J_coh"]), "-", lw=2.3, color="#e41a1c", label="63通道 2nd-Nyq 相干")
    axes[0].axvline(c_obj["true_cm"], color="green", ls="--", lw=1.7, label=f"标称 {c_obj['true_cm']:.1f} (估 {c_obj['d_hat_cm']:.2f} cm)")
    axes[0].set_title(f"墙体聚焦幅度谱 ({sample_key.split('::')[-1]})", fontsize=12.0)
    axes[0].set_xlabel("候选垂直距离 $d$ (cm)", fontsize=11.2)
    axes[0].set_ylabel("归一化聚焦幅度", fontsize=11.2)
    axes[0].set_xlim(32, 160)
    axes[0].tick_params(labelsize=10.2)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=9.4, loc="upper right")

    # Panel B: Predicted vs True distance across all splits (Main model)
    df_det = pd.DataFrame(ranging_res["details"])
    main_df = df_det[df_det["model"] == "63-ch Coherent 2nd-Nyq (Main)"]
    split_styles = [
        ("Metal Cal", "o", "#1b9e77", "金属板 校准集 (n=10)"),
        ("Metal Test", "s", "#377eb8", "金属板 检验集 (n=10)"),
        ("Wall Cal (Cross-Target)", "^", "#ff7f00", "墙体 跨目标校准 (n=10)"),
        ("Wall Test (Cross-Target)", "D", "#e41a1c", "墙体 跨目标检验 (n=10)"),
    ]
    d_line = np.linspace(38, 126, 100)
    axes[1].plot(d_line, d_line, "k--", lw=1.4, label="理想无偏线 ($\\hat{d}=d$)")
    for sp, mk, col, lbl in split_styles:
        sub = main_df[main_df["split"] == sp]
        if len(sub) > 0:
            axes[1].scatter(sub["distance_true_cm"], sub["distance_pred_cm"], marker=mk, color=col, s=55, alpha=0.9, label=lbl)
    axes[1].set_title("主模型估计距离 vs 标称距离", fontsize=12.0)
    axes[1].set_xlabel("标称垂直距离 $d$ (cm)", fontsize=11.2)
    axes[1].set_ylabel("模型估计距离 $\\hat{d}$ (cm)", fontsize=11.2)
    axes[1].tick_params(labelsize=10.2)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=9.4, loc="upper left")

    # Panel C: RMSE ablation across 6 models on Metal Test & Cross-Target Wall Test
    df_sum = pd.DataFrame(ranging_res["summary"])
    models = [
        "Single-ch (Uncal)",
        "Single-ch (Cal+SVD)",
        "63-ch Coherent 1st-Nyq",
        "63-ch Incoherent",
        "63-ch Huber WLS-TOA",
        "63-ch Coherent 2nd-Nyq (Main)",
    ]
    short_m = ["单通道\n未校准", "单通道\n校准", "63通道\n一区", "63通道\n非相干", "Huber\nWLS", "63通道\n二区(主)"]
    x = np.arange(len(models))
    bw = 0.36
    m_rmse = [float(df_sum[(df_sum["split"] == "Metal Test") & (df_sum["model"] == m)]["rmse_cm"].iloc[0]) for m in models]
    w_rmse = [float(df_sum[(df_sum["split"] == "Wall Test (Cross-Target)") & (df_sum["model"] == m)]["rmse_cm"].iloc[0]) for m in models]
    axes[2].bar(x - bw / 2, m_rmse, width=bw, color="#377eb8", label="金属板检验集 RMSE")
    axes[2].bar(x + bw / 2, w_rmse, width=bw, color="#e41a1c", label="墙体跨目标检验 RMSE")
    for xi, (mv, wv) in enumerate(zip(m_rmse, w_rmse)):
        axes[2].text(xi - bw / 2, mv + 0.05, f"{mv:.2f}", ha="center", va="bottom", fontsize=9.2)
        axes[2].text(xi + bw / 2, wv + 0.05, f"{wv:.2f}", ha="center", va="bottom", fontsize=9.2)
    axes[2].set_title("检验集测距模型消融 (RMSE, cm)", fontsize=12.0)
    axes[2].set_xticks(x, short_m, fontsize=9.8)
    axes[2].tick_params(axis="y", labelsize=10.2)
    axes[2].set_ylabel("均方根误差 RMSE (cm)", fontsize=11.2)
    axes[2].set_ylim(0, 2.40)
    axes[2].grid(True, axis="y", alpha=0.3)
    axes[2].legend(fontsize=9.6, loc="upper right")

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def run_all(output_dir: str | Path | None = None) -> dict[str, Any]:
    _configure_matplotlib()
    out_dir = Path(output_dir) if output_dir is not None else (Path(__file__).resolve().parent / "outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load empty-field records & choose optimal canonical reference
    empty_records, empty_meta = load_empty_field_dataset(q_mode="auto")
    freqs = get_pos_freqs()
    empty_info = evaluate_empty_field_reference(empty_records, freqs=freqs, band=BAND_WORK)

    # Export empty alignment ablation table
    empty_rows = []
    for idx in range(10):
        empty_rows.append(
            {
                "ref_group": f"data{idx+1}",
                "mean_nonref_dw_2nd_db": float(empty_info["mean_nonref_dw_2nd_db"][idx]),
                "mean_nonref_all_2nd_db": float(empty_info["mean_nonref_all_2nd_db"][idx]),
                "mean_nonref_all_1st_db": float(empty_info["mean_nonref_all_1st_db"][idx]),
                "mean_nonref_all_1st_env_db": float(empty_info["mean_nonref_all_1st_env_db"][idx]),
                "is_selected_ref": bool(idx == empty_info["best_ref_idx"]),
            }
        )
    pd.DataFrame(empty_rows).to_csv(out_dir / "empty_alignment_ablation.csv", index=False, encoding="utf-8-sig")

    # 2. Stratified train/test splits (10 cal + 10 test for Metal & Wall)
    metal_groups = list_ranging_groups("金属板数据")
    wall_groups = list_ranging_groups("墙体数据")
    metal_cal, metal_test = make_stratified_split(metal_groups, n_cal=10)
    wall_cal, wall_test = make_stratified_split(wall_groups, n_cal=10)

    # 3. Run Problem 1.1 calibration on Metal Cal (primary physical device calibration)
    cal_metal = calibrate_channels(
        cal_groups=metal_cal,
        empty_records=empty_records,
        ref_empty_info=empty_info,
        per_row_align=True,
    )
    # Also run Wall Cal independently to quantify hardware consistency between Metal and Wall targets
    cal_wall = calibrate_channels(
        cal_groups=wall_cal,
        empty_records=empty_records,
        ref_empty_info=empty_info,
        per_row_align=True,
    )
    mask = band_mask(freqs, BAND_WORK)
    gain_corr_mw = float(np.corrcoef(cal_metal["gain_mean"], cal_wall["gain_mean"])[0, 1])
    phase_diff_mw_rad = float(
        np.median(np.abs(np.angle(np.sum(cal_metal["H_hat"][:, mask] * np.conj(cal_wall["H_hat"][:, mask]), axis=1))))
    )

    export_calibration_table_csv(cal_metal, out_dir / "channel_calibration_params.csv")

    # 4. Run Problem 1.2 Direct-Wave Suppression model & evaluation
    dw_model = build_direct_wave_model(
        aligned_empty_specs=empty_info["al_per_row_specs"],
        wiener_filters=cal_metal["wiener_filters"],
        t_dw_ref_s=cal_metal["t_dw_ref_s"],
        tau0_sys_s=cal_metal["tau0_sys_s"],
        freqs=freqs,
        band=BAND_WORK,
        template_indices=cal_metal["empty_template_indices"],
    )

    # Save reusable bundle BEFORE evaluation so we can also test pipeline roundtrip.
    # Calibrate optional +114 cm causal minimum-phase RF feeder de-ghosting filter STRICTLY on
    # `metal_cal_al` (10 odd metal plates, zero test/wall/imaging leakage).
    metal_cal_al = list(zip(metal_cal, cal_metal["aligned_cal_specs"]))
    bundle = {
        "freqs": freqs,
        "band_work": np.array(BAND_WORK, dtype=np.float64),
        "ref_ch_id": cal_metal["ref_ch_id"],
        "tau0_sys_s": cal_metal["tau0_sys_s"],
        "tau0_sys_std_s": cal_metal["tau0_sys_std_s"],
        "tau0_init_s": cal_metal["tau0_init_s"],
        "tau0_slope_c_mps": cal_metal["tau0_slope_c_mps"],
        "ref_empty_spec": cal_metal["ref_empty_spec"],
        "t_dw_ref_s": cal_metal["t_dw_ref_s"],
        "D_spec": cal_metal["D_spec"],
        "H_hat": cal_metal["H_hat"],
        "wiener_filters": cal_metal["wiener_filters"],
        "taper": cal_metal["taper"],
        "channel_weights": cal_metal["channel_weights"],
        "delta_tau_s": cal_metal["delta_tau_s"],
        "gain_mean": cal_metal["gain_mean"],
        "phi0_rad": cal_metal["phi0_rad"],
        "phase_resid_rms_rad": cal_metal["phase_resid_rms_rad"],
        "empty_cal_template_spec": dw_model["empty_cal_template_spec"],
        "empty_cal_svd_basis": dw_model["empty_cal_svd_basis"],
        "dw_window_bounds_s": dw_model["dw_window_bounds_s"],
    }
    deghost_cal = calibrate_feeder_deghosting(metal_cal_al, bundle, dw_model)
    bundle["deghost_dtau_s"] = deghost_cal["dtau_s"]
    bundle["deghost_alpha"] = deghost_cal["alpha"]
    bundle["deghost_phase_coh"] = deghost_cal["phase_coh"]
    bundle["deghost_filters"] = deghost_cal["deghost_filters"]
    bundle_path = save_calibration_bundle(bundle, out_dir / "calibration_bundle.npz")

    # Load all test & cross-target records aligned to ref_empty_spec (collecting packet consistency diags)
    ref_spec = cal_metal["ref_empty_spec"]
    t_dw_ref = cal_metal["t_dw_ref_s"]
    pkt_diags: list[dict[str, Any]] = [
        {"dataset": "empty", "name": m["name"], "packet_rel_diff": float(m["packet_rel_diff"]), "n_packets": int(m["n_packets"])}
        for m in empty_meta
    ]
    for rec in cal_metal.get("cal_packet_diags", []):
        pkt_diags.append({"dataset": "metal_cal", **rec})
    for rec in cal_wall.get("cal_packet_diags", []):
        pkt_diags.append({"dataset": "wall_cal", **rec})
    metal_test_pkts: list[dict[str, Any]] = []
    metal_test_al = _aligned_loader(metal_test, ref_spec, t_dw_ref, freqs, per_row=True, packet_diags_out=metal_test_pkts)
    wall_cal_al = list(zip(wall_cal, cal_wall["aligned_cal_specs"]))
    wall_test_pkts: list[dict[str, Any]] = []
    wall_test_al = _aligned_loader(wall_test, ref_spec, t_dw_ref, freqs, per_row=True, packet_diags_out=wall_test_pkts)
    for rec in metal_test_pkts:
        pkt_diags.append({"dataset": "metal_test", **rec})
    for rec in wall_test_pkts:
        pkt_diags.append({"dataset": "wall_test", **rec})

    # Quantify far static room clutter carried by empty_cal_svd_basis[:, :, 0] (motivates V2-C4 cross-scene gate)
    u0_pow = np.mean(np.abs(dw_model["empty_cal_svd_basis"][:, :, 0]) ** 2, axis=0)
    t_ax_ns = np.arange(NP, dtype=np.float64) * (TS * 1e9)
    dw_zone = (t_ax_ns >= 98.5) & (t_ax_ns <= 103.5)
    far_zone = (t_ax_ns >= 103.5) & (t_ax_ns <= 120.0)
    dw_tot_e = float(np.sum(u0_pow[dw_zone])) + 1e-30
    far_tot_e = float(np.sum(u0_pow[far_zone]))
    far_rel_db = float(10.0 * np.log10(max(far_tot_e, 1e-30) / dw_tot_e))
    # Locate top separated far static room clutter peaks (d >= 85 cm)
    far_pk_zone = (t_ax_ns >= 105.5) & (t_ax_ns <= 120.0)
    far_t_sub = t_ax_ns[far_pk_zone]
    far_p_sub = u0_pow[far_pk_zone]
    dw_pk_p = float(np.max(u0_pow[dw_zone])) + 1e-30
    locs_f = np.where((far_p_sub[1:-1] >= far_p_sub[:-2]) & (far_p_sub[1:-1] > far_p_sub[2:]))[0] + 1
    locs_sorted = sorted(locs_f.tolist(), key=lambda i: float(far_p_sub[i]), reverse=True)
    far_peaks: list[dict[str, float]] = []
    for idx_f in locs_sorted:
        t_val = float(far_t_sub[idx_f])
        if all(abs(t_val - fp["t_ns"]) >= 1.5 for fp in far_peaks):
            d_cm = 0.5 * (t_val - cal_metal["tau0_sys_s"] * 1e9) * 1e-9 * C_LIGHT * 100.0
            far_peaks.append({
                "t_ns": round(t_val, 2),
                "d_cm": round(float(d_cm), 1),
                "rel_to_dw_peak_db": round(float(10.0 * np.log10(max(float(far_p_sub[idx_f]), 1e-30) / dw_pk_p)), 2),
            })
        if len(far_peaks) >= 3:
            break
    empty_svd_far_clutter = {
        "far_window_ns": [103.5, 120.0],
        "far_energy_rel_to_dw_db": far_rel_db,
        "top_far_static_peaks": far_peaks,
        "physical_origin": "array_attached_dw_hardware_feeder_reverberation",
        "cross_scene_truncation_ablation_delay_ns": 5.0,
    }

    # TRUE out-of-sample calibration evaluation on held-out Metal Test & Wall Test
    oos_metal = evaluate_calibration_oos(metal_test_al, cal_metal)
    oos_wall = evaluate_calibration_oos(wall_test_al, cal_metal)

    dw_eval_metal = evaluate_direct_wave_suppression(
        metal_test_al, cal_metal["wiener_filters"], dw_model, cal_metal["tau0_sys_s"], cal_metal["ref_ch_id"], freqs=freqs
    )
    dw_eval_wall = evaluate_direct_wave_suppression(
        wall_cal_al + wall_test_al, cal_metal["wiener_filters"], dw_model, cal_metal["tau0_sys_s"], cal_metal["ref_ch_id"], freqs=freqs
    )

    dw_rows = []
    for target_grp, ev in [("Metal Test", dw_eval_metal), ("Wall All", dw_eval_wall)]:
        for m_name, stats in ev["summary"].items():
            dw_rows.append({"dataset": target_grp, "method": m_name, **stats})
    pd.DataFrame(dw_rows).to_csv(out_dir / "direct_wave_ablation.csv", index=False, encoding="utf-8-sig")

    # 5. Run Problem 1.3 Ranging suite (Metal Cal, Metal Test, Cross-Target Wall Cal & Test)
    ranging_res = evaluate_ranging_suite(
        datasets={
            "Metal Cal": metal_cal_al,
            "Metal Test": metal_test_al,
            "Wall Cal (Cross-Target)": wall_cal_al,
            "Wall Test (Cross-Target)": wall_test_al,
        },
        calibration_bundle=bundle,
        dw_model=dw_model,
    )
    pd.DataFrame(ranging_res["summary"]).to_csv(out_dir / "ranging_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(ranging_res["details"]).to_csv(out_dir / "ranging_details.csv", index=False, encoding="utf-8-sig")

    # Quantify hardware internal reflections across ALL 20 metal plates vs 20 walls (V3-C4):
    # Level 1 (+29 cm / ~1.92 ns) AND Level 2 (+114 cm / ~7.60 ns RF coaxial feeder cable secondary echo).
    # Uses a wide diagnostic grid [0.32, 2.80] m purely for ghost measurement (ranging stays strictly [0.32, 1.60] m).
    from problem1.ranging import coherent_mirror_focusing as _cmf_ghost

    _, _, rho_m_ghost = get_tx_rx_positions_m(0.0)
    d_grid_wide_m = np.arange(0.32, 2.805, 0.002, dtype=np.float64)
    metal_ghost_d, metal_ghost_a, wall_ghost_d, wall_ghost_a = [], [], [], []
    metal_114_d, metal_114_a, wall_114_d, wall_114_a = [], [], [], []
    for ds_kind, recs in (
        ("metal", metal_cal_al + metal_test_al),
        ("wall", wall_cal_al + wall_test_al),
    ):
        for _, al_sp in recs:
            e_sp, _, _ = suppress_direct_wave_svd(
                al_sp * cal_metal["wiener_filters"],
                dw_model["empty_cal_svd_basis"],
                dw_model["dw_window_bounds_s"],
                k_svd=1,
                freqs=freqs,
                band=BAND_WORK,
            )
            mf_g = matched_filter_analytic(e_sp, freqs=freqs, band=BAND_WORK, upsample=4)
            foc_g = _cmf_ghost(
                mf_g,
                rho_m_ghost,
                cal_metal["tau0_sys_s"],
                cal_metal["channel_weights"],
                d_grid_wide_m,
                upsample=4,
                first_significant_peak=True,
            )
            curve_g = foc_g["curve"]
            d0_cm = float(foc_g["d_hat_m"] * 100.0)
            pk0 = float(np.max(curve_g[np.abs(d_grid_wide_m * 100.0 - d0_cm) <= 4.0])) + 1e-30
            m29 = (d_grid_wide_m * 100.0 >= d0_cm + 24.0) & (d_grid_wide_m * 100.0 <= d0_cm + 35.0)
            if np.any(m29):
                i29 = int(np.argmax(curve_g[m29]))
                dd29 = float(d_grid_wide_m[m29][i29] * 100.0 - d0_cm)
                aa29 = float(curve_g[m29][i29] / pk0)
                if ds_kind == "metal":
                    metal_ghost_d.append(dd29)
                    metal_ghost_a.append(aa29)
                else:
                    wall_ghost_d.append(dd29)
                    wall_ghost_a.append(aa29)
            m114 = (d_grid_wide_m * 100.0 >= d0_cm + 106.0) & (d_grid_wide_m * 100.0 <= d0_cm + 122.0)
            if np.any(m114):
                i114 = int(np.argmax(curve_g[m114]))
                dd114 = float(d_grid_wide_m[m114][i114] * 100.0 - d0_cm)
                aa114 = float(curve_g[m114][i114] / pk0)
                if ds_kind == "metal":
                    metal_114_d.append(dd114)
                    metal_114_a.append(aa114)
                else:
                    wall_114_d.append(dd114)
                    wall_114_a.append(aa114)

    hardware_ghost_stats = {
        "metal_count": len(metal_ghost_d),
        "metal_delta_d_mean_cm": float(np.mean(metal_ghost_d)) if metal_ghost_d else 0.0,
        "metal_delta_d_std_cm": float(np.std(metal_ghost_d)) if metal_ghost_d else 0.0,
        "metal_rel_amp_mean_pct": float(np.mean(metal_ghost_a) * 100.0) if metal_ghost_a else 0.0,
        "wall_count": len(wall_ghost_d),
        "wall_delta_d_mean_cm": float(np.mean(wall_ghost_d)) if wall_ghost_d else 0.0,
        "wall_delta_d_std_cm": float(np.std(wall_ghost_d)) if wall_ghost_d else 0.0,
        "wall_rel_amp_mean_pct": float(np.mean(wall_ghost_a) * 100.0) if wall_ghost_a else 0.0,
        "feeder_114cm_metal_count": len(metal_114_d),
        "feeder_114cm_metal_delta_d_mean_cm": float(np.mean(metal_114_d)) if metal_114_d else 0.0,
        "feeder_114cm_metal_delta_d_std_cm": float(np.std(metal_114_d)) if metal_114_d else 0.0,
        "feeder_114cm_metal_rel_amp_mean_pct": float(np.mean(metal_114_a) * 100.0) if metal_114_a else 0.0,
        "feeder_114cm_wall_count": len(wall_114_d),
        "feeder_114cm_wall_delta_d_mean_cm": float(np.mean(wall_114_d)) if wall_114_d else 0.0,
        "feeder_114cm_wall_delta_d_std_cm": float(np.std(wall_114_d)) if wall_114_d else 0.0,
        "feeder_114cm_wall_rel_amp_mean_pct": float(np.mean(wall_114_a) * 100.0) if wall_114_a else 0.0,
    }

    # 63-channel speed-of-light & slope linearity check (V2-O1)
    df_det_all = pd.DataFrame(ranging_res["details"])
    main_det = df_det_all[df_det_all["model"] == "63-ch Coherent 2nd-Nyq (Main)"]
    sol_63ch: dict[str, dict[str, float]] = {}
    for sp_key, sp_filter in [
        ("metal_cal", ["Metal Cal"]),
        ("metal_test", ["Metal Test"]),
        ("metal_all", ["Metal Cal", "Metal Test"]),
    ]:
        sub_s = main_det[main_det["split"].isin(sp_filter)]
        dt_arr = sub_s["distance_true_cm"].to_numpy(dtype=np.float64)
        dp_arr = sub_s["distance_pred_cm"].to_numpy(dtype=np.float64)
        slp, icp = np.polyfit(dt_arr, dp_arr, 1)
        ss_r = float(np.sum((dp_arr - (slp * dt_arr + icp)) ** 2))
        ss_t = float(np.sum((dp_arr - np.mean(dp_arr)) ** 2)) + 1e-30
        sol_63ch[sp_key] = {
            "slope": float(slp),
            "intercept_cm": float(icp),
            "r2": float(1.0 - ss_r / ss_t),
            "implied_c_mps": float(C_LIGHT / slp),
            "c_rel_err_pct": float((1.0 / slp - 1.0) * 100.0),
        }

    # Hyperparameter sensitivity checks: fsp_thresh and Wiener (reg_floor, reg_rel) (V2-O2)
    fsp_sens: list[dict[str, float]] = []
    for thr in (0.30, 0.35, 0.40, 0.45, 0.50):
        m_errs, w_errs = [], []
        for k_c, c_obj in ranging_res["sample_curves"].items():
            d_sel, _, _ = detect_first_significant_peak(
                c_obj["J_coh"], c_obj["d_grid_cm"] / 100.0, first_significant_peak=True, fsp_thresh=thr
            )
            err_cm = d_sel * 100.0 - float(c_obj["true_cm"])
            if k_c.startswith("Metal Test::"):
                m_errs.append(err_cm)
            elif k_c.startswith("Wall Test (Cross-Target)::"):
                w_errs.append(err_cm)
        fsp_sens.append(
            {
                "fsp_thresh": float(thr),
                "metal_test_rmse_cm": float(np.sqrt(np.mean(np.square(m_errs)))),
                "wall_test_rmse_cm": float(np.sqrt(np.mean(np.square(w_errs)))),
            }
        )

    wiener_sens: list[dict[str, float]] = []
    for rf, rr in ((0.01, 0.015), (0.02, 0.03), (0.04, 0.06)):
        if rf == 0.02 and rr == 0.03:
            oos_tmp = oos_metal
            m_rmse_tmp = float(
                pd.DataFrame(ranging_res["summary"])
                .query("split == 'Metal Test' and model == '63-ch Coherent 2nd-Nyq (Main)'")["rmse_cm"]
                .iloc[0]
            )
            w_rmse_tmp = float(
                pd.DataFrame(ranging_res["summary"])
                .query("split == 'Wall Test (Cross-Target)' and model == '63-ch Coherent 2nd-Nyq (Main)'")["rmse_cm"]
                .iloc[0]
            )
        else:
            cal_tmp = calibrate_channels(
                cal_groups=metal_cal,
                empty_records=empty_records,
                ref_empty_info=empty_info,
                per_row_align=True,
                reg_floor=rf,
                reg_rel=rr,
                cal_aligned_specs=cal_metal["aligned_cal_specs"],
            )
            oos_tmp = evaluate_calibration_oos(metal_test_al, cal_tmp)
            dw_tmp = build_direct_wave_model(
                aligned_empty_specs=empty_info["al_per_row_specs"],
                wiener_filters=cal_tmp["wiener_filters"],
                t_dw_ref_s=cal_tmp["t_dw_ref_s"],
                tau0_sys_s=cal_tmp["tau0_sys_s"],
                freqs=freqs,
                band=BAND_WORK,
                template_indices=cal_tmp["empty_template_indices"],
            )
            rng_tmp = evaluate_ranging_suite(
                datasets={"Metal Test": metal_test_al, "Wall Test (Cross-Target)": wall_test_al},
                calibration_bundle={**cal_tmp, **dw_tmp},
                dw_model=dw_tmp,
            )
            df_tmp = pd.DataFrame(rng_tmp["summary"])
            m_rmse_tmp = float(df_tmp.query("split == 'Metal Test' and model == '63-ch Coherent 2nd-Nyq (Main)'")["rmse_cm"].iloc[0])
            w_rmse_tmp = float(df_tmp.query("split == 'Wall Test (Cross-Target)' and model == '63-ch Coherent 2nd-Nyq (Main)'")["rmse_cm"].iloc[0])
        wiener_sens.append(
            {
                "reg_floor": float(rf),
                "reg_rel": float(rr),
                "metal_oos_cf": float(oos_tmp["coherence_factor_after"]),
                "metal_oos_phase_rms_rad": float(oos_tmp["total_phase_rms_after_rad"]),
                "metal_test_rmse_cm": m_rmse_tmp,
                "wall_test_rmse_cm": w_rmse_tmp,
            }
        )

    # Also check within-target Wall Cal -> Wall Test as auxiliary comparison
    dw_model_wall = build_direct_wave_model(
        aligned_empty_specs=empty_info["al_per_row_specs"],
        wiener_filters=cal_wall["wiener_filters"],
        t_dw_ref_s=cal_wall["t_dw_ref_s"],
        tau0_sys_s=cal_wall["tau0_sys_s"],
        freqs=freqs,
        band=BAND_WORK,
        template_indices=cal_wall["empty_template_indices"],
    )
    ranging_wall_within = evaluate_ranging_suite(
        datasets={"Wall Test (Within-Target)": wall_test_al},
        calibration_bundle={
            **cal_wall,
            **dw_model_wall,
        },
        dw_model=dw_model_wall,
    )

    # Verify pipeline roundtrip on a sample group
    loaded_bundle = load_calibration_bundle(bundle_path)
    raw_sig, _ = load_group_aligned_cycles(wall_test[0]["row_files"], q_mode="auto")
    prep = preprocess_group_signals(raw_sig, loaded_bundle, dw_mode="svd")
    assert prep["spec_clean"].shape == (63, len(freqs))
    assert prep["time_clean"].shape == (63, NP)

    # 5b. Near-to-Far extrapolation blind test & blind-peak coherence efficiency (Task A.1)
    metal_all_al = sorted(
        metal_cal_al + metal_test_al,
        key=lambda pair: (float(pair[0]["distance_m"]), int(pair[0]["data_index"])),
    )
    wall_all_al = sorted(
        wall_cal_al + wall_test_al,
        key=lambda pair: (float(pair[0]["distance_m"]), int(pair[0]["data_index"])),
    )
    metal_near10_al = metal_all_al[:10]
    metal_far10_al = metal_all_al[-10:]
    wall_far10_al = wall_all_al[-10:]

    cal_near10 = calibrate_channels(
        cal_groups=[g for g, _ in metal_near10_al],
        empty_records=empty_records,
        ref_empty_info=empty_info,
        per_row_align=True,
        cal_aligned_specs=[sp for _, sp in metal_near10_al],
    )
    dw_near10 = build_direct_wave_model(
        aligned_empty_specs=empty_info["al_per_row_specs"],
        wiener_filters=cal_near10["wiener_filters"],
        t_dw_ref_s=cal_near10["t_dw_ref_s"],
        tau0_sys_s=cal_near10["tau0_sys_s"],
        freqs=freqs,
        band=BAND_WORK,
        template_indices=cal_near10["empty_template_indices"],
    )
    oos_extrap_metal_far10 = evaluate_calibration_oos(metal_far10_al, cal_near10)
    oos_extrap_wall_far10 = evaluate_calibration_oos(wall_far10_al, cal_near10)
    rng_extrap = evaluate_ranging_suite(
        datasets={
            "Metal Far-10 Extrap": metal_far10_al,
            "Wall Far-10 Extrap": wall_far10_al,
        },
        calibration_bundle={**cal_near10, **dw_near10},
        dw_model=dw_near10,
    )
    df_extrap_sum = pd.DataFrame(rng_extrap["summary"])

    def _extract_main_rng_row(split_lbl: str) -> dict[str, float]:
        row = df_extrap_sum[
            (df_extrap_sum["split"] == split_lbl)
            & (df_extrap_sum["model"] == "63-ch Coherent 2nd-Nyq (Main)")
        ].iloc[0]
        return {
            "mae_cm": float(row["mae_cm"]),
            "rmse_cm": float(row["rmse_cm"]),
            "max_abs_cm": float(row["max_abs_cm"]),
            "bias_cm": float(row["bias_cm"]),
        }

    from common import eval_coherent_2nd_nyquist as _eval_coh_blind

    _, _, rho_m_blind = get_tx_rx_positions_m(0.0)
    blind_coh_summary: dict[str, Any] = {}
    for split_lbl, recs_split in (
        ("Metal Test", metal_test_al),
        ("Wall Test (Cross-Target)", wall_test_al),
    ):
        eta_svd_list: list[float] = []
        eta_sub_list: list[float] = []
        for grp_b, al_sp_b in recs_split:
            c_key = f"{split_lbl}::{grp_b['name']}"
            d_hat_m = float(ranging_res["sample_curves"][c_key]["d_hat_cm"]) / 100.0
            taus_hat = cal_metal["tau0_sys_s"] + np.hypot(rho_m_blind, 2.0 * d_hat_m) / C_LIGHT

            e_svd_b, _, _ = suppress_direct_wave_svd(
                al_sp_b * cal_metal["wiener_filters"],
                dw_model["empty_cal_svd_basis"],
                dw_model["dw_window_bounds_s"],
                k_svd=1,
                freqs=freqs,
                band=BAND_WORK,
            )
            mf_svd_b = matched_filter_analytic(e_svd_b, freqs=freqs, band=BAND_WORK, upsample=4)
            ca_svd = _eval_coh_blind(mf_svd_b, upsample=4, tau_s=taus_hat)
            eta_svd_list.append(
                float(
                    np.abs(np.sum(cal_metal["channel_weights"] * ca_svd))
                    / (np.sum(cal_metal["channel_weights"] * np.abs(ca_svd)) + 1e-12)
                )
            )

            diff_sub_b = (al_sp_b - cal_metal["D_spec"]) * cal_metal["wiener_filters"]
            mf_sub_b = matched_filter_analytic(diff_sub_b, freqs=freqs, band=BAND_WORK, upsample=4)
            ca_sub = _eval_coh_blind(mf_sub_b, upsample=4, tau_s=taus_hat)
            eta_sub_list.append(
                float(
                    np.abs(np.sum(cal_metal["channel_weights"] * ca_sub))
                    / (np.sum(cal_metal["channel_weights"] * np.abs(ca_sub)) + 1e-12)
                )
            )

        blind_coh_summary[split_lbl] = {
            "n_groups": len(eta_svd_list),
            "blind_peak_eta_coh_mean": float(np.mean(eta_svd_list)),
            "blind_peak_eta_coh_std": float(np.std(eta_svd_list)),
            "blind_peak_eta_coh_min": float(np.min(eta_svd_list)),
            "blind_peak_eta_coh_template_sub_mean": float(np.mean(eta_sub_list)),
        }

    # 6. Export figures
    _plot_empty_alignment(empty_info, out_dir / "fig1_1_empty_alignment_ablation.png")
    _plot_calibration_heatmaps_and_channels(
        cal_metal, oos_metal, metal_test_al[0], out_dir / "fig1_2_calibration_heatmaps_and_channels.png"
    )
    _plot_tau0_and_wiener(cal_metal, out_dir / "fig1_3_tau0_regression_and_wiener.png")
    _plot_direct_wave_suppression(
        wall_cal_al[0], wall_test_al[-1], cal_metal, dw_model, dw_eval_metal, dw_eval_wall,
        out_dir / "fig1_4_direct_wave_suppression.png",
    )
    _plot_ranging_results(ranging_res, out_dir / "fig1_5_ranging_focusing_and_errors.png")

    def _strip_arrays(d: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in d.items() if not isinstance(v, np.ndarray)}

    # 7. Save JSON summary
    summary_json = {
        "empty_reference": {
            "selected_ref_name": f"data{empty_info['best_ref_idx'] + 1}",
            "selected_ref_idx": int(empty_info["best_ref_idx"]),
            "raw_dw_peak_ns": float(empty_info["t_dw_raw_s"] * 1e9),
            "canonical_dw_peak_ns": float(cal_metal["t_dw_ref_s"][cal_metal["ref_ch_id"]] * 1e9),
            "canon_shift_ns": float(empty_info["canon_shift_s"] * 1e9),
            "global_2nd_nyq_mean_nonref_all_db": float(empty_info["mean_nonref_all_2nd_db"][empty_info["best_ref_idx"]]),
            "global_1st_nyq_mean_nonref_all_db": float(empty_info["mean_nonref_all_1st_db"][empty_info["best_ref_idx"]]),
            "global_1st_nyq_env_mean_nonref_all_db": float(empty_info["mean_nonref_all_1st_env_db"][empty_info["best_ref_idx"]]),
            "per_row_2nd_nyq_mean_nonref_all_db": float(empty_info["mean_nonref_per_row_db"]),
            "template_indices": cal_metal["empty_template_indices"],
        },
        "splits": {
            "metal_cal": [g["name"] for g in metal_cal],
            "metal_test": [g["name"] for g in metal_test],
            "wall_cal": [g["name"] for g in wall_cal],
            "wall_test": [g["name"] for g in wall_test],
        },
        "calibration": {
            "ref_ch_id": int(cal_metal["ref_ch_id"]),
            "ref_rk": [4, 3],
            "tau0_init_s": float(cal_metal["tau0_init_s"]),
            "tau0_init_ns": float(cal_metal["tau0_init_s"] * 1e9),
            "tau0_sys_s": float(cal_metal["tau0_sys_s"]),
            "tau0_sys_ns": float(cal_metal["tau0_sys_s"] * 1e9),
            "tau0_sys_std_s": float(cal_metal["tau0_sys_std_s"]),
            "tau0_sys_std_ns": float(cal_metal["tau0_sys_std_s"] * 1e9),
            "tau0_sys_m": float(cal_metal["tau0_sys_s"] * C_LIGHT),
            "tau0_rel_to_dw_ns": float((cal_metal["tau0_sys_s"] - cal_metal["t_dw_ref_s"][cal_metal["ref_ch_id"]]) * 1e9),
            "tau0_slope_c_mps": float(cal_metal["tau0_slope_c_mps"]),
            "tau0_c_rel_err_pct": float((cal_metal["tau0_slope_c_mps"] - C_LIGHT) / C_LIGHT * 100.0),
            "tau0_fit_r2": float(cal_metal["tau0_fit_r2"]),
            "phi0_stats": cal_metal["phi0_stats"],
            "wiener_max_abs": float(np.max(np.abs(cal_metal["wiener_filters"]))),
            "taper_hz": float(cal_metal.get("taper_hz", 50.0e6)),
            "metrics_in_sample": cal_metal["metrics_in_sample"],
            "metrics_oos_metal_test": _strip_arrays(oos_metal),
            "metrics_oos_wall_test": _strip_arrays(oos_wall),
            "cross_target_consistency": {
                "wall_tau0_sys_ns": float(cal_wall["tau0_sys_s"] * 1e9),
                "gain_correlation_metal_vs_wall": gain_corr_mw,
                "median_phase_diff_rad": phase_diff_mw_rad,
            },
        },
        "direct_wave_suppression": {
            "primary_method": "Method B (SVD K=1, Main)",
            "dw_window_bounds_ref_ns": [float(x * 1e9) for x in dw_model["dw_window_bounds_s"][cal_metal["ref_ch_id"]]],
            "dw_window_max_hi_ns": float(np.max(dw_model["dw_window_bounds_s"][:, 1]) * 1e9),
            "empty_svd_far_clutter": empty_svd_far_clutter,
            "metal_test": dw_eval_metal["summary"],
            "wall_all": dw_eval_wall["summary"],
        },
        "hardware_internal_ghost": hardware_ghost_stats,
        "causal_feeder_deghosting": {
            "calibration_only_params": _strip_arrays(deghost_cal),
            "oos_evaluation": evaluate_p1_deghosting_oos(
                datasets={
                    "Metal Cal": metal_cal_al,
                    "Metal Test": metal_test_al,
                    "Wall Cal (Cross-Target)": wall_cal_al,
                    "Wall Test (Cross-Target)": wall_test_al,
                },
                calibration_bundle=bundle,
                dw_model=dw_model,
                deghost_filters=deghost_cal["deghost_filters"],
            ),
        },
        "ranging_63ch_speed_of_light_check": sol_63ch,
        "sensitivity_analysis": {
            "fsp_thresh": fsp_sens,
            "wiener_regularization": wiener_sens,
        },
        "packet_consistency_sample": {
            "n_checked": len(pkt_diags),
            "anomalous_groups": [d for d in pkt_diags if d["packet_rel_diff"] > 0.10],
            "normal_min_pct": float(min(d["packet_rel_diff"] for d in pkt_diags if d["packet_rel_diff"] <= 0.10) * 100.0),
            "normal_max_pct": float(max(d["packet_rel_diff"] for d in pkt_diags if d["packet_rel_diff"] <= 0.10) * 100.0),
        },
        "ranging_summary": ranging_res["summary"],
        "ranging_wall_within_target": ranging_wall_within["summary"],
        "extrapolation_and_blind_coh": {
            "near_cal_split": {
                "n_groups": len(metal_near10_al),
                "distance_range_cm": [
                    float(metal_near10_al[0][0]["distance_m"] * 100.0),
                    float(metal_near10_al[-1][0]["distance_m"] * 100.0),
                ],
                "groups": [g["name"] for g, _ in metal_near10_al],
                "tau0_sys_ns": float(cal_near10["tau0_sys_s"] * 1e9),
                "tau0_sys_std_ns": float(cal_near10["tau0_sys_std_s"] * 1e9),
            },
            "metal_far10_extrap": {
                "n_groups": len(metal_far10_al),
                "distance_range_cm": [
                    float(metal_far10_al[0][0]["distance_m"] * 100.0),
                    float(metal_far10_al[-1][0]["distance_m"] * 100.0),
                ],
                "groups": [g["name"] for g, _ in metal_far10_al],
                "oos_phase_rms_rad": float(oos_extrap_metal_far10["total_phase_rms_after_rad"]),
                "oos_eta_coh": float(oos_extrap_metal_far10["coherence_factor_after"]),
                "oos_nonlinear_phase_rms_rad": float(oos_extrap_metal_far10["nonlinear_phase_rms_after_rad"]),
                "main_ranging": _extract_main_rng_row("Metal Far-10 Extrap"),
            },
            "wall_far10_extrap": {
                "n_groups": len(wall_far10_al),
                "distance_range_cm": [
                    float(wall_far10_al[0][0]["distance_m"] * 100.0),
                    float(wall_far10_al[-1][0]["distance_m"] * 100.0),
                ],
                "groups": [g["name"] for g, _ in wall_far10_al],
                "oos_phase_rms_rad": float(oos_extrap_wall_far10["total_phase_rms_after_rad"]),
                "oos_eta_coh": float(oos_extrap_wall_far10["coherence_factor_after"]),
                "oos_nonlinear_phase_rms_rad": float(oos_extrap_wall_far10["nonlinear_phase_rms_after_rad"]),
                "main_ranging": _extract_main_rng_row("Wall Far-10 Extrap"),
            },
            "main_model_blind_peak_eta_coh": blind_coh_summary,
        },
    }
    with open(out_dir / "calibration_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2, ensure_ascii=False)

    print("=== Problem 1 Completed Successfully ===")
    print(f"Selected Reference Empty Record: data{empty_info['best_ref_idx']+1} "
          f"(global 2nd-Nyq={empty_info['mean_nonref_all_2nd_db'][empty_info['best_ref_idx']]:.2f} dB, "
          f"per-row 2nd-Nyq={empty_info['mean_nonref_per_row_db']:.2f} dB)")
    print(f"tau0_sys = {cal_metal['tau0_sys_s']*1e9:.4f} +/- {cal_metal['tau0_sys_std_s']*1e9:.4f} ns "
          f"(c_fit={cal_metal['tau0_slope_c_mps']:.0f} m/s, err={(cal_metal['tau0_slope_c_mps']-C_LIGHT)/C_LIGHT*100:+.3f}%)")
    print("Calibration OOS metrics (Metal Test):", _strip_arrays(oos_metal))
    print("Calibration OOS metrics (Wall Test):", _strip_arrays(oos_wall))
    print("Hardware internal ghost (+29 cm):", hardware_ghost_stats)
    print("\n--- Direct-Wave Suppression (Wall All) ---")
    for k, v in dw_eval_wall["summary"].items():
        print(
            f"  {k:26s}: DWSR={v['dwsr_db_mean']:5.2f} dB, EarlyResid={v['early_resid_pct_mean']:5.2f}%, "
            f"TCR={v['tcr_db_mean']:+5.2f} dB, SL_vs_Sub={v['sidelobe_vs_sub_db_mean']:+5.2f} dB, "
            f"LateNoise={v['late_noise_vs_sub_db_mean']:+5.2f} dB"
        )
    print("\n--- Ranging Summary ---")
    df_sum = pd.DataFrame(ranging_res["summary"])
    print(df_sum.to_string(index=False))

    return summary_json


if __name__ == "__main__":
    run_all()
