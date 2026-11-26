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
    evaluate_empty_field_reference,
    export_calibration_table_csv,
    make_stratified_split,
)
from problem1.direct_wave import (  # noqa: E402
    build_direct_wave_model,
    evaluate_direct_wave_suppression,
    suppress_direct_wave_svd,
)
from problem1.pipeline import (  # noqa: E402
    align_mf_dw_gated,
    load_calibration_bundle,
    preprocess_group_signals,
    save_calibration_bundle,
)
from problem1.ranging import evaluate_ranging_suite  # noqa: E402


def _configure_matplotlib() -> None:
    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 150
    plt.rcParams["savefig.dpi"] = 300


def _aligned_loader(
    groups: list[dict[str, Any]],
    ref_empty_spec: np.ndarray,
    t_dw_ref_s: np.ndarray,
    freqs: np.ndarray,
    per_row: bool = True,
) -> list[tuple[dict[str, Any], np.ndarray]]:
    out: list[tuple[dict[str, Any], np.ndarray]] = []
    for grp in groups:
        sig, _ = load_group_aligned_cycles(grp["row_files"], q_mode="auto")
        al_spec, _ = align_mf_dw_gated(
            rfft_pos_freq(sig), ref_empty_spec, t_dw_ref_s, freqs=freqs, per_row=per_row
        )
        out.append((grp, al_spec))
    return out


def _plot_empty_alignment(empty_info: dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

    # Panel A: Pairwise 2nd-Nyquist full-array residual matrix
    mat = empty_info["pairwise_all_2nd_db"].copy()
    np.fill_diagonal(mat, np.nan)
    im = axes[0].imshow(mat, cmap="viridis_r", vmin=-36, vmax=-2)
    axes[0].set_title("空场两两对齐残差矩阵 (2nd-Nyq, dB)")
    axes[0].set_xlabel("目标组索引 (data1~data10)")
    axes[0].set_ylabel("参考组索引 (data1~data10)")
    axes[0].set_xticks(range(10), [f"d{i+1}" for i in range(10)])
    axes[0].set_yticks(range(10), [f"d{i+1}" for i in range(10)])
    best_idx = empty_info["best_ref_idx"]
    axes[0].axhline(best_idx, color="#ff5252", lw=1.2, ls="--", alpha=0.8)
    cbar = fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)
    cbar.set_label("残差 (dB)")

    # Panel B: Mean non-reference residual by reference choice
    x = np.arange(1, 11)
    axes[1].plot(x, empty_info["mean_nonref_all_1st_env_db"], "o--", label="1st-Nyq (仅群延时)", color="#d95f02")
    axes[1].plot(x, empty_info["mean_nonref_all_1st_db"], "s--", label="1st-Nyq (常规相干)", color="#7570b3")
    axes[1].plot(x, empty_info["mean_nonref_all_2nd_db"], "^-", lw=2, label="2nd-Nyq (全局对齐)", color="#1b9e77")
    axes[1].axhline(
        empty_info["mean_nonref_per_row_db"],
        color="#e7298a",
        lw=2,
        ls="-.",
        label=f"2nd-Nyq 分行时钟对齐 ({empty_info['mean_nonref_per_row_db']:.2f} dB)",
    )
    axes[1].axvline(best_idx + 1, color="gray", ls=":", lw=1.2)
    axes[1].set_title("不同参考空场记录的平均对齐残差")
    axes[1].set_xlabel("参考记录编号 (data1~data10)")
    axes[1].set_ylabel("全阵列带内残差均值 (dB)")
    axes[1].set_xticks(x, [f"d{i}" for i in x])
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)

    # Panel C: Per-row board clock skew relative to Row 4 across empty data1..data10
    dt_rel_ps = (empty_info["dt_rows_empty_s"] - empty_info["dt_rows_empty_s"][:, 3:4]) * 1e12
    # Unwrap modulo TP
    dt_rel_ps = ((dt_rel_ps + 500e3) % 1000e3) - 500e3
    for r_idx in (0, 1, 2, 4, 5, 6, 7):
        axes[2].plot(x, dt_rel_ps[:, r_idx], "o-", ms=4, label=f"Row {r_idx+1}")
    axes[2].set_title("空场采集期间各行接收板相对 Row 4 时钟漂移")
    axes[2].set_xlabel("空场记录编号 (15:40 → 15:51)")
    axes[2].set_ylabel("相对 Row 4 时延漂移 (ps)")
    axes[2].set_xticks(x, [f"d{i}" for i in x])
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(ncol=2, fontsize=7.5)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_calibration_heatmaps_and_channels(
    cal_res: dict[str, Any],
    sample_group: tuple[dict[str, Any], np.ndarray],
    out_path: Path,
) -> None:
    table = get_channel_table()
    freqs = cal_res["freqs"]
    mask = band_mask(freqs, cal_res["band_work"])
    f_ghz = freqs[mask] / 1e9

    # Build 8x16 staggered grid maps (NaN for unpopulated grid cells & Tx)
    def to_grid(vals: np.ndarray) -> np.ndarray:
        grid = np.full((N_ROWS, N_GRID_COLS), np.nan, dtype=np.float64)
        for ch in table:
            grid[ch.row_idx, ch.grid_col - 1] = vals[ch.ch_id]
        return grid

    fig = plt.figure(figsize=(15.5, 9.2))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.05], hspace=0.34, wspace=0.28)

    # Top row: 3 heatmaps across 8x16 staggered array
    panels = [
        (to_grid(cal_res["delta_tau_s"] * 1e12), "通道时延差 $\\Delta\\tau_i$ 分布 (ps)", "coolwarm", (-130, 130)),
        (to_grid(cal_res["gain_mean"]), "带内平均幅度增益比 $\\bar{G}_i$", "viridis", (0.35, 1.25)),
        (to_grid(cal_res["phase_resid_rms_rad"]), "非线性剩余相位 RMS $\\psi_{i,\\mathrm{rms}}$ (rad)", "magma", (0.0, 0.22)),
    ]
    for col, (grid, title, cmap, (vmin, vmax)) in enumerate(panels):
        ax = fig.add_subplot(gs[0, col])
        cmap_obj = plt.get_cmap(cmap).copy()
        cmap_obj.set_bad(color="#eeeeee")
        im = ax.imshow(grid, cmap=cmap_obj, vmin=vmin, vmax=vmax, aspect="auto")
        ax.plot(7, 3, marker="*", color="red", markersize=11, label="Tx (4,4)")
        ax.set_title(title)
        ax.set_xlabel("交错网格列号 (1~16)")
        ax.set_ylabel("阵列行号 (1~8)")
        ax.set_xticks(range(0, 16, 2), [str(i + 1) for i in range(0, 16, 2)])
        ax.set_yticks(range(8), [str(i + 1) for i in range(8)])
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Bottom row: Representative abnormal channels vs reference (before vs after calibration)
    rep_specs = [
        ("Row4 k=3 (参考)", channel_id_from_rk(4, 3), "#222222"),
        ("Row4 k=7 (低增益)", channel_id_from_rk(4, 7), "#e41a1c"),
        ("Row8 k=2 (大时延)", channel_id_from_rk(8, 2), "#377eb8"),
        ("Row8 k=6 (弱响应)", channel_id_from_rk(8, 6), "#4daf4a"),
        ("Row8 k=7 (极弱通道)", channel_id_from_rk(8, 7), "#984ea3"),
    ]
    H_hat = cal_res["H_hat"]
    W = cal_res["wiener_filters"]
    H_after = H_hat * W

    ax_amp = fig.add_subplot(gs[1, 0])
    ax_ph = fig.add_subplot(gs[1, 1])
    ax_wf = fig.add_subplot(gs[1, 2])

    for label, cid, col in rep_specs:
        ax_amp.plot(f_ghz, np.abs(H_hat[cid, mask]), ls="--", lw=1.3, color=col, alpha=0.65, label=f"{label} 校准前")
        ax_amp.plot(f_ghz, np.abs(H_after[cid, mask]), ls="-", lw=1.8, color=col, label=f"{label} 校准后" if cid != rep_specs[0][1] else None)

        ph_before = np.unwrap(np.angle(H_hat[cid, mask]))
        ph_after = np.angle(H_after[cid, mask])
        ax_ph.plot(f_ghz, ph_before, ls="--", lw=1.3, color=col, alpha=0.65)
        ax_ph.plot(f_ghz, ph_after, ls="-", lw=1.8, color=col, label=label)

    ax_amp.set_title("代表性通道带内幅频响应 (虚线=校准前, 实线=校准后)")
    ax_amp.set_xlabel("数字频率 $f_D$ (GHz)")
    ax_amp.set_ylabel("相对幅度增益 $|H|$")
    ax_amp.grid(True, alpha=0.3)
    ax_amp.legend(fontsize=6.8, ncol=2)

    ax_ph.set_title("代表性通道带内相频响应 (虚线=校准前, 实线=校准后)")
    ax_ph.set_xlabel("数字频率 $f_D$ (GHz)")
    ax_ph.set_ylabel("相位 (rad)")
    ax_ph.grid(True, alpha=0.3)
    ax_ph.legend(fontsize=7.5)

    # Panel 6: Time-domain normalized MF waveforms aligned to theoretical tau_i(d_m)
    grp, al_spec = sample_group
    _, _, rho_m = get_tx_rx_positions_m(0.0)
    r_i = np.hypot(rho_m, 2.0 * float(grp["distance_m"]))
    tau_i = cal_res["tau0_sys_s"] + r_i / C_LIGHT
    diff_raw = al_spec - cal_res["D_spec"]
    diff_cal = diff_raw * W
    mf_raw = matched_filter_analytic(diff_raw, freqs=freqs, band=cal_res["band_work"], upsample=8)
    mf_cal = matched_filter_analytic(diff_cal, freqs=freqs, band=cal_res["band_work"], upsample=8)
    t_grid = np.arange(NP * 8) * (TS / 8.0)
    dt_ns = np.linspace(-1.5, 1.5, 121)

    for label, cid, col in rep_specs:
        # Evaluate real part after 2nd-Nyquist demodulation around tau_i[cid]
        t_eval = tau_i[cid] + dt_ns * 1e-9
        # Simple linear/cubic via common.eval_coherent_2nd_nyquist
        from common import eval_coherent_2nd_nyquist

        w_raw = eval_coherent_2nd_nyquist(mf_raw[cid], upsample=8, tau_s=t_eval)
        w_cal = eval_coherent_2nd_nyquist(mf_cal[cid], upsample=8, tau_s=t_eval)
        norm_r = np.max(np.abs(w_raw)) + 1e-12
        norm_c = np.max(np.abs(w_cal)) + 1e-12
        ax_wf.plot(dt_ns, np.real(w_raw) / norm_r, ls="--", lw=1.1, color=col, alpha=0.55)
        ax_wf.plot(dt_ns, np.real(w_cal) / norm_c, ls="-", lw=1.8, color=col, label=label)

    ax_wf.axvline(0.0, color="k", ls=":", lw=1.0)
    ax_wf.set_title(f"校准前后几何对齐脉压实部波形 ({grp['name']})")
    ax_wf.set_xlabel("相对理论到达时刻偏移 $t - \\tau_i(d_m)$ (ns)")
    ax_wf.set_ylabel("归一化相干实部幅值")
    ax_wf.grid(True, alpha=0.3)
    ax_wf.legend(fontsize=7.5)

    fig.savefig(out_path)
    plt.close(fig)


def _plot_tau0_and_wiener(cal_res: dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.8))

    # Left: Linear regression tau_ref^(m) vs R_ref(d_m)
    r_m = cal_res["r_ref_cal_m"]
    tau_ns = cal_res["tau_ref_obs_s"] * 1e9
    tau0_ns = cal_res["tau0_sys_s"] * 1e9
    r_line = np.linspace(r_m.min() - 0.08, r_m.max() + 0.08, 100)
    axes[0].scatter(r_m, tau_ns, color="#1f78b4", s=55, zorder=5, label="金属板实测主回波峰 $\\tau_{\\mathrm{ref}}^{(m)}$")
    axes[0].plot(
        r_line,
        tau0_ns + (r_line / C_LIGHT) * 1e9,
        "r-",
        lw=2.0,
        label=(
            f"物理回归 $\\tau_0 + R_{{\\mathrm{{ref}}}}/c$\n"
            f"$\\tau_{{0,\\mathrm{{sys}}}} = {tau0_ns:.4f} \\pm {cal_res['tau0_sys_std_s']*1e9:.4f}$ ns\n"
            f"$c_{{\\mathrm{{fit}}}} = {cal_res['tau0_slope_c_mps']/1e8:.4f}\\times 10^8$ m/s ($R^2={cal_res['tau0_fit_r2']:.5f}$)"
        ),
    )
    axes[0].set_title("参考通道系统绝对零偏 $\\tau_{0,\\mathrm{sys}}$ 标定回归")
    axes[0].set_xlabel("参照通道理论双程几何路径 $R_{\\mathrm{ref}}(d_m)$ (m)")
    axes[0].set_ylabel("实测主回波到达时刻 $\\tau_{\\mathrm{ref}}^{(m)}$ (ns)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8.5)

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
        ("Row8 k=7 (极弱+正则限幅)", channel_id_from_rk(8, 7), "#984ea3"),
    ]
    axes[1].plot(f_ghz, taper, "k:", lw=1.5, label="带边升余弦渐变窗 $T(f_D)$")
    for lbl, cid, col in show_chs:
        axes[1].plot(f_ghz, np.abs(W[cid]), lw=1.8, color=col, label=lbl)
    axes[1].axvline(0.35, color="gray", ls="--", lw=0.9)
    axes[1].axvline(1.65, color="gray", ls="--", lw=0.9)
    axes[1].set_title("自适应正则化 Wiener 逆滤波幅频响应 $|W_i(f_D)|$")
    axes[1].set_xlabel("数字频率 $f_D$ (GHz)")
    axes[1].set_ylabel("逆滤波器增益 $|W_i(f_D)|$")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)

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
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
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
        e_svd2, _, _ = suppress_direct_wave_svd(y_cal, svd_basis, bounds, k_svd=2, freqs=freqs, band=band)

        for lbl, spec_x, col, ls in [
            ("校准后原始信号", y_cal, "#7f7f7f", "-"),
            ("方案 A: 直接空场相减", e_sub, "#ff7f00", "--"),
            ("方案 B: 早时 SVD (K=1)", e_svd1, "#377eb8", "-."),
            ("方案 B: 早时 SVD (K=2)", e_svd2, "#e41a1c", "-"),
        ]:
            mf = matched_filter_analytic(spec_x[ref_ch : ref_ch + 1], freqs=freqs, band=band, upsample=4)[0]
            db = 20.0 * np.log10(np.maximum(np.abs(mf[win_plot]), 1e5) / np.max(np.abs(mf[win_plot]) + 1e-12))
            # Normalize to Raw DW peak so suppression dB is directly readable!
            if lbl == "校准后原始信号":
                ref_pk = np.max(np.abs(mf[win_plot]))
            db = 20.0 * np.log10(np.maximum(np.abs(mf[win_plot]), 1e5) / ref_pk)
            ax.plot(t_ns[win_plot], db, color=col, ls=ls, lw=1.7, label=lbl)

        ax.axvspan(bounds[ref_ch, 0] * 1e9, bounds[ref_ch, 1] * 1e9, color="#ffcccc", alpha=0.35, label="早时窗 $\\Omega_{\\mathrm{dw}}$")
        _, _, rho_m = get_tx_rx_positions_m(0.0)
        t_tgt_ns = (cal_res["tau0_sys_s"] + np.hypot(rho_m[ref_ch], 2.0 * grp["distance_m"]) / C_LIGHT) * 1e9
        ax.axvline(t_tgt_ns, color="green", ls=":", lw=1.5, label=f"理论主回波 ({t_tgt_ns:.2f} ns)")
        ax.set_title(f"{title_pfx} 直射波抑制对比 (Row4 k=3)")
        ax.set_xlabel("规范时间 $t$ (ns)")
        ax.set_ylabel("相对原始直波峰值幅度 (dB)")
        ax.set_ylim(-55, 3)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.3, loc="lower right")

    # Panel C: Quantitative DWSR & TCR comparison bars
    methods = ["Method A (Template Sub)", "Method B (SVD K=1)", "Method B (SVD K=2)"]
    short_names = ["方案A\n(模板相减)", "方案B\n(SVD K=1)", "方案B\n(SVD K=2)"]
    x = np.arange(len(methods))
    w = 0.20
    m_dwsr = [dw_eval_metal["summary"][m]["dwsr_db_mean"] for m in methods]
    w_dwsr = [dw_eval_wall["summary"][m]["dwsr_db_mean"] for m in methods]
    m_tcr = [dw_eval_metal["summary"][m]["tcr_db_mean"] for m in methods]
    w_tcr = [dw_eval_wall["summary"][m]["tcr_db_mean"] for m in methods]

    axes[2].bar(x - 1.5 * w, m_dwsr, width=w, label="金属板 DWSR (dB)", color="#1b9e77")
    axes[2].bar(x - 0.5 * w, w_dwsr, width=w, label="墙体 DWSR (dB)", color="#66a61e")
    axes[2].bar(x + 0.5 * w, m_tcr, width=w, label="金属板 TCR (dB)", color="#7570b3")
    axes[2].bar(x + 1.5 * w, w_tcr, width=w, label="墙体 TCR (dB)", color="#e7298a")
    for xi, vals in enumerate(zip(m_dwsr, w_dwsr, m_tcr, w_tcr)):
        for off, val in zip([-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w], vals):
            axes[2].text(xi + off, val + 0.6, f"{val:.1f}", ha="center", va="bottom", fontsize=7)
    axes[2].set_title("直射波抑制比 (DWSR) 与信杂比 (TCR) 对比")
    axes[2].set_xticks(x, short_names)
    axes[2].set_ylabel("分贝 (dB)")
    axes[2].set_ylim(0, 44)
    axes[2].grid(True, axis="y", alpha=0.3)
    axes[2].legend(fontsize=7.5)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_ranging_results(ranging_res: dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.8))
    curves = ranging_res["sample_curves"]

    # Panel A: Representative focusing curves on a near Wall test record (44cm: 1st-Nyq vs 2nd-Nyq + front vs back peak)
    wall_keys = [k for k in curves if k.startswith("Wall Test")]
    sample_key = wall_keys[0] if wall_keys else next(iter(curves))
    c_obj = curves[sample_key]
    dg = c_obj["d_grid_cm"]
    axes[0].plot(dg, c_obj["J_single_cal"] / np.max(c_obj["J_single_cal"]), ":", lw=1.4, color="#999999", label="单通道 (Row4 k=3)")
    axes[0].plot(dg, c_obj["J_1st_nyq"] / np.max(c_obj["J_1st_nyq"]), "-.", lw=1.4, color="#7570b3", label="63通道 1st-Nyq 相干")
    axes[0].plot(dg, c_obj["J_incoh"] / np.max(c_obj["J_incoh"]), "--", lw=1.5, color="#ff7f00", label="63通道非相干叠加")
    axes[0].plot(dg, c_obj["J_coh"] / np.max(c_obj["J_coh"]), "-", lw=2.1, color="#e41a1c", label="63通道 2nd-Nyq 相干聚焦")
    axes[0].axvline(c_obj["true_cm"], color="green", ls="--", lw=1.5, label=f"真值 {c_obj['true_cm']:.1f} cm (预测 {c_obj['d_hat_cm']:.2f} cm)")
    axes[0].set_title(f"墙体聚焦能量谱与首峰判别 ({sample_key.split('::')[-1]})")
    axes[0].set_xlabel("候选垂直距离 $d$ (cm)")
    axes[0].set_ylabel("归一化聚焦能量")
    axes[0].set_xlim(32, 160)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=7.3)

    # Panel B: Predicted vs True distance across all splits (Main model)
    df_det = pd.DataFrame(ranging_res["details"])
    main_df = df_det[df_det["model"] == "63-ch Coherent 2nd-Nyq (Main)"]
    split_styles = [
        ("Metal Cal", "o", "#1b9e77", "金属板 校准集 (n=10)"),
        ("Metal Test", "s", "#377eb8", "金属板 检验集 (n=10)"),
        ("Wall Cal (Cross-Target)", "^", "#ff7f00", "墙体 跨目标校准组 (n=10)"),
        ("Wall Test (Cross-Target)", "D", "#e41a1c", "墙体 跨目标检验集 (n=10)"),
    ]
    d_line = np.linspace(38, 126, 100)
    axes[1].plot(d_line, d_line, "k--", lw=1.2, label="理想零误差线 ($\\hat{d}=d$)")
    for sp, mk, col, lbl in split_styles:
        sub = main_df[main_df["split"] == sp]
        if len(sub) > 0:
            axes[1].scatter(sub["distance_true_cm"], sub["distance_pred_cm"], marker=mk, color=col, s=48, alpha=0.9, label=lbl)
    axes[1].set_title("主模型预测距离 vs 实测真值 (含跨目标泛化)")
    axes[1].set_xlabel("真实垂直距离 $d$ (cm)")
    axes[1].set_ylabel("模型估计距离 $\\hat{d}$ (cm)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=7.5)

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
    short_m = ["单通道\n未校准", "单通道\n校准", "63通道\n一区相干", "63通道\n非相干", "Huber\nWLS-TOA", "63通道\n二区相干"]
    x = np.arange(len(models))
    bw = 0.36
    m_rmse = [float(df_sum[(df_sum["split"] == "Metal Test") & (df_sum["model"] == m)]["rmse_cm"].iloc[0]) for m in models]
    w_rmse = [float(df_sum[(df_sum["split"] == "Wall Test (Cross-Target)") & (df_sum["model"] == m)]["rmse_cm"].iloc[0]) for m in models]
    axes[2].bar(x - bw / 2, m_rmse, width=bw, color="#377eb8", label="金属板检验集 RMSE")
    axes[2].bar(x + bw / 2, w_rmse, width=bw, color="#e41a1c", label="墙体跨目标检验集 RMSE")
    for xi, (mv, wv) in enumerate(zip(m_rmse, w_rmse)):
        axes[2].text(xi - bw / 2, mv + 0.05, f"{mv:.2f}", ha="center", va="bottom", fontsize=7)
        axes[2].text(xi + bw / 2, wv + 0.05, f"{wv:.2f}", ha="center", va="bottom", fontsize=7)
    axes[2].set_title("检验集测距模型消融对比 (RMSE, cm)")
    axes[2].set_xticks(x, short_m, fontsize=8)
    axes[2].set_ylabel("均方根误差 RMSE (cm)")
    axes[2].grid(True, axis="y", alpha=0.3)
    axes[2].legend(fontsize=8)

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

    # Save reusable bundle BEFORE evaluation so we can also test pipeline roundtrip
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
        "channel_weights": cal_metal["channel_weights"],
        "delta_tau_s": cal_metal["delta_tau_s"],
        "gain_mean": cal_metal["gain_mean"],
        "phase_resid_rms_rad": cal_metal["phase_resid_rms_rad"],
        "empty_cal_template_spec": dw_model["empty_cal_template_spec"],
        "empty_cal_svd_basis": dw_model["empty_cal_svd_basis"],
        "dw_window_bounds_s": dw_model["dw_window_bounds_s"],
    }
    bundle_path = save_calibration_bundle(bundle, out_dir / "calibration_bundle.npz")

    # Load all test & cross-target records aligned to ref_empty_spec
    ref_spec = cal_metal["ref_empty_spec"]
    t_dw_ref = cal_metal["t_dw_ref_s"]
    metal_cal_al = list(zip(metal_cal, cal_metal["aligned_cal_specs"]))
    metal_test_al = _aligned_loader(metal_test, ref_spec, t_dw_ref, freqs, per_row=True)
    wall_cal_al = list(zip(wall_cal, cal_wall["aligned_cal_specs"]))
    wall_test_al = _aligned_loader(wall_test, ref_spec, t_dw_ref, freqs, per_row=True)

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

    # 6. Export figures
    _plot_empty_alignment(empty_info, out_dir / "fig1_1_empty_alignment_ablation.png")
    _plot_calibration_heatmaps_and_channels(cal_metal, metal_test_al[0], out_dir / "fig1_2_calibration_heatmaps_and_channels.png")
    _plot_tau0_and_wiener(cal_metal, out_dir / "fig1_3_tau0_regression_and_wiener.png")
    _plot_direct_wave_suppression(
        wall_cal_al[0], wall_test_al[-1], cal_metal, dw_model, dw_eval_metal, dw_eval_wall,
        out_dir / "fig1_4_direct_wave_suppression.png",
    )
    _plot_ranging_results(ranging_res, out_dir / "fig1_5_ranging_focusing_and_errors.png")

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
            "metrics": cal_metal["metrics"],
            "cross_target_consistency": {
                "wall_tau0_sys_ns": float(cal_wall["tau0_sys_s"] * 1e9),
                "gain_correlation_metal_vs_wall": gain_corr_mw,
                "median_phase_diff_rad": phase_diff_mw_rad,
            },
        },
        "direct_wave_suppression": {
            "dw_window_bounds_ref_ns": [float(x * 1e9) for x in dw_model["dw_window_bounds_s"][cal_metal["ref_ch_id"]]],
            "dw_window_max_hi_ns": float(np.max(dw_model["dw_window_bounds_s"][:, 1]) * 1e9),
            "metal_test": dw_eval_metal["summary"],
            "wall_all": dw_eval_wall["summary"],
        },
        "ranging_summary": ranging_res["summary"],
        "ranging_wall_within_target": ranging_wall_within["summary"],
    }
    with open(out_dir / "calibration_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2, ensure_ascii=False)

    print("=== Problem 1 Completed Successfully ===")
    print(f"Selected Reference Empty Record: data{empty_info['best_ref_idx']+1} "
          f"(global 2nd-Nyq={empty_info['mean_nonref_all_2nd_db'][empty_info['best_ref_idx']]:.2f} dB, "
          f"per-row 2nd-Nyq={empty_info['mean_nonref_per_row_db']:.2f} dB)")
    print(f"tau0_sys = {cal_metal['tau0_sys_s']*1e9:.4f} +/- {cal_metal['tau0_sys_std_s']*1e9:.4f} ns "
          f"(c_fit={cal_metal['tau0_slope_c_mps']:.0f} m/s, err={(cal_metal['tau0_slope_c_mps']-C_LIGHT)/C_LIGHT*100:+.3f}%)")
    print("Calibration metrics:", cal_metal["metrics"])
    print("\n--- Direct-Wave Suppression (Wall All) ---")
    for k, v in dw_eval_wall["summary"].items():
        print(f"  {k:24s}: DWSR={v['dwsr_db_mean']:5.2f} dB, EarlyResid={v['early_resid_pct_mean']:5.2f}%, TCR={v['tcr_db_mean']:+5.2f} dB")
    print("\n--- Ranging Summary ---")
    df_sum = pd.DataFrame(ranging_res["summary"])
    print(df_sum.to_string(index=False))

    return summary_json


if __name__ == "__main__":
    run_all()
