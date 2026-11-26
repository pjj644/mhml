"""Unit and synthetic physics validation tests for Problem 2 (runs independently of Problem 1)."""

from __future__ import annotations

import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from common.config import BAND_FULL, C_LIGHT, NP
from common.geometry import get_imaging_positions_m, get_row_rx_indices, get_tx_rx_positions_m
from common.signal_model import (
    delay_2nd_nyquist,
    get_lfm_reference_pos_spec,
    get_pos_freqs,
    irfft_from_pos_freq,
)
from problem2.gain_compensation import (
    GainParams,
    compute_agc_range_gain,
    compute_gain_curve,
    evaluate_wall_image_metrics,
    load_gain_params,
    optimize_gain_params,
    save_gain_params,
)
from problem2.imaging_2d import backproject_2d, make_grid_2d, prepare_row_mf_bank
from problem2.wall_fitting import (
    analyze_through_wall_dielectric,
    compare_walls_to_ground_truth,
    compute_through_wall_delay_map_s,
    extract_wall_ridge_points,
    fit_line_ransac_wtls,
)


def synthesize_point_target_dataset(
    target_xyz_cm: tuple[float, float, float] = (60.0, 120.0, 54.5),
    tau0_sys_s: float = 1.25e-9,
    n_groups: int = 33,
) -> np.ndarray:
    """Synthesize `(J, 63, 4000)` exact 2nd-Nyquist echoes for a single point scatterer."""
    freqs = get_pos_freqs()
    s_ref = get_lfm_reference_pos_spec()
    x_positions_m = get_imaging_positions_m(n_groups, scene_type="wall")
    pt = np.asarray(target_xyz_cm, dtype=np.float64) / 100.0

    row4_ids = get_row_rx_indices(4)
    traces = np.zeros((n_groups, 63, NP), dtype=np.float64)
    for j, x_j in enumerate(x_positions_m):
        tx_pos, rx_pos, _ = get_tx_rx_positions_m(float(x_j))
        d_t = float(np.linalg.norm(pt - tx_pos))
        for ch_id in row4_ids:
            d_r = float(np.linalg.norm(pt - rx_pos[ch_id]))
            tau = tau0_sys_s + (d_t + d_r) / C_LIGHT
            amp = 1.0 / max(d_t * d_r, 0.05)
            spec = amp * delay_2nd_nyquist(s_ref, freqs, tau)
            traces[j, ch_id] = irfft_from_pos_freq(spec, n=NP)
    return traces


def synthesize_2d_wall_scene(
    tau0_sys_s: float = 1.20e-9,
    n_groups: int = 33,
    eps_r_wall_a: float = 4.0,
    wall_a_atten: float = 0.35,
    noise_std_rel: float = 0.02,
    seed: int = 123,
) -> np.ndarray:
    """Synthesize `(J, 63, 4000)` 2nd-Nyquist data for tilted Wall A + flat Wall B + dielectric delay.

    Physics modeled:
    - Wall A front surface: (25, 37) -> (106, 56) cm (dense specular facets, directivity along wall normal)
    - Wall A back surface: shifted +10.5 cm along wall normal, weaker amplitude & eps_r delay
    - Wall B front surface: y = 200 cm, x in [-20, 140] cm
    - Through-wall ray crossing: Wall B rays intersecting Wall A incur amplitude attenuation `wall_a_atten`
      and dielectric excess propagation delay `compute_through_wall_delay_map_s(..., eps_r=eps_r_wall_a)`.
    """
    rng = np.random.default_rng(seed)
    freqs = get_pos_freqs()
    s_ref = get_lfm_reference_pos_spec()
    band = (freqs >= BAND_FULL[0]) & (freqs <= BAND_FULL[1])
    x_positions_m = get_imaging_positions_m(n_groups, scene_type="wall")

    # Scatterer points on Wall A front surface (0.5 cm spacing)
    n_a = 165
    t_a = np.linspace(0.0, 1.0, n_a)
    ax0, ay0 = 0.25, 0.37
    ax1, ay1 = 1.06, 0.56
    xa_front = ax0 + t_a * (ax1 - ax0)
    ya_front = ay0 + t_a * (ay1 - ay0)
    wall_len = float(np.hypot(ax1 - ax0, ay1 - ay0))
    nx_a = -(ay1 - ay0) / wall_len
    ny_a = (ax1 - ax0) / wall_len

    # Back surface of Wall A (10.5 cm deeper along normal, lower reflection, internal eps_r delay)
    d_a_m = 0.105
    xa_back = xa_front + d_a_m * nx_a
    ya_back = ya_front + d_a_m * ny_a

    # Scatterer points on Wall B front surface (1 cm spacing across [-20, 140] cm)
    xb_front = np.linspace(-0.20, 1.40, 161)
    yb_front = np.full_like(xb_front, 2.00)

    # Evaluate across rows 3, 4, 5 so cross-row tests also work cleanly
    active_ids = np.concatenate(
        [get_row_rx_indices(3), get_row_rx_indices(4), get_row_rx_indices(5)]
    )
    traces = np.zeros((n_groups, 63, NP), dtype=np.float64)

    for j, x_j in enumerate(x_positions_m):
        tx_pos, rx_pos, _ = get_tx_rx_positions_m(float(x_j))
        rx_sub = rx_pos[active_ids]  # (K_act, 3)

        # Accumulate positive-frequency baseband spectrum directly (vectorized over facets)
        spec_acc = np.zeros((len(active_ids), freqs.size), dtype=np.complex128)

        def _add_facets(
            fx: np.ndarray,
            fy: np.ndarray,
            amp_scale: float,
            n_x: float,
            n_y: float,
            apply_through_wall: bool = False,
            extra_fixed_dt: float = 0.0,
        ) -> None:
            # Facet coordinates placed at each Rx channel z to simulate vertical wall sheets
            for idx_k, ch_z in enumerate(rx_sub[:, 2]):
                fz = np.full_like(fx, ch_z)
                f_xyz = np.stack([fx, fy, fz], axis=1)  # (F, 3)
                d_tx_vec = f_xyz - tx_pos[None, :]
                d_rx_vec = f_xyz - rx_sub[idx_k : idx_k + 1, :]
                d_tx = np.linalg.norm(d_tx_vec, axis=1)
                d_rx = np.linalg.norm(d_rx_vec, axis=1)

                # Specular + finite roughness weight along wall normal
                r_tot = d_tx + d_rx
                # Mirror-like spreading ~ 1 / (r_tot/2)^1.35 * wall reflectivity
                cos_t = np.clip(d_tx_vec[:, 1] / np.maximum(d_tx, 1e-6), 0.0, 1.0)
                cos_r = np.clip(d_rx_vec[:, 1] / np.maximum(d_rx, 1e-6), 0.0, 1.0)
                # Specular angle mismatch relative to normal (n_x, n_y)
                bis_x = d_tx_vec[:, 0] / d_tx + d_rx_vec[:, 0] / d_rx
                bis_y = d_tx_vec[:, 1] / d_tx + d_rx_vec[:, 1] / d_rx
                bis_n = np.hypot(bis_x, bis_y) + 1e-12
                cos_spec = np.clip((bis_x * n_x + bis_y * n_y) / bis_n, 0.0, 1.0)
                spec_gain = cos_spec**8 * (cos_t * cos_r)

                tau = tau0_sys_s + r_tot / C_LIGHT + extra_fixed_dt
                amp = amp_scale * spec_gain / np.maximum(0.5 * r_tot, 0.20) ** 1.35

                if apply_through_wall:
                    tx_rep = np.repeat(tx_pos[None, :], 1, axis=0)
                    rx_rep = rx_sub[idx_k : idx_k + 1, :]
                    dt_wall = compute_through_wall_delay_map_s(
                        f_xyz, tx_rep, rx_rep, eps_r=eps_r_wall_a, smooth_taper=False
                    )[0]
                    tau = tau + dt_wall
                    amp = np.where(dt_wall > 0.0, amp * wall_a_atten, amp)

                # Sum exp(+1j * 2*pi * (FS - f) * tau) over facets
                phases = np.exp(
                    1j * 2.0 * np.pi * (4e9 - freqs[None, band]) * tau[:, None]
                )
                spec_acc[idx_k, band] += np.sum(amp[:, None] * phases, axis=0) * s_ref[band]

        _add_facets(xa_front, ya_front, amp_scale=0.16, n_x=nx_a, n_y=ny_a)
        _add_facets(
            xa_back,
            ya_back,
            amp_scale=0.025,
            n_x=nx_a,
            n_y=ny_a,
            extra_fixed_dt=2.0 * d_a_m * (np.sqrt(eps_r_wall_a) - 1.0) / C_LIGHT,
        )
        _add_facets(
            xb_front,
            yb_front,
            amp_scale=0.045,
            n_x=0.0,
            n_y=1.0,
            apply_through_wall=True,
        )

        td = irfft_from_pos_freq(spec_acc, n=NP)
        traces[j, active_ids] = td

    rms = float(np.sqrt(np.mean(traces[:, active_ids] ** 2)))
    noise = rng.normal(0.0, noise_std_rel * rms, size=traces[:, active_ids].shape)
    traces[:, active_ids] += noise
    return traces


def test_point_target_2nd_vs_1st_nyquist_and_gpu_parity() -> None:
    """Verify exact 2nd-Nyquist focusing (<1 cm), 1st-Nyquist defocus, and GPU/CPU parity."""
    tau0_sys = 1.25e-9
    traces = synthesize_point_target_dataset((60.0, 120.0, 54.5), tau0_sys_s=tau0_sys)
    mf_row4, _, row_w = prepare_row_mf_bank(traces, row=4, upsample=8)
    x_cm, y_cm, _, _ = make_grid_2d(dx_cm=1.0, dy_cm=1.0)

    res_2nd_cpu = backproject_2d(
        mf_row4,
        tau0_sys_s=tau0_sys,
        upsample=8,
        row=4,
        x_cm=x_cm,
        y_cm=y_cm,
        gain_mode="none",
        nyquist_mode="2nd_nyq",
        channel_weights=row_w,
        use_gpu=False,
    )
    iy, ix = np.unravel_index(np.argmax(res_2nd_cpu.I_cf_bp), res_2nd_cpu.I_cf_bp.shape)
    est_x, est_y = float(x_cm[ix]), float(y_cm[iy])
    cf_peak = float(res_2nd_cpu.cf[iy, ix])
    assert abs(est_x - 60.0) <= 1.0, f"Expected x~60 cm, got {est_x}"
    assert abs(est_y - 120.0) <= 1.0, f"Expected y~120 cm, got {est_y}"
    assert cf_peak > 0.90, f"Expected CF > 0.90 at true target, got {cf_peak:.3f}"

    # 1st-Nyquist ablation must lose phase coherence at target
    res_1st = backproject_2d(
        mf_row4,
        tau0_sys_s=tau0_sys,
        upsample=8,
        row=4,
        x_cm=x_cm,
        y_cm=y_cm,
        gain_mode="none",
        nyquist_mode="1st_nyq",
        channel_weights=row_w,
        use_gpu=False,
    )
    assert res_1st.I_cf_bp.max() < 0.35 * res_2nd_cpu.I_cf_bp.max(), (
        "1st-Nyquist ablation should suffer destructive interference relative to 2nd-Nyquist"
    )

    # Verify GPU parity if CUDA is available
    import torch

    if torch.cuda.is_available():
        res_2nd_gpu = backproject_2d(
            mf_row4,
            tau0_sys_s=tau0_sys,
            upsample=8,
            row=4,
            x_cm=x_cm,
            y_cm=y_cm,
            gain_mode="none",
            nyquist_mode="2nd_nyq",
            channel_weights=row_w,
            use_gpu=True,
        )
        rel_diff = np.linalg.norm(res_2nd_gpu.I_cf_bp - res_2nd_cpu.I_cf_bp) / (
            np.linalg.norm(res_2nd_cpu.I_cf_bp) + 1e-18
        )
        assert rel_diff < 1e-6, f"GPU vs CPU mismatch: {rel_diff}"
    print("[PASS] test_point_target_2nd_vs_1st_nyquist_and_gpu_parity")


def test_synthetic_wall_scene_gain_fitting_and_dielectric() -> None:
    """End-to-end synthetic tilted Wall A + flat Wall B + dielectric delay validation."""
    t0 = time.perf_counter()
    tau0_sys = 1.20e-9
    traces = synthesize_2d_wall_scene(tau0_sys_s=tau0_sys, eps_r_wall_a=4.0)
    mf_row4, _, w4 = prepare_row_mf_bank(traces, row=4, upsample=8)
    x_cm, y_cm, _, _ = make_grid_2d(dx_cm=1.0, dy_cm=1.0)

    # Optimize gain parameters on synthetic Wall scene
    def _render_for_opt(cand: GainParams) -> np.ndarray:
        return backproject_2d(
            mf_row4,
            tau0_sys_s=tau0_sys,
            upsample=8,
            row=4,
            x_cm=x_cm,
            y_cm=y_cm,
            gain_mode="physics",
            gain_params=cand,
            channel_weights=w4,
        ).I_cf_bp

    best_params, history = optimize_gain_params(
        _render_for_opt,
        x_cm,
        y_cm,
        gammas=(1.1, 1.35),
        betas_per_m=(0.0, 0.8, 1.3),
        r_cuts_m=(0.75,),
        r_maxs_m=(2.40,),
    )
    assert len(history) == 6
    assert best_params.beta_per_m > 0.0, f"Expected non-zero beta for wall loss, got {best_params}"

    # Verify JSON round-trip
    with tempfile.TemporaryDirectory() as tmpd:
        jpath = save_gain_params(best_params, Path(tmpd) / "gain_params.json", {"top": history[0]})
        loaded = load_gain_params(jpath)
        assert np.isclose(loaded.gamma, best_params.gamma)
        assert np.isclose(loaded.beta_per_m, best_params.beta_per_m)

    # Compare None vs SEC vs AGC vs Physics
    agc_table = compute_agc_range_gain(mf_row4, tau0_sys_s=tau0_sys, upsample=8, fs=4e9)
    res_none = backproject_2d(
        mf_row4, tau0_sys_s=tau0_sys, row=4, x_cm=x_cm, y_cm=y_cm, gain_mode="none", channel_weights=w4
    )
    res_sec = backproject_2d(
        mf_row4,
        tau0_sys_s=tau0_sys,
        row=4,
        x_cm=x_cm,
        y_cm=y_cm,
        gain_mode="sec",
        gain_params=best_params,
        channel_weights=w4,
    )
    res_agc = backproject_2d(
        mf_row4,
        tau0_sys_s=tau0_sys,
        row=4,
        x_cm=x_cm,
        y_cm=y_cm,
        gain_mode="agc",
        gain_params=best_params,
        agc_table=agc_table,
        channel_weights=w4,
    )
    res_phys = backproject_2d(
        mf_row4,
        tau0_sys_s=tau0_sys,
        row=4,
        x_cm=x_cm,
        y_cm=y_cm,
        gain_mode="physics",
        gain_params=best_params,
        channel_weights=w4,
    )

    m_none = evaluate_wall_image_metrics(res_none.I_cf_bp, x_cm, y_cm)
    sl_ref = m_none["sidelobe_A_rel_db"]
    m_sec = evaluate_wall_image_metrics(res_sec.I_cf_bp, x_cm, y_cm, baseline_sidelobe_a_rel_db=sl_ref)
    m_agc = evaluate_wall_image_metrics(res_agc.I_cf_bp, x_cm, y_cm, baseline_sidelobe_a_rel_db=sl_ref)
    m_phys = evaluate_wall_image_metrics(res_phys.I_cf_bp, x_cm, y_cm, baseline_sidelobe_a_rel_db=sl_ref)

    assert m_phys["ba_ratio_peak"] > m_none["ba_ratio_peak"] * 2.0, (
        f"Expected physics gain to raise B/A ratio over No-Gain: {m_phys['ba_ratio_peak']:.3f} vs {m_none['ba_ratio_peak']:.3f}"
    )
    assert m_phys["scr_B_db"] > m_agc["scr_B_db"], (
        f"Expected physics gain SCR ({m_phys['scr_B_db']:.2f}) > AGC ({m_agc['scr_B_db']:.2f})"
    )
    assert m_phys["cnr_B_db"] > m_none["cnr_B_db"], (
        f"Expected physics gain CNR ({m_phys['cnr_B_db']:.2f}) > None ({m_none['cnr_B_db']:.2f})"
    )

    # 1st-Nyquist Wall A ablation check
    res_1st = backproject_2d(
        mf_row4,
        tau0_sys_s=tau0_sys,
        row=4,
        x_cm=x_cm,
        y_cm=y_cm,
        gain_mode="physics",
        gain_params=best_params,
        nyquist_mode="1st_nyq",
        channel_weights=w4,
    )
    m_1st = evaluate_wall_image_metrics(res_1st.I_cf_bp, x_cm, y_cm)
    assert m_1st["peak_A"] < 0.35 * m_phys["peak_A"], (
        f"Expected Wall A to collapse in 1st-Nyquist mode: {m_1st['peak_A']:.3f} vs {m_phys['peak_A']:.3f}"
    )

    # Wall A & B WTLS + RANSAC fitting (unbiased geometric peaks from I_bp_abs)
    xa, ya, wa = extract_wall_ridge_points(
        res_phys.I_bp_abs, x_cm, y_cm, y_range_cm=(25.0, 80.0), x_range_cm=(15.0, 115.0), rel_thresh=0.30
    )
    fit_a = fit_line_ransac_wtls(xa, ya, wa, label="Wall A", inlier_thresh_cm=3.0)

    # Fit Wall B primarily across unoccluded wings + full span so dielectric bump doesn't bias unoccluded y
    xb, yb, wb = extract_wall_ridge_points(
        res_phys.I_bp_abs, x_cm, y_cm, y_range_cm=(185.0, 235.0), x_range_cm=(-15.0, 135.0), rel_thresh=0.25
    )
    fit_b = fit_line_ransac_wtls(xb, yb, wb, label="Wall B", inlier_thresh_cm=3.0)
    cmp_gt = compare_walls_to_ground_truth(fit_a, fit_b)

    assert abs(cmp_gt["wall_a"]["angle_error_deg"]) < 2.0, cmp_gt["wall_a"]
    assert abs(cmp_gt["wall_a"]["mid_normal_offset_cm"]) < 2.5, cmp_gt["wall_a"]
    assert abs(cmp_gt["wall_b"]["mid_y_error_cm"]) < 3.0, cmp_gt["wall_b"]

    # Through-wall dielectric shadow & eps_r estimation
    diel = analyze_through_wall_dielectric(
        res_phys.I_bp_abs, x_cm, y_cm, wall_a_angle_deg=fit_a.angle_deg
    )
    assert diel.shadow_attenuation_db < -3.0, f"Expected shadow attenuation, got {diel.shadow_attenuation_db:.2f} dB"
    assert 2.8 <= diel.eps_r_snell <= 5.2, f"Expected eps_r near 4.0, got {diel.eps_r_snell:.2f}"

    # Cross-row validation (Row 3 & Row 5)
    for row_idx in (3, 5):
        mf_r, _, wr = prepare_row_mf_bank(traces, row=row_idx, upsample=8)
        res_r = backproject_2d(
            mf_r,
            tau0_sys_s=tau0_sys,
            row=row_idx,
            x_cm=x_cm,
            y_cm=y_cm,
            gain_mode="physics",
            gain_params=best_params,
            channel_weights=wr,
        )
        xr, yr, w_r = extract_wall_ridge_points(
            res_r.I_bp_abs, x_cm, y_cm, y_range_cm=(25.0, 80.0), x_range_cm=(15.0, 115.0), rel_thresh=0.30
        )
        fit_r = fit_line_ransac_wtls(xr, yr, w_r, label=f"Wall A Row {row_idx}")
        assert abs(fit_r.angle_deg - fit_a.angle_deg) < 2.0

    dt = time.perf_counter() - t0
    print(
        f"[PASS] test_synthetic_wall_scene_gain_fitting_and_dielectric ({dt:.2f}s): "
        f"Wall A angle={fit_a.angle_deg:.2f} deg (GT 13.20), "
        f"Wall B y={fit_b.intercept_b_cm:.2f} cm, "
        f"eps_r_snell={diel.eps_r_snell:.2f} (planted 4.0), "
        f"B/A none={m_none['ba_ratio_peak']:.3f} -> phys={m_phys['ba_ratio_peak']:.3f}, "
        f"SCR_B={m_phys['scr_B_db']:.1f} dB"
    )


class TestProblem2Synthetic(unittest.TestCase):
    """Unittest wrapper so Problem 2 participates in standard `unittest` discovery."""

    def test_point_target_2nd_vs_1st_nyquist_and_gpu_parity(self) -> None:
        test_point_target_2nd_vs_1st_nyquist_and_gpu_parity()

    def test_synthetic_wall_scene_gain_fitting_and_dielectric(self) -> None:
        test_synthetic_wall_scene_gain_fitting_and_dielectric()


def main() -> None:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestProblem2Synthetic)
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    if not res.wasSuccessful():
        sys.exit(1)
    print("All Problem 2 synthetic tests passed.")


if __name__ == "__main__":
    main()
