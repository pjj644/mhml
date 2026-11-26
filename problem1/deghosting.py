"""Calibration-only causal minimum-phase +114 cm RF feeder de-ghosting filter.

Estimates the shared coaxial-feeder round-trip delay `Delta_tau_114` (~7.60 ns / +114 cm)
and 63-channel complex reflection coefficients `alpha_i` strictly from Problem 1's
10 odd metal-plate calibration records (zero test-set, wall, or imaging-data leakage).
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from common import (
    BAND_WORK,
    C_LIGHT,
    FS,
    NP,
    N_ROWS,
    N_RX_CHANNELS,
    TS,
    eval_coherent_2nd_nyquist,
    get_pos_freqs,
    get_row_rx_indices,
    get_tx_rx_positions_m,
    matched_filter_analytic,
)

from .calibration import raised_cosine_band_taper


def build_causal_deghost_filter(
    alpha_63: np.ndarray,
    dtau_s: float | np.ndarray,
    freqs: np.ndarray | None = None,
    band: tuple[float, float] = BAND_WORK,
    taper_hz: float = 50.0e6,
) -> np.ndarray:
    """Build per-channel 2nd-Nyquist causal minimum-phase inverse filter `W_dg,i(f_D)`.

    For a causal single-bounce RF feeder model in the 2nd Nyquist zone:
        H_dg,i(f_D) = 1 + alpha_i * exp(+1j * 2*pi * (fs - f_D) * dtau_i),   |alpha_i| < 1,
    all poles of `1 / H_dg,i` lie strictly inside the unit circle (causal & BIBO stable).
    Outside `band`, a smooth raised-cosine blend returns `W_dg,i(f_D)` continuously to
    `1.0 + 0.0j` so out-of-band noise is never amplified and DC / Nyquist bins remain
    strictly real-valued.
    """
    if freqs is None:
        freqs = get_pos_freqs()
    alpha = np.asarray(alpha_63, dtype=np.complex128)
    if alpha.ndim != 1:
        raise ValueError(f"Expected 1D alpha array, got shape {alpha.shape}")
    max_abs = float(np.max(np.abs(alpha)))
    if max_abs >= 1.0:
        raise ValueError(
            f"Minimum-phase stability violated: max|alpha_i| = {max_abs:.4f} >= 1.0"
        )

    dt_arr = np.asarray(dtau_s, dtype=np.float64)
    if dt_arr.ndim == 0:
        dt_col = np.full((alpha.shape[0], 1), float(dt_arr), dtype=np.float64)
    else:
        if dt_arr.shape != alpha.shape:
            raise ValueError(f"dtau_s shape {dt_arr.shape} must match alpha shape {alpha.shape}")
        dt_col = dt_arr[:, None]

    taper = raised_cosine_band_taper(freqs, band=band, taper_hz=taper_hz)
    phase_delay = np.exp(1j * 2.0 * np.pi * (FS - freqs[None, :]) * dt_col)
    h_dg = 1.0 + alpha[:, None] * phase_delay
    w_raw = 1.0 / h_dg
    w_dg = 1.0 + taper[None, :] * (w_raw - 1.0)

    # Preserve exact real-valued DC (f=0) and Nyquist (f=fs/2) bins under irfft
    if freqs.size > 0 and freqs[0] == 0.0:
        w_dg[:, 0] = 1.0 + 0.0j
    if freqs.size > 1 and np.isclose(freqs[-1], 0.5 * FS):
        w_dg[:, -1] = 1.0 + 0.0j
    return w_dg


def apply_causal_deghosting(
    spec_clean: np.ndarray,
    deghost_filters: np.ndarray,
) -> np.ndarray:
    """Apply causal feeder de-ghosting filter `(63, 2001)` to `(..., 63, 2001)` spectra."""
    sp = np.asarray(spec_clean, dtype=np.complex128)
    wf = np.asarray(deghost_filters, dtype=np.complex128)
    out = sp * wf
    if out.shape[-1] > 0:
        out[..., 0] = np.real(out[..., 0]) + 0.0j
    if out.shape[-1] > 1:
        out[..., -1] = np.real(out[..., -1]) + 0.0j
    return out


def calibrate_feeder_deghosting(
    cal_records: Sequence[tuple[dict[str, Any], np.ndarray]],
    calibration_bundle: dict[str, Any],
    dw_model: dict[str, Any],
    dtau_search_ns: tuple[float, float] = (7.0, 8.2),
    n_delay_grid: int = 241,
    upsample: int = 8,
    taper_hz: float = 50.0e6,
    max_alpha_clip: float = 0.95,
) -> dict[str, Any]:
    """Estimate shared feeder delay `Delta_tau_114` and 63-ch complex `alpha_i` from P1 calibration plates ONLY.

    Zero-leakage design: `cal_records` must be exclusively the P1 known-distance metal calibration
    split (`metal_cal`, 10 odd plates). Neither held-out test records, wall records, nor P2/P3
    imaging data are ever touched.
    """
    from .direct_wave import suppress_direct_wave_svd

    if len(cal_records) < 2:
        raise ValueError(f"Need at least 2 calibration records, got {len(cal_records)}")

    freqs = np.asarray(calibration_bundle["freqs"], dtype=np.float64)
    band = tuple(float(x) for x in calibration_bundle["band_work"])
    W = np.asarray(calibration_bundle["wiener_filters"], dtype=np.complex128)
    w_ch = np.asarray(calibration_bundle["channel_weights"], dtype=np.float64)
    tau0_sys_s = float(calibration_bundle["tau0_sys_s"])
    svd_basis = np.asarray(dw_model["empty_cal_svd_basis"], dtype=np.complex128)
    dw_bounds = np.asarray(dw_model["dw_window_bounds_s"], dtype=np.float64)
    _, _, rho_m = get_tx_rx_positions_m(0.0)

    m_cnt = len(cal_records)
    mf_list: list[np.ndarray] = []
    tau_main_mat = np.zeros((m_cnt, N_RX_CHANNELS), dtype=np.float64)

    for m, (grp, al_spec) in enumerate(cal_records):
        y_cal = al_spec * W
        e_sp, _, _ = suppress_direct_wave_svd(
            y_cal, svd_basis, dw_bounds, k_svd=1, freqs=freqs, band=band
        )
        mf = matched_filter_analytic(e_sp, freqs=freqs, band=band, upsample=upsample)
        mf_list.append(mf)
        d_m = float(grp["distance_m"])
        r_i = np.hypot(rho_m, 2.0 * d_m)
        tau_main_mat[m] = tau0_sys_s + r_i / C_LIGHT

    dt_grid_s = np.linspace(
        dtau_search_ns[0] * 1e-9, dtau_search_ns[1] * 1e-9, int(n_delay_grid), dtype=np.float64
    )
    ratios = np.zeros((m_cnt, N_RX_CHANNELS, dt_grid_s.size), dtype=np.complex128)
    for m in range(m_cnt):
        z0 = eval_coherent_2nd_nyquist(mf_list[m], upsample=upsample, tau_s=tau_main_mat[m])
        t_eval = tau_main_mat[m][:, None] + dt_grid_s[None, :]
        z1 = eval_coherent_2nd_nyquist(mf_list[m], upsample=upsample, tau_s=t_eval)
        ratios[m] = z1 / (z0[:, None] + 1e-30)

    mean_r = np.mean(ratios, axis=0)  # (63, n_dt)
    obj = np.sum(w_ch[:, None] * (np.abs(mean_r) ** 2), axis=0)
    idx_best = int(np.argmax(obj))
    dtau_s = float(dt_grid_s[idx_best])

    r_best = ratios[:, :, idx_best]  # (m_cnt, 63)
    # Robust componentwise complex median guards against isolated room-multipath outliers
    alpha_est = np.median(np.real(r_best), axis=0) + 1j * np.median(np.imag(r_best), axis=0)
    abs_alpha = np.abs(alpha_est)
    if np.any(abs_alpha >= max_alpha_clip):
        scale = np.where(abs_alpha >= max_alpha_clip, max_alpha_clip / np.maximum(abs_alpha, 1e-30), 1.0)
        alpha_est = alpha_est * scale
        abs_alpha = np.abs(alpha_est)

    unit_r = r_best / np.maximum(np.abs(r_best), 1e-30)
    phase_coh = np.abs(np.mean(unit_r, axis=0))
    amp_coh = np.abs(np.mean(r_best, axis=0)) / np.maximum(np.mean(np.abs(r_best), axis=0), 1e-30)

    w_dg = build_causal_deghost_filter(
        alpha_est, dtau_s=dtau_s, freqs=freqs, band=band, taper_hz=taper_hz
    )

    per_row_summary = []
    for r in range(1, N_ROWS + 1):
        cids = get_row_rx_indices(r)
        per_row_summary.append(
            {
                "row": r,
                "alpha_abs_median": float(np.median(abs_alpha[cids])),
                "alpha_abs_mean": float(np.mean(abs_alpha[cids])),
                "phase_coh_median": float(np.median(phase_coh[cids])),
            }
        )

    return {
        "n_cal_records": m_cnt,
        "cal_record_names": [str(g["name"]) for g, _ in cal_records],
        "dtau_s": dtau_s,
        "dtau_ns": dtau_s * 1e9,
        "delta_d_cm": 0.5 * dtau_s * C_LIGHT * 100.0,
        "alpha": alpha_est,
        "phase_coh": phase_coh,
        "amp_coh": amp_coh,
        "deghost_filters": w_dg,
        "alpha_abs_min": float(np.min(abs_alpha)),
        "alpha_abs_median": float(np.median(abs_alpha)),
        "alpha_abs_max": float(np.max(abs_alpha)),
        "minimum_phase_stable": bool(np.all(abs_alpha < 1.0)),
        "phase_coh_min": float(np.min(phase_coh)),
        "phase_coh_p10": float(np.percentile(phase_coh, 10.0)),
        "phase_coh_median": float(np.median(phase_coh)),
        "phase_coh_p90": float(np.percentile(phase_coh, 90.0)),
        "filter_gain_min": float(np.min(np.abs(w_dg))),
        "filter_gain_max": float(np.max(np.abs(w_dg))),
        "per_row_summary": per_row_summary,
    }


def evaluate_p1_deghosting_oos(
    datasets: dict[str, Sequence[tuple[dict[str, Any], np.ndarray]]],
    calibration_bundle: dict[str, Any],
    dw_model: dict[str, Any],
    deghost_filters: np.ndarray,
    d_min_m: float = 0.32,
    d_max_m: float = 1.60,
    d_step_m: float = 0.0005,
    upsample: int = 4,
) -> dict[str, Any]:
    """Apples-to-apples P1 OOS comparison: Baseline vs Calibration-Only Causal De-ghosting."""
    from .direct_wave import suppress_direct_wave_svd
    from .ranging import coherent_mirror_focusing

    freqs = np.asarray(calibration_bundle["freqs"], dtype=np.float64)
    band = tuple(float(x) for x in calibration_bundle["band_work"])
    W = np.asarray(calibration_bundle["wiener_filters"], dtype=np.complex128)
    w_ch = np.asarray(calibration_bundle["channel_weights"], dtype=np.float64)
    tau0_sys_s = float(calibration_bundle["tau0_sys_s"])
    svd_basis = np.asarray(dw_model["empty_cal_svd_basis"], dtype=np.complex128)
    dw_bounds = np.asarray(dw_model["dw_window_bounds_s"], dtype=np.float64)
    _, _, rho_m = get_tx_rx_positions_m(0.0)

    d_grid_rng = np.arange(d_min_m, d_max_m + 0.5 * d_step_m, d_step_m, dtype=np.float64)
    d_grid_wide = np.arange(0.32, 2.805, 0.002, dtype=np.float64)
    t_up = np.arange(NP * upsample, dtype=np.float64) * (TS / upsample)
    late_mask = (t_up >= 500.0e-9) & (t_up <= 900.0e-9)

    results: dict[str, Any] = {}
    for split_name, records in datasets.items():
        base_errs, dg_errs = [], []
        base_g114, dg_g114 = [], []
        base_g29, dg_g29 = [], []
        pres_ratios, late_deltas_db = [], []

        for grp, al_spec in records:
            y_cal = al_spec * W
            e_base, _, _ = suppress_direct_wave_svd(
                y_cal, svd_basis, dw_bounds, k_svd=1, freqs=freqs, band=band
            )
            e_dg = apply_causal_deghosting(e_base, deghost_filters)

            mf_base = matched_filter_analytic(e_base, freqs=freqs, band=band, upsample=upsample)
            mf_dg = matched_filter_analytic(e_dg, freqs=freqs, band=band, upsample=upsample)

            d_true_m = float(grp["distance_m"])
            foc_b = coherent_mirror_focusing(
                mf_base, rho_m, tau0_sys_s, w_ch, d_grid_rng, upsample=upsample, first_significant_peak=True
            )
            foc_d = coherent_mirror_focusing(
                mf_dg, rho_m, tau0_sys_s, w_ch, d_grid_rng, upsample=upsample, first_significant_peak=True
            )
            base_errs.append((foc_b["d_hat_m"] - d_true_m) * 100.0)
            dg_errs.append((foc_d["d_hat_m"] - d_true_m) * 100.0)

            r_i = np.hypot(rho_m, 2.0 * d_true_m)
            tau_i = tau0_sys_s + r_i / C_LIGHT
            z_b = eval_coherent_2nd_nyquist(mf_base, upsample=upsample, tau_s=tau_i)
            z_d = eval_coherent_2nd_nyquist(mf_dg, upsample=upsample, tau_s=tau_i)
            pres_ratios.append(float(np.abs(np.sum(w_ch * z_d)) / max(np.abs(np.sum(w_ch * z_b)), 1e-30)))

            n_b = float(np.sqrt(np.mean(np.abs(mf_base[:, late_mask]) ** 2)))
            n_d = float(np.sqrt(np.mean(np.abs(mf_dg[:, late_mask]) ** 2)))
            late_deltas_db.append(float(20.0 * np.log10(max(n_d, 1e-30) / max(n_b, 1e-30))))

            for mf_cur, g29_list, g114_list in (
                (mf_base, base_g29, base_g114),
                (mf_dg, dg_g29, dg_g114),
            ):
                fw = coherent_mirror_focusing(
                    mf_cur, rho_m, tau0_sys_s, w_ch, d_grid_wide, upsample=upsample, first_significant_peak=True
                )
                cw = fw["curve"]
                d0_cm = float(fw["d_hat_m"] * 100.0)
                pk0 = float(np.max(cw[np.abs(d_grid_wide * 100.0 - d0_cm) <= 4.0])) + 1e-30
                m29 = (d_grid_wide * 100.0 >= d0_cm + 24.0) & (d_grid_wide * 100.0 <= d0_cm + 35.0)
                m114 = (d_grid_wide * 100.0 >= d0_cm + 106.0) & (d_grid_wide * 100.0 <= d0_cm + 122.0)
                if np.any(m29):
                    g29_list.append(float(np.max(cw[m29]) / pk0 * 100.0))
                if np.any(m114):
                    g114_list.append(float(np.max(cw[m114]) / pk0 * 100.0))

        b_arr = np.asarray(base_errs, dtype=np.float64)
        d_arr = np.asarray(dg_errs, dtype=np.float64)
        g114_b_mean = float(np.mean(base_g114)) if base_g114 else 0.0
        g114_d_mean = float(np.mean(dg_g114)) if dg_g114 else 0.0
        results[split_name] = {
            "baseline": {
                "rmse_cm": float(np.sqrt(np.mean(b_arr**2))),
                "mae_cm": float(np.mean(np.abs(b_arr))),
                "bias_cm": float(np.mean(b_arr)),
                "ghost_114cm_pct": g114_b_mean,
                "ghost_29cm_pct": float(np.mean(base_g29)) if base_g29 else 0.0,
            },
            "causal_deghosted": {
                "rmse_cm": float(np.sqrt(np.mean(d_arr**2))),
                "mae_cm": float(np.mean(np.abs(d_arr))),
                "bias_cm": float(np.mean(d_arr)),
                "ghost_114cm_pct": g114_d_mean,
                "ghost_29cm_pct": float(np.mean(dg_g29)) if dg_g29 else 0.0,
                "target_preservation_pct": float(np.mean(pres_ratios) * 100.0),
                "late_noise_delta_db": float(np.mean(late_deltas_db)),
            },
            "ghost_114cm_suppression_db": float(
                20.0 * np.log10(max(g114_d_mean, 1e-12) / max(g114_b_mean, 1e-12))
            ),
        }
    return results
