"""Problem 1.2: Direct-Wave Suppression via Calibrated Template Subtraction & Early-Window SVD."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from common import (
    BAND_WORK,
    C_LIGHT,
    NP,
    N_RX_CHANNELS,
    TS,
    band_mask,
    get_pos_freqs,
    get_tx_rx_positions_m,
    matched_filter_analytic,
)

from .pipeline import mf_to_pos_spec


def build_direct_wave_model(
    aligned_empty_specs: np.ndarray,
    wiener_filters: np.ndarray,
    t_dw_ref_s: np.ndarray,
    tau0_sys_s: float,
    freqs: np.ndarray | None = None,
    band: tuple[float, float] = BAND_WORK,
    template_indices: Sequence[int] | None = None,
    svd_indices: Sequence[int] | None = None,
    k_max: int = 2,
    dw_left_ns: float = 1.1,
    dw_right_ns: float = 0.95,
    min_target_guard_m: float = 0.35,
    guard_margin_ns: float = 1.0,
) -> dict[str, Any]:
    """Calibrate empty-field records with `W_i(f_D)` and construct DW template + SVD subspace basis.

    The early direct-wave window `Omega_dw` for channel `i` is bounded on the right by
    `min(t_dw_i + dw_right_ns, tau_guard_i - guard_margin_ns)` where `tau_guard_i` is the
    earliest expected reflection from a target at `min_target_guard_m` (~35 cm), ensuring
    near-target echoes never leak into the subspace fit.
    """
    if freqs is None:
        freqs = get_pos_freqs()
    m_cnt = aligned_empty_specs.shape[0]
    if template_indices is None:
        template_indices = list(range(2, m_cnt)) if m_cnt >= 10 else list(range(m_cnt))
    if svd_indices is None:
        svd_indices = list(template_indices)

    empty_cal_specs = aligned_empty_specs * wiener_filters[None, :, :]
    empty_cal_template_spec = empty_cal_specs[list(template_indices)].mean(axis=0)

    # Compute analytic MF signals (M, 63, NP) for SVD subspace construction
    empty_cal_mf = matched_filter_analytic(
        empty_cal_specs[list(svd_indices)], freqs=freqs, band=band, upsample=1
    )
    n_svd_vecs = empty_cal_mf.shape[0]
    k_use = min(int(k_max), n_svd_vecs)

    _, _, rho_m = get_tx_rx_positions_m(0.0)
    tau_guard_i = tau0_sys_s + np.hypot(rho_m, 2.0 * min_target_guard_m) / C_LIGHT

    dw_window_bounds_s = np.zeros((N_RX_CHANNELS, 2), dtype=np.float64)
    svd_basis = np.zeros((N_RX_CHANNELS, NP, k_use), dtype=np.complex128)
    singular_values = np.zeros((N_RX_CHANNELS, min(NP, n_svd_vecs)), dtype=np.float64)

    for ch in range(N_RX_CHANNELS):
        t_lo = float(t_dw_ref_s[ch] - dw_left_ns * 1e-9)
        t_hi_nominal = float(t_dw_ref_s[ch] + dw_right_ns * 1e-9)
        t_hi_guard = float(tau_guard_i[ch] - guard_margin_ns * 1e-9)
        t_hi = max(float(t_dw_ref_s[ch] + 0.55e-9), min(t_hi_nominal, t_hi_guard))
        dw_window_bounds_s[ch, 0] = t_lo
        dw_window_bounds_s[ch, 1] = t_hi

        mat = empty_cal_mf[:, ch, :].T  # (NP, M_svd)
        u_mat, s_vals, _ = np.linalg.svd(mat, full_matrices=False)
        svd_basis[ch] = u_mat[:, :k_use]
        singular_values[ch, : len(s_vals)] = s_vals

    return {
        "empty_cal_specs": empty_cal_specs,
        "empty_cal_template_spec": empty_cal_template_spec,
        "empty_cal_svd_basis": svd_basis,
        "dw_window_bounds_s": dw_window_bounds_s,
        "svd_singular_values": singular_values,
        "template_indices": list(template_indices),
        "svd_indices": list(svd_indices),
    }


def suppress_direct_wave_sub(
    spec_cal: np.ndarray,
    empty_cal_template_spec: np.ndarray,
) -> np.ndarray:
    """Method A: Calibrated empty-field coherent template subtraction."""
    return spec_cal - empty_cal_template_spec


def suppress_direct_wave_svd(
    spec_cal: np.ndarray,
    svd_basis: np.ndarray,
    dw_window_bounds_s: np.ndarray,
    k_svd: int = 2,
    freqs: np.ndarray | None = None,
    band: tuple[float, float] = BAND_WORK,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Method B: Early-window low-rank subspace projection in the analytic MF domain.

    Fits projection coefficients `c_i` strictly inside `Omega_dw = [t_lo_i, t_hi_i]`
    via least squares `||P_Omega(y_i^MF - U_{i,K} c_i)||_2^2`, then subtracts `U_{i,K} c_i`
    across the full period and inverts back to positive spectrum `spec_clean`.

    Returns `(spec_clean, mf_clean_upsample1, coeffs)`.
    """
    if freqs is None:
        freqs = get_pos_freqs()
    k_use = min(int(k_svd), svd_basis.shape[2])
    if k_use < 1:
        raise ValueError(f"k_svd must be >= 1, got {k_svd}")

    mf_cal = matched_filter_analytic(spec_cal, freqs=freqs, band=band, upsample=1)
    t_axis = np.arange(NP, dtype=np.float64) * TS

    mf_clean = np.empty_like(mf_cal)
    coeffs = np.zeros((N_RX_CHANNELS, k_use), dtype=np.complex128)

    for ch in range(N_RX_CHANNELS):
        t_lo, t_hi = dw_window_bounds_s[ch]
        w_mask = (t_axis >= t_lo) & (t_axis <= t_hi)
        u_full = svd_basis[ch, :, :k_use]
        u_win = u_full[w_mask, :]
        y_win = mf_cal[ch, w_mask]
        c_hat, _, _, _ = np.linalg.lstsq(u_win, y_win, rcond=None)
        coeffs[ch] = c_hat
        mf_clean[ch] = mf_cal[ch] - u_full @ c_hat

    spec_clean = mf_to_pos_spec(mf_clean, freqs=freqs, band=band)
    return spec_clean, mf_clean, coeffs


def evaluate_direct_wave_suppression(
    aligned_records: Sequence[tuple[dict[str, Any], np.ndarray]],
    wiener_filters: np.ndarray,
    dw_model: dict[str, Any],
    tau0_sys_s: float,
    ref_ch_id: int,
    freqs: np.ndarray | None = None,
    band: tuple[float, float] = BAND_WORK,
    upsample: int = 4,
) -> dict[str, Any]:
    """Evaluate Raw vs Method A (`sub`) vs Method B (`svd K=1, 2`) on DW suppression & target preservation.

    Metrics per method:
      - `dwsr_db`: `10 * log10(E_dw_before / E_dw_after)` inside `Omega_dw` across all 63 channels
      - `early_resid_pct`: `100 * sqrt(E_dw_after / E_dw_before)` (%)
      - `tcr_db`: `20 * log10(max|target_echo_ref| / max|dw_residual_ref|)`
      - `target_preserv_pct`: ratio of target peak amplitude vs Method A (`%`)
    """
    if freqs is None:
        freqs = get_pos_freqs()
    _, _, rho_m = get_tx_rx_positions_m(0.0)
    t_up = np.arange(NP * upsample, dtype=np.float64) * (TS / upsample)

    bounds = dw_model["dw_window_bounds_s"]
    dw_masks_up = (t_up[None, :] >= bounds[:, 0:1]) & (t_up[None, :] <= bounds[:, 1:2])

    template_cal = dw_model["empty_cal_template_spec"]
    svd_basis = dw_model["empty_cal_svd_basis"]

    modes = [
        ("Raw (Calibrated)", "raw", 0),
        ("Method A (Template Sub)", "sub", 0),
        ("Method B (SVD K=1)", "svd", 1),
        ("Method B (SVD K=2)", "svd", 2),
    ]

    summary: dict[str, dict[str, float]] = {}
    per_group_records: list[dict[str, Any]] = []

    # First collect Method A target peaks as preservation reference
    sub_target_peaks: list[float] = []
    for grp, al_spec in aligned_records:
        y_cal = al_spec * wiener_filters
        e_sub = suppress_direct_wave_sub(y_cal, template_cal)
        mf_sub = matched_filter_analytic(e_sub, freqs=freqs, band=band, upsample=upsample)
        tau_t = tau0_sys_s + float(np.hypot(rho_m[ref_ch_id], 2.0 * grp["distance_m"])) / C_LIGHT
        w_tgt = np.abs(t_up - tau_t) <= 0.8e-9
        sub_target_peaks.append(float(np.max(np.abs(mf_sub[ref_ch_id, w_tgt]))))

    for mode_label, mode_key, k_svd in modes:
        dwsrs, early_pcts, tcrs, preservs = [], [], [], []
        for idx, (grp, al_spec) in enumerate(aligned_records):
            y_cal = al_spec * wiener_filters
            mf_raw = matched_filter_analytic(y_cal, freqs=freqs, band=band, upsample=upsample)
            e_dw_orig = float(np.sum(np.abs(mf_raw[dw_masks_up]) ** 2))

            if mode_key == "raw":
                mf_out = mf_raw
            elif mode_key == "sub":
                e_spec = suppress_direct_wave_sub(y_cal, template_cal)
                mf_out = matched_filter_analytic(e_spec, freqs=freqs, band=band, upsample=upsample)
            else:
                e_spec, _, _ = suppress_direct_wave_svd(
                    y_cal, svd_basis, bounds, k_svd=k_svd, freqs=freqs, band=band
                )
                mf_out = matched_filter_analytic(e_spec, freqs=freqs, band=band, upsample=upsample)

            e_dw_after = float(np.sum(np.abs(mf_out[dw_masks_up]) ** 2))
            dwsr = 10.0 * np.log10(max(e_dw_orig, 1e-30) / max(e_dw_after, 1e-30))
            early_pct = 100.0 * np.sqrt(max(e_dw_after, 0.0) / max(e_dw_orig, 1e-30))

            tau_t = tau0_sys_s + float(np.hypot(rho_m[ref_ch_id], 2.0 * grp["distance_m"])) / C_LIGHT
            w_tgt = np.abs(t_up - tau_t) <= 0.8e-9
            w_dw_ref = dw_masks_up[ref_ch_id]
            tgt_pk = float(np.max(np.abs(mf_out[ref_ch_id, w_tgt])))
            dw_pk_ref = float(np.max(np.abs(mf_out[ref_ch_id, w_dw_ref])))
            tcr = 20.0 * np.log10(max(tgt_pk, 1e-12) / max(dw_pk_ref, 1e-12))
            preserv = 100.0 * tgt_pk / max(sub_target_peaks[idx], 1e-12)

            dwsrs.append(dwsr)
            early_pcts.append(early_pct)
            tcrs.append(tcr)
            preservs.append(preserv)
            per_group_records.append(
                {
                    "group": grp["name"],
                    "distance_cm": grp["distance_m"] * 100.0,
                    "method": mode_label,
                    "dwsr_db": dwsr,
                    "early_resid_pct": early_pct,
                    "tcr_db": tcr,
                    "target_preserv_pct": preserv,
                }
            )

        summary[mode_label] = {
            "dwsr_db_mean": float(np.mean(dwsrs)),
            "dwsr_db_min": float(np.min(dwsrs)),
            "early_resid_pct_mean": float(np.mean(early_pcts)),
            "tcr_db_mean": float(np.mean(tcrs)),
            "target_preserv_pct_mean": float(np.mean(preservs)),
        }

    tcr_sub = summary["Method A (Template Sub)"]["tcr_db_mean"]
    for stats in summary.values():
        stats["tcr_gain_vs_sub_db"] = stats["tcr_db_mean"] - tcr_sub

    return {"summary": summary, "per_group": per_group_records}
