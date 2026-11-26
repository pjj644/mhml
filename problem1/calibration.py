"""Problem 1.1: Empty-Field Reference Selection and Joint 63-Channel Calibration."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from common import (
    BAND_WORK,
    C_LIGHT,
    FS,
    NP,
    N_RX_CHANNELS,
    TP,
    TS,
    align_empty_field_group,
    band_mask,
    channel_id_from_rk,
    get_channel_table,
    get_pos_freqs,
    get_tx_rx_positions_m,
    load_group_aligned_cycles,
    matched_filter_analytic,
    rfft_pos_freq,
    shift_2nd_nyquist,
)
from common.alignment import compute_alignment_residual_db

from .pipeline import align_mf_dw_gated


def make_stratified_split(
    groups: Sequence[dict[str, Any]],
    n_cal: int = 10,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically split distance-labeled ranging groups into stratified cal/test sets.

    Groups are sorted ascending by `(distance_m, data_index)` and interleaved evenly so
    both calibration and test sets uniformly cover near, mid, and far target distances.
    """
    sorted_grps = sorted(groups, key=lambda g: (float(g["distance_m"]), int(g["data_index"])))
    n_total = len(sorted_grps)
    if not (1 <= n_cal < n_total):
        raise ValueError(f"Expected 1 <= n_cal < {n_total}, got {n_cal}")

    cal_indices = set(np.round(np.linspace(0, n_total - 1, n_cal)).astype(int).tolist())
    # If n_cal == n_total // 2 (e.g. 10 of 20), alternating 0::2 is exact stratified parity
    if n_cal * 2 == n_total:
        cal_indices = set(range(0, n_total, 2))
    cal_set = [g for idx, g in enumerate(sorted_grps) if idx in cal_indices]
    test_set = [g for idx, g in enumerate(sorted_grps) if idx not in cal_indices]
    return cal_set, test_set


def raised_cosine_band_taper(
    freqs: np.ndarray,
    band: tuple[float, float] = BAND_WORK,
    taper_hz: float = 50.0e6,
) -> np.ndarray:
    """Smooth raised-cosine spectral window inside `band` to suppress Gibbs ringing."""
    f_lo, f_hi = band
    taper = np.zeros_like(freqs, dtype=np.float64)
    in_band = (freqs >= f_lo) & (freqs <= f_hi)
    taper[in_band] = 1.0
    if taper_hz > 0.0:
        lo_ramp = in_band & (freqs < f_lo + taper_hz)
        hi_ramp = in_band & (freqs > f_hi - taper_hz)
        taper[lo_ramp] = 0.5 * (1.0 - np.cos(np.pi * (freqs[lo_ramp] - f_lo) / taper_hz))
        taper[hi_ramp] = 0.5 * (1.0 - np.cos(np.pi * (f_hi - freqs[hi_ramp]) / taper_hz))
    return taper


def evaluate_empty_field_reference(
    empty_records: np.ndarray,
    freqs: np.ndarray | None = None,
    band: tuple[float, float] = BAND_WORK,
    canon_dw_ns: float = 100.0,
    ref_row: int = 4,
    ref_k: int = 3,
) -> dict[str, Any]:
    """Compare all 10 empty-field records as reference and select the optimal canonical reference.

    Evaluates:
      1. Global `common.alignment.align_empty_field_group` in `2nd_nyq`, `1st_nyq`, and `1st_nyq_env`.
      2. MF-gated per-row `2nd_nyq` alignment correcting inter-board clock drift.
    Shifts the winning reference record by a canonical cyclic offset so `ref_ch` direct wave
    sits cleanly at `canon_dw_ns` (avoiding `mod TP` circular wrapping for all targets).
    """
    if freqs is None:
        freqs = get_pos_freqs()
    m_cnt = empty_records.shape[0]
    ref_ch = channel_id_from_rk(ref_row, ref_k)

    pairwise_all_2nd = np.full((m_cnt, m_cnt), -180.0, dtype=np.float64)
    pairwise_dw_2nd = np.full((m_cnt, m_cnt), -180.0, dtype=np.float64)
    mean_nonref_all_2nd = np.zeros(m_cnt, dtype=np.float64)
    mean_nonref_dw_2nd = np.zeros(m_cnt, dtype=np.float64)
    mean_nonref_all_1st = np.zeros(m_cnt, dtype=np.float64)
    mean_nonref_all_1st_env = np.zeros(m_cnt, dtype=np.float64)

    for r_idx in range(m_cnt):
        res_2nd = align_empty_field_group(empty_records, ref_idx=r_idx, mode="2nd_nyq", band=band)
        res_1st = align_empty_field_group(empty_records, ref_idx=r_idx, mode="1st_nyq", band=band)
        res_env = align_empty_field_group(empty_records, ref_idx=r_idx, mode="1st_nyq_env", band=band)
        pairwise_all_2nd[r_idx] = res_2nd["residual_all_db"]
        pairwise_dw_2nd[r_idx] = res_2nd["residual_dw_db"]
        mean_nonref_all_2nd[r_idx] = res_2nd["mean_nonref_all_db"]
        mean_nonref_dw_2nd[r_idx] = res_2nd["mean_nonref_dw_db"]
        mean_nonref_all_1st[r_idx] = res_1st["mean_nonref_all_db"]
        mean_nonref_all_1st_env[r_idx] = res_env["mean_nonref_all_db"]

    best_ref_idx = int(np.argmin(mean_nonref_all_2nd))
    raw_best_spec = rfft_pos_freq(empty_records[best_ref_idx])

    # Apply canonical cyclic offset so ref_ch direct wave sits cleanly at canon_dw_ns
    mf_raw = matched_filter_analytic(
        raw_best_spec[ref_ch : ref_ch + 1], freqs=freqs, band=band, upsample=16
    )[0]
    t_dw_raw_s = float(np.argmax(np.abs(mf_raw)) * (TS / 16.0))
    canon_shift_s = float((t_dw_raw_s - canon_dw_ns * 1e-9) % TP)
    ref_empty_spec = shift_2nd_nyquist(raw_best_spec, freqs, canon_shift_s)

    mf_canon = matched_filter_analytic(ref_empty_spec, freqs=freqs, band=band, upsample=8)
    t_dw_ref_s = np.argmax(np.abs(mf_canon), axis=-1) * (TS / 8.0)

    # Align all 10 records to ref_empty_spec using global vs per-row MF-gated 2nd-Nyq
    empty_specs = rfft_pos_freq(empty_records, axis=-1)
    al_global_specs = np.empty_like(empty_specs)
    al_per_row_specs = np.empty_like(empty_specs)
    dt_rows_empty = np.zeros((m_cnt, 8), dtype=np.float64)
    res_global_db = np.zeros(m_cnt, dtype=np.float64)
    res_per_row_db = np.zeros(m_cnt, dtype=np.float64)

    for m in range(m_cnt):
        al_g, _ = align_mf_dw_gated(
            empty_specs[m], ref_empty_spec, t_dw_ref_s, freqs=freqs, band=band, per_row=False
        )
        al_p, dt_r = align_mf_dw_gated(
            empty_specs[m], ref_empty_spec, t_dw_ref_s, freqs=freqs, band=band, per_row=True
        )
        al_global_specs[m] = al_g
        al_per_row_specs[m] = al_p
        dt_rows_empty[m] = dt_r
        if m == best_ref_idx:
            res_global_db[m] = -180.0
            res_per_row_db[m] = -180.0
        else:
            res_global_db[m] = compute_alignment_residual_db(al_g, ref_empty_spec, freqs=freqs, band=band)
            res_per_row_db[m] = compute_alignment_residual_db(al_p, ref_empty_spec, freqs=freqs, band=band)

    non_ref = np.arange(m_cnt) != best_ref_idx
    return {
        "best_ref_idx": best_ref_idx,
        "t_dw_raw_s": t_dw_raw_s,
        "canon_shift_s": canon_shift_s,
        "ref_empty_spec": ref_empty_spec,
        "t_dw_ref_s": t_dw_ref_s,
        "al_global_specs": al_global_specs,
        "al_per_row_specs": al_per_row_specs,
        "dt_rows_empty_s": dt_rows_empty,
        "pairwise_all_2nd_db": pairwise_all_2nd,
        "pairwise_dw_2nd_db": pairwise_dw_2nd,
        "mean_nonref_all_2nd_db": mean_nonref_all_2nd,
        "mean_nonref_dw_2nd_db": mean_nonref_dw_2nd,
        "mean_nonref_all_1st_db": mean_nonref_all_1st,
        "mean_nonref_all_1st_env_db": mean_nonref_all_1st_env,
        "res_global_vs_best_db": res_global_db,
        "res_per_row_vs_best_db": res_per_row_db,
        "mean_nonref_per_row_db": float(res_per_row_db[non_ref].mean()),
    }


def _decompose_channel_response(
    H_hat: np.ndarray,
    freqs: np.ndarray,
    mask: np.ndarray,
    ref_ch_id: int,
) -> dict[str, np.ndarray]:
    """Decompose `H_hat(f_D)` inside `BAND_WORK` into `Delta_tau_i`, `G_i`, `phi0_i`, and `psi_i`."""
    n_ch = H_hat.shape[0]
    f_band = freqs[mask]
    gains_band = np.abs(H_hat[:, mask])

    gain_mean = np.mean(gains_band, axis=1)
    gain_std = np.std(gains_band, axis=1)
    gain_min = np.min(gains_band, axis=1)
    gain_max = np.max(gains_band, axis=1)

    delta_tau_s = np.zeros(n_ch, dtype=np.float64)
    phi0_rad = np.zeros(n_ch, dtype=np.float64)
    phase_resid_rms_rad = np.zeros(n_ch, dtype=np.float64)
    psi_band_rad = np.zeros((n_ch, len(f_band)), dtype=np.float64)

    for ch in range(n_ch):
        if ch == ref_ch_id:
            continue
        ph_unwrap = np.unwrap(np.angle(H_hat[ch, mask]))
        # Weighted linear phase regression: Phi(f_D) ~ intercept + slope * f_D
        w = np.maximum(gains_band[ch], 1e-4)
        slope, intercept = np.polyfit(f_band, ph_unwrap, 1, w=w)
        delta_tau_s[ch] = float(-slope / (2.0 * np.pi))

        # Remove 2nd-Nyquist linear delay phase exp(+1j * 2*pi * (FS - f_D) * delta_tau)
        h_nodelay = H_hat[ch, mask] * np.exp(
            -1j * 2.0 * np.pi * (FS - f_band) * delta_tau_s[ch]
        )
        c_mean = np.sum(w * h_nodelay)
        phi0 = float(np.angle(c_mean))
        phi0_rad[ch] = phi0
        psi_centered = np.angle(h_nodelay * np.exp(-1j * phi0))
        psi_band_rad[ch] = psi_centered
        phase_resid_rms_rad[ch] = float(np.sqrt(np.average(psi_centered**2, weights=w)))

    return {
        "gain_mean": gain_mean,
        "gain_std": gain_std,
        "gain_min": gain_min,
        "gain_max": gain_max,
        "delta_tau_s": delta_tau_s,
        "phi0_rad": phi0_rad,
        "phase_resid_rms_rad": phase_resid_rms_rad,
        "psi_band_rad": psi_band_rad,
    }


def calibrate_channels(
    cal_groups: Sequence[dict[str, Any]],
    empty_records: np.ndarray,
    ref_empty_info: dict[str, Any] | None = None,
    ref_row: int = 4,
    ref_k: int = 3,
    band: tuple[float, float] = BAND_WORK,
    gate_half_ns: float = 2.0,
    taper_hz: float = 50.0e6,
    reg_floor: float = 0.02,
    reg_rel: float = 0.03,
    per_row_align: bool = True,
    empty_template_indices: Sequence[int] | None = None,
    cal_aligned_specs: Sequence[np.ndarray] | None = None,
) -> dict[str, Any]:
    """Perform Problem 1.1 joint calibration using aligned empty-field template and known-distance targets.

    Steps:
      1. Build clean empty-field template `D_i(f_D)` (default: data-driven `-12.0 dB` residual screen,
         selecting thermally stable records `data5..10`).
      2. Align calibration target records to `ref_empty_spec` and subtract `D_i`.
      3. Regress `tau_ref^(m) = tau0_sys + R_ref(d_m) / c` on `i_ref` and check slope vs `1/c`.
      4. Apply `+/- gate_half_ns` Hann window around `tau_i(d_m)` in MF domain to strip room multipath.
      5. Strip 2nd-Nyquist geometric propagation factor `H_{i,geom}^(m)(f_D)` and fuse across
         `M_cal` groups via MMSE `H_hat_i(f_D)`.
      6. Decompose `H_hat_i` into `(Delta_tau_i, G_i, phi0_i, psi_i)`.
      7. Construct adaptive Tikhonov/Wiener inverse filter `W_i(f_D)` with raised-cosine edge taper
         and quality weights `omega_i`.
      8. Refine `tau0_sys` using 63-channel calibrated coherent focusing across `cal_groups`.
    """
    freqs = get_pos_freqs()
    mask = band_mask(freqs, band)
    ref_ch_id = channel_id_from_rk(ref_row, ref_k)
    _, _, rho_m = get_tx_rx_positions_m(0.0)

    if ref_empty_info is None:
        ref_empty_info = evaluate_empty_field_reference(
            empty_records, freqs=freqs, band=band, ref_row=ref_row, ref_k=ref_k
        )

    ref_empty_spec = ref_empty_info["ref_empty_spec"]
    t_dw_ref_s = ref_empty_info["t_dw_ref_s"]

    if empty_template_indices is None:
        # Data-driven screening: keep empty records whose global 2nd-Nyq residual vs best_ref
        # is below -12.0 dB (excludes thermally drifted/jumped captures such as data1..data2).
        best_idx = int(ref_empty_info["best_ref_idx"])
        res_vs_best = ref_empty_info["pairwise_all_2nd_db"][best_idx]
        stable = [
            idx
            for idx in range(empty_records.shape[0])
            if idx == best_idx or float(res_vs_best[idx]) <= -12.0
        ]
        empty_template_indices = stable if len(stable) >= 3 else list(range(empty_records.shape[0]))

    al_empty_specs = (
        ref_empty_info["al_per_row_specs"] if per_row_align else ref_empty_info["al_global_specs"]
    )
    D_spec = al_empty_specs[list(empty_template_indices)].mean(axis=0)

    # Align calibration records (or reuse pre-aligned specs e.g. in synthetic tests)
    aligned_cal: list[np.ndarray] = []
    dt_rows_cal: list[np.ndarray] = []
    cal_pkt_diags: list[dict[str, Any]] = []
    if cal_aligned_specs is not None:
        if len(cal_aligned_specs) != len(cal_groups):
            raise ValueError("cal_aligned_specs length must match cal_groups")
        aligned_cal = [np.asarray(s, dtype=np.complex128) for s in cal_aligned_specs]
        dt_rows_cal = [np.zeros(8, dtype=np.float64) for _ in cal_groups]
    else:
        for grp in cal_groups:
            sig, diag = load_group_aligned_cycles(grp["row_files"], q_mode="auto")
            cal_pkt_diags.append(
                {
                    "name": grp["name"],
                    "packet_rel_diff": float(diag["packet_rel_diff"]),
                    "n_packets": int(diag["n_packets"]),
                }
            )
            spec = rfft_pos_freq(sig)
            al_spec, dt_r = align_mf_dw_gated(
                spec, ref_empty_spec, t_dw_ref_s, freqs=freqs, band=band, per_row=per_row_align
            )
            aligned_cal.append(al_spec)
            dt_rows_cal.append(dt_r)

    # Step 3: Initial tau0_sys regression on reference channel
    t_grid16 = np.arange(NP * 16, dtype=np.float64) * (TS / 16.0)
    t_dw0 = float(t_dw_ref_s[ref_ch_id])
    d_cal_m = np.array([float(g["distance_m"]) for g in cal_groups], dtype=np.float64)
    r_ref_cal = np.hypot(rho_m[ref_ch_id], 2.0 * d_cal_m)
    tau_ref_obs = np.zeros(len(cal_groups), dtype=np.float64)

    win_search = (t_grid16 >= t_dw0 + 1.5e-9) & (t_grid16 <= t_dw0 + 15.0e-9)
    t_search = t_grid16[win_search]

    for m, al_spec in enumerate(aligned_cal):
        diff_ref = al_spec[ref_ch_id : ref_ch_id + 1] - D_spec[ref_ch_id : ref_ch_id + 1]
        mf_ref = matched_filter_analytic(diff_ref, freqs=freqs, band=band, upsample=16)[0]
        env = np.abs(mf_ref[win_search])
        # Use First Significant Peak (>= 0.45 * max) so walls with back-surface reflections work too
        pk_max = float(np.max(env))
        locs = np.where((env[1:-1] > env[:-2]) & (env[1:-1] >= env[2:]))[0] + 1
        sigs = [idx for idx in locs if env[idx] >= 0.45 * pk_max]
        idx_pk = sigs[0] if sigs else int(np.argmax(env))
        tau_ref_obs[m] = float(t_search[idx_pk])

    # Unconstrained OLS fit: tau_ref = intercept + slope * R_ref
    slope_fit, intercept_fit = np.polyfit(r_ref_cal, tau_ref_obs, 1)
    c_fit_mps = float(1.0 / slope_fit)
    ss_res = float(np.sum((tau_ref_obs - (intercept_fit + slope_fit * r_ref_cal)) ** 2))
    ss_tot = float(np.sum((tau_ref_obs - np.mean(tau_ref_obs)) ** 2)) + 1e-30
    r2_fit = 1.0 - ss_res / ss_tot

    tau0_init_s = float(np.mean(tau_ref_obs - r_ref_cal / C_LIGHT))
    tau0_init_std_s = float(np.std(tau_ref_obs - r_ref_cal / C_LIGHT))

    # Step 4-5: Two-pass multipath time gating + 2nd-Nyquist geometric stripping + MMSE H_hat
    # Pass 1 uses a flat-top Tukey window (flat 1.4 ns, outer 2.8 ns) so channels with non-zero
    # hardware delay Delta_tau_i suffer zero centering shrinkage. Pass 2 re-centers a tighter
    # +/- gate_half_ns Hann window at `tau_i + Delta_tau_i^(1)` to reject secondary multipath cleanly.
    t_axis = np.arange(NP, dtype=np.float64) * TS
    gate_s = gate_half_ns * 1e-9
    mf_diffs = [
        matched_filter_analytic(al_spec - D_spec, freqs=freqs, band=band, upsample=1)
        for al_spec in aligned_cal
    ]
    r_i_list = [np.hypot(rho_m, 2.0 * d_cal_m[m]) for m in range(len(cal_groups))]
    h_geom_list = [
        (r_i[ref_ch_id] / r_i)[:, None]
        * np.exp(
            1j * 2.0 * np.pi * (FS - freqs[None, :]) * ((r_i - r_i[ref_ch_id])[:, None] / C_LIGHT)
        )
        for r_i in r_i_list
    ]

    def _fuse_gated_mmse(
        delay_offset_s: np.ndarray,
        flat_s: float,
        outer_s: float,
    ) -> tuple[np.ndarray, list[np.ndarray], np.ndarray]:
        num = np.zeros((N_RX_CHANNELS, len(freqs)), dtype=np.complex128)
        den = np.zeros((N_RX_CHANNELS, len(freqs)), dtype=np.float64)
        gated_list: list[np.ndarray] = []
        for m in range(len(cal_groups)):
            tau_c = tau0_init_s + r_i_list[m] / C_LIGHT + delay_offset_s
            dt = np.abs((t_axis[None, :] - tau_c[:, None] + TP / 2.0) % TP - TP / 2.0)
            if flat_s <= 0.0:
                win_gate = np.where(dt <= outer_s, 0.5 * (1.0 + np.cos(np.pi * dt / outer_s)), 0.0)
            else:
                win_gate = np.where(
                    dt <= flat_s,
                    1.0,
                    np.where(
                        dt <= outer_s,
                        0.5 * (1.0 + np.cos(np.pi * (dt - flat_s) / (outer_s - flat_s))),
                        0.0,
                    ),
                )
            E_tilde = np.fft.fft(mf_diffs[m] * win_gate, axis=-1)[:, : len(freqs)]
            E_pred = E_tilde[ref_ch_id : ref_ch_id + 1, :] * h_geom_list[m]
            num += E_tilde * np.conj(E_pred)
            den += np.abs(E_pred) ** 2
            gated_list.append(E_tilde)
        eps_val = 1e-12 * float(np.median(den[:, mask]))
        h_est = num / (den + eps_val)
        h_est[:, ~mask] = 0.0
        return h_est, gated_list, den

    # Pass 1: unbiased Tukey flat-top gating -> initial Delta_tau_i
    H_pass1, _, _ = _fuse_gated_mmse(np.zeros(N_RX_CHANNELS), flat_s=1.4e-9, outer_s=2.8e-9)
    decomp_p1 = _decompose_channel_response(H_pass1, freqs=freqs, mask=mask, ref_ch_id=ref_ch_id)

    # Pass 2: centered Hann gating around `tau_i + Delta_tau_i^(1)`
    H_hat, gated_targets, _ = _fuse_gated_mmse(
        decomp_p1["delta_tau_s"], flat_s=0.0, outer_s=max(gate_s, 2.2e-9)
    )
    geom_factors = h_geom_list

    # Estimate empirical calibration residual power ratio per channel (1 / SNR_cal_i)
    resid_num = np.zeros(N_RX_CHANNELS, dtype=np.float64)
    resid_den = np.zeros(N_RX_CHANNELS, dtype=np.float64)
    for E_tilde, H_geom in zip(gated_targets, geom_factors):
        E_pred = E_tilde[ref_ch_id : ref_ch_id + 1, :] * H_geom
        err = E_tilde[:, mask] - H_hat[:, mask] * E_pred[:, mask]
        resid_num += np.sum(np.abs(err) ** 2, axis=1)
        resid_den += np.sum(np.abs(E_tilde[:, mask]) ** 2, axis=1)
    cal_nmse = resid_num / (resid_den + 1e-30)
    cal_snr_db = np.where(
        np.arange(N_RX_CHANNELS) == ref_ch_id,
        60.0,
        -10.0 * np.log10(np.clip(cal_nmse, 1e-6, 1.0)),
    )

    # Step 6: Decompose H_hat into Delta_tau_i, G_i, phi0_i, psi_i
    decomp = _decompose_channel_response(H_hat, freqs=freqs, mask=mask, ref_ch_id=ref_ch_id)

    # Step 7: Regularized Wiener filter W_i(f_D) with adaptive Tikhonov + raised-cosine taper
    g_med = np.median(np.abs(H_hat[:, mask]), axis=1)
    g_ref_med = float(g_med[ref_ch_id])
    # Combine absolute noise floor (protects low-gain channels like Row 4 k=7, Row 8 k=6,7,8),
    # relative Tikhonov floor, and empirical calibration NMSE
    lambda_ch = np.maximum(
        reg_floor * (g_ref_med**2) + reg_rel * (g_med**2),
        0.5 * cal_nmse * (g_med**2),
    )
    lambda_ref = float(lambda_ch[ref_ch_id])
    taper = raised_cosine_band_taper(freqs, band=band, taper_hz=taper_hz)

    wiener_filters = np.zeros_like(H_hat)
    wiener_filters[:, mask] = (
        taper[None, mask]
        * (1.0 + lambda_ref)
        * np.conj(H_hat[:, mask])
        / (np.abs(H_hat[:, mask]) ** 2 + lambda_ch[:, None])
    )

    # Channel quality weights: combine gain and empirical calibration consistency
    raw_weights = g_med / np.sqrt(1.0 + 4.0 * cal_nmse)
    channel_weights = raw_weights / np.sum(raw_weights)

    # Step 8: 63-channel coherent refinement of tau0_sys across cal_groups
    from common import eval_coherent_2nd_nyquist

    tau0_cand = tau0_init_s + np.linspace(-0.25e-9, 0.25e-9, 501)
    tau0_m = np.zeros(len(cal_groups), dtype=np.float64)
    for m, al_spec in enumerate(aligned_cal):
        mf_cal = matched_filter_analytic(
            (al_spec - D_spec) * wiener_filters, freqs=freqs, band=band, upsample=4
        )
        r_i = np.hypot(rho_m, 2.0 * d_cal_m[m])
        taus = tau0_cand[None, :] + (r_i / C_LIGHT)[:, None]
        coh = eval_coherent_2nd_nyquist(mf_cal, upsample=4, tau_s=taus)
        w_ch = channel_weights * (r_i / np.mean(r_i))
        score = np.abs(np.sum(w_ch[:, None] * coh, axis=0))
        tau0_m[m] = float(tau0_cand[int(np.argmax(score))])

    tau0_sys_s = float(np.mean(tau0_m))
    tau0_sys_std_s = float(np.std(tau0_m))

    # Measure before vs after calibration consistency across cal_groups
    before_corrs, after_corrs = [], []
    before_ph_stds, after_ph_stds = [], []
    for m, al_spec in enumerate(aligned_cal):
        r_i = np.hypot(rho_m, 2.0 * d_cal_m[m])
        taus = tau0_sys_s + r_i / C_LIGHT
        mf_before = matched_filter_analytic(al_spec - D_spec, freqs=freqs, band=band, upsample=4)
        mf_after = matched_filter_analytic((al_spec - D_spec) * wiener_filters, freqs=freqs, band=band, upsample=4)
        coh_b = eval_coherent_2nd_nyquist(mf_before, upsample=4, tau_s=taus)
        coh_a = eval_coherent_2nd_nyquist(mf_after, upsample=4, tau_s=taus)
        # Inter-channel phase coherence (circular std across 63 channels)
        before_ph_stds.append(float(np.sqrt(-2.0 * np.log(np.clip(np.abs(np.mean(coh_b / (np.abs(coh_b) + 1e-12))), 1e-12, 1.0)))))
        after_ph_stds.append(float(np.sqrt(-2.0 * np.log(np.clip(np.abs(np.mean(coh_a / (np.abs(coh_a) + 1e-12))), 1e-12, 1.0)))))
        # Waveform correlation in +/- 1.5 ns window around arrival vs reference channel
        # Normalized coherent alignment efficiency |sum w_i c_i| / sum w_i |c_i|
        before_corrs.append(float(np.abs(np.sum(channel_weights * coh_b)) / (np.sum(channel_weights * np.abs(coh_b)) + 1e-12)))
        after_corrs.append(float(np.abs(np.sum(channel_weights * coh_a)) / (np.sum(channel_weights * np.abs(coh_a)) + 1e-12)))

    # In-sample consistency metrics (explicitly labeled as calibration-set; use
    # `evaluate_calibration_oos` below for unbiased held-out test-set validation).
    H_after_band = H_hat[:, mask] * wiener_filters[:, mask]
    flat_mask = (freqs >= band[0] + taper_hz) & (freqs <= band[1] - taper_hz)
    non_ref = np.arange(N_RX_CHANNELS) != ref_ch_id
    gain_std_before = float(np.std(np.abs(H_hat[non_ref][:, flat_mask])))
    gain_std_after = float(np.std(np.abs((H_hat * wiener_filters)[non_ref][:, flat_mask])))
    psi_rms_before = float(np.mean(decomp["phase_resid_rms_rad"][non_ref]))
    ph_after = np.angle(H_after_band[non_ref])
    psi_rms_after = float(np.mean(np.sqrt(np.mean(ph_after**2, axis=1))))

    # Dominant constant phase offset phi0_i statistics across non-reference channels (V2-H3)
    phi0_nonref = decomp["phi0_rad"][non_ref]
    table_ch = get_channel_table()
    phi0_by_row: dict[str, float] = {}
    for r_num in range(1, 9):
        row_vals = [abs(float(decomp["phi0_rad"][c.ch_id])) for c in table_ch if c.row == r_num and c.ch_id != ref_ch_id]
        phi0_by_row[f"row_{r_num}"] = float(np.mean(row_vals)) if row_vals else 0.0
    phi0_stats = {
        "rms_rad": float(np.sqrt(np.mean(phi0_nonref**2))),
        "median_abs_rad": float(np.median(np.abs(phi0_nonref))),
        "mean_abs_rad": float(np.mean(np.abs(phi0_nonref))),
        "max_abs_rad": float(np.max(np.abs(phi0_nonref))),
        "per_row_mean_abs_rad": phi0_by_row,
    }

    return {
        "freqs": freqs,
        "band_work": band,
        "ref_ch_id": ref_ch_id,
        "ref_empty_info": ref_empty_info,
        "ref_empty_spec": ref_empty_spec,
        "t_dw_ref_s": t_dw_ref_s,
        "D_spec": D_spec,
        "empty_template_indices": list(empty_template_indices),
        "tau0_init_s": tau0_init_s,
        "tau0_init_std_s": tau0_init_std_s,
        "tau0_sys_s": tau0_sys_s,
        "tau0_sys_std_s": tau0_sys_std_s,
        "tau0_slope_c_mps": c_fit_mps,
        "tau0_fit_r2": r2_fit,
        "tau_ref_obs_s": tau_ref_obs,
        "r_ref_cal_m": r_ref_cal,
        "d_cal_m": d_cal_m,
        "H_hat": H_hat,
        "wiener_filters": wiener_filters,
        "taper": taper,
        "taper_hz": float(taper_hz),
        "lambda_ch": lambda_ch,
        "cal_nmse": cal_nmse,
        "cal_snr_db": cal_snr_db,
        "channel_weights": channel_weights,
        "phi0_stats": phi0_stats,
        **decomp,
        "aligned_cal_specs": aligned_cal,
        "cal_packet_diags": cal_pkt_diags,
        "dt_rows_cal_s": np.array(dt_rows_cal, dtype=np.float64),
        "metrics_in_sample": {
            "gain_std_before": gain_std_before,
            "gain_std_after": gain_std_after,
            "phase_resid_rms_mean_before_rad": psi_rms_before,
            "phase_resid_rms_mean_after_tautological_rad": psi_rms_after,
            "coherence_factor_before": float(np.mean(before_corrs)),
            "coherence_factor_after": float(np.mean(after_corrs)),
            "inter_ch_phase_std_before_rad": float(np.mean(before_ph_stds)),
            "inter_ch_phase_std_after_rad": float(np.mean(after_ph_stds)),
        },
        "metrics": {
            "gain_std_before": gain_std_before,
            "gain_std_after": gain_std_after,
            "phase_resid_rms_mean_before_rad": psi_rms_before,
            "phase_resid_rms_mean_after_rad": psi_rms_after,
            "coherence_factor_before": float(np.mean(before_corrs)),
            "coherence_factor_after": float(np.mean(after_corrs)),
            "inter_ch_phase_std_before_rad": float(np.mean(before_ph_stds)),
            "inter_ch_phase_std_after_rad": float(np.mean(after_ph_stds)),
        },
    }


def evaluate_calibration_oos(
    eval_records: Sequence[tuple[dict[str, Any], np.ndarray]],
    cal_result: dict[str, Any],
    flat_band: tuple[float, float] = (0.45e9, 1.55e9),
    gate_half_ns: float = 2.2,
) -> dict[str, Any]:
    """Evaluate TRUE out-of-sample calibration quality on held-out target records.

    Re-estimates the empirical relative transfer function `H_oos_raw(f_D)` (before calibration)
    and `H_oos_cal(f_D)` (after applying frozen `wiener_filters`) on unseen records, avoiding
    any tautological `H_hat * conj(H_hat)` self-evaluation.
    """
    from common import eval_coherent_2nd_nyquist

    freqs = cal_result["freqs"]
    band = tuple(float(x) for x in cal_result["band_work"])
    mask = band_mask(freqs, band)
    flat_mask = band_mask(freqs, flat_band)
    ref_ch_id = int(cal_result["ref_ch_id"])
    tau0_sys_s = float(cal_result["tau0_sys_s"])
    D_spec = cal_result["D_spec"]
    W = cal_result["wiener_filters"]
    omega = cal_result["channel_weights"]
    delta_tau_cal = cal_result["delta_tau_s"]
    _, _, rho_m = get_tx_rx_positions_m(0.0)
    t_axis = np.arange(NP, dtype=np.float64) * TS
    gate_s = gate_half_ns * 1e-9

    num_raw = np.zeros((N_RX_CHANNELS, len(freqs)), dtype=np.complex128)
    den_raw = np.zeros((N_RX_CHANNELS, len(freqs)), dtype=np.float64)
    num_cal = np.zeros((N_RX_CHANNELS, len(freqs)), dtype=np.complex128)
    den_cal = np.zeros((N_RX_CHANNELS, len(freqs)), dtype=np.float64)

    coh_b_list, coh_a_list = [], []
    pstd_b_list, pstd_a_list = [], []

    for grp, al_spec in eval_records:
        d_m = float(grp["distance_m"])
        r_i = np.hypot(rho_m, 2.0 * d_m)
        taus = tau0_sys_s + r_i / C_LIGHT
        diff_raw = al_spec - D_spec
        diff_cal = diff_raw * W

        mf_b4 = matched_filter_analytic(diff_raw, freqs=freqs, band=band, upsample=4)
        mf_a4 = matched_filter_analytic(diff_cal, freqs=freqs, band=band, upsample=4)
        cb = eval_coherent_2nd_nyquist(mf_b4, upsample=4, tau_s=taus)
        ca = eval_coherent_2nd_nyquist(mf_a4, upsample=4, tau_s=taus)

        coh_b_list.append(float(np.abs(np.sum(omega * cb)) / (np.sum(omega * np.abs(cb)) + 1e-12)))
        coh_a_list.append(float(np.abs(np.sum(omega * ca)) / (np.sum(omega * np.abs(ca)) + 1e-12)))
        pstd_b_list.append(
            float(np.sqrt(-2.0 * np.log(np.clip(np.abs(np.mean(cb / (np.abs(cb) + 1e-12))), 1e-12, 1.0))))
        )
        pstd_a_list.append(
            float(np.sqrt(-2.0 * np.log(np.clip(np.abs(np.mean(ca / (np.abs(ca) + 1e-12))), 1e-12, 1.0))))
        )

        # Gated empirical response before (centered at tau + delta_tau_cal) and after (centered at tau)
        mf_b1 = matched_filter_analytic(diff_raw, freqs=freqs, band=band, upsample=1)
        mf_a1 = matched_filter_analytic(diff_cal, freqs=freqs, band=band, upsample=1)

        dt_raw = np.abs((t_axis[None, :] - (taus + delta_tau_cal)[:, None] + TP / 2.0) % TP - TP / 2.0)
        dt_cal = np.abs((t_axis[None, :] - taus[:, None] + TP / 2.0) % TP - TP / 2.0)
        win_raw = np.where(dt_raw <= gate_s, 0.5 * (1.0 + np.cos(np.pi * dt_raw / gate_s)), 0.0)
        win_cal = np.where(dt_cal <= gate_s, 0.5 * (1.0 + np.cos(np.pi * dt_cal / gate_s)), 0.0)

        E_raw = np.fft.fft(mf_b1 * win_raw, axis=-1)[:, : len(freqs)]
        E_cal = np.fft.fft(mf_a1 * win_cal, axis=-1)[:, : len(freqs)]

        h_geom = (r_i[ref_ch_id] / r_i)[:, None] * np.exp(
            1j * 2.0 * np.pi * (FS - freqs[None, :]) * ((r_i - r_i[ref_ch_id])[:, None] / C_LIGHT)
        )
        E_pred_raw = E_raw[ref_ch_id : ref_ch_id + 1, :] * h_geom
        E_pred_cal = E_cal[ref_ch_id : ref_ch_id + 1, :] * h_geom

        num_raw += E_raw * np.conj(E_pred_raw)
        den_raw += np.abs(E_pred_raw) ** 2
        num_cal += E_cal * np.conj(E_pred_cal)
        den_cal += np.abs(E_pred_cal) ** 2

    eps_r = 1e-12 * float(np.median(den_raw[:, mask]))
    eps_c = 1e-12 * float(np.median(den_cal[:, mask]))
    H_oos_raw = num_raw / (den_raw + eps_r)
    H_oos_cal = num_cal / (den_cal + eps_c)
    H_oos_raw[:, ~mask] = 0.0
    H_oos_cal[:, ~mask] = 0.0

    non_ref = np.arange(N_RX_CHANNELS) != ref_ch_id
    decomp_raw = _decompose_channel_response(H_oos_raw, freqs=freqs, mask=flat_mask, ref_ch_id=ref_ch_id)
    decomp_cal = _decompose_channel_response(H_oos_cal, freqs=freqs, mask=flat_mask, ref_ch_id=ref_ch_id)

    ph_raw_flat = np.angle(H_oos_raw[non_ref][:, flat_mask])
    ph_cal_flat = np.angle(H_oos_cal[non_ref][:, flat_mask])

    return {
        "H_oos_raw": H_oos_raw,
        "H_oos_cal": H_oos_cal,
        "flat_band": flat_band,
        "gain_std_before": float(np.std(np.abs(H_oos_raw[non_ref][:, flat_mask]))),
        "gain_std_after": float(np.std(np.abs(H_oos_cal[non_ref][:, flat_mask]))),
        "total_phase_rms_before_rad": float(np.mean(np.sqrt(np.mean(ph_raw_flat**2, axis=1)))),
        "total_phase_rms_after_rad": float(np.mean(np.sqrt(np.mean(ph_cal_flat**2, axis=1)))),
        "nonlinear_phase_rms_before_rad": float(np.mean(decomp_raw["phase_resid_rms_rad"][non_ref])),
        "nonlinear_phase_rms_after_rad": float(np.mean(decomp_cal["phase_resid_rms_rad"][non_ref])),
        "delta_tau_rms_before_ps": float(np.sqrt(np.mean(decomp_raw["delta_tau_s"][non_ref] ** 2)) * 1e12),
        "delta_tau_rms_after_ps": float(np.sqrt(np.mean(decomp_cal["delta_tau_s"][non_ref] ** 2)) * 1e12),
        "coherence_factor_before": float(np.mean(coh_b_list)),
        "coherence_factor_after": float(np.mean(coh_a_list)),
        "inter_ch_phase_std_before_rad": float(np.mean(pstd_b_list)),
        "inter_ch_phase_std_after_rad": float(np.mean(pstd_a_list)),
    }


def export_calibration_table_csv(
    cal_result: dict[str, Any],
    csv_path: str | Path,
) -> pd.DataFrame:
    """Export all 63 channels' calibration parameters to CSV."""
    table = get_channel_table()
    rows = []
    for ch in table:
        cid = ch.ch_id
        rows.append(
            {
                "ch_id": cid,
                "row": ch.row,
                "k": ch.k,
                "grid_col": ch.grid_col,
                "x_local_cm": ch.x_local_cm,
                "z_cm": ch.z_cm,
                "rho_cm": round(ch.rho_m * 100.0, 4),
                "delta_tau_ns": float(cal_result["delta_tau_s"][cid] * 1e9),
                "gain_mean": float(cal_result["gain_mean"][cid]),
                "gain_std": float(cal_result["gain_std"][cid]),
                "gain_min": float(cal_result["gain_min"][cid]),
                "gain_max": float(cal_result["gain_max"][cid]),
                "phi0_rad": float(cal_result["phi0_rad"][cid]),
                "phase_resid_rms_rad": float(cal_result["phase_resid_rms_rad"][cid]),
                "cal_snr_db": float(cal_result["cal_snr_db"][cid]),
                "lambda_reg": float(cal_result["lambda_ch"][cid]),
                "channel_weight": float(cal_result["channel_weights"][cid]),
            }
        )
    df = pd.DataFrame(rows)
    out_path = Path(csv_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False, encoding="utf-8-sig")
    return df
