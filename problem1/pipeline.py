"""Reusable 2nd-Nyquist alignment, calibration bundle I/O, and preprocessing pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from common import (
    BAND_WORK,
    FS,
    NP,
    N_ROWS,
    N_RX_CHANNELS,
    TP,
    TS,
    band_mask,
    channel_id_from_rk,
    get_lfm_reference_pos_spec,
    get_pos_freqs,
    get_row_rx_indices,
    irfft_from_pos_freq,
    matched_filter_analytic,
    rfft_pos_freq,
    shift_2nd_nyquist,
)
from common.alignment import _compute_coarse_delay, _maximize_real_objective

BUNDLE_REQUIRED_KEYS: tuple[str, ...] = (
    "freqs",
    "band_work",
    "ref_ch_id",
    "tau0_sys_s",
    "tau0_sys_std_s",
    "ref_empty_spec",
    "H_hat",
    "wiener_filters",
    "channel_weights",
    "delta_tau_s",
    "gain_mean",
    "phase_resid_rms_rad",
    "empty_cal_template_spec",
    "empty_cal_svd_basis",
    "dw_window_bounds_s",
)


def align_mf_dw_gated(
    spec_pos: np.ndarray,
    ref_spec_pos: np.ndarray,
    t_dw_ref_s: np.ndarray,
    freqs: np.ndarray | None = None,
    band: tuple[float, float] = BAND_WORK,
    per_row: bool = True,
    gate_half_s: float = 1.0e-9,
    max_row_skew_samples: float = 0.85,
) -> tuple[np.ndarray, np.ndarray]:
    """Align a `(63, 2001)` positive spectrum to `ref_spec_pos` via MF-gated 2nd-Nyquist search.

    Stage 1: Coarse cyclic delay `dt0` from Row-4 Tx-adjacent channels `(4,3)` and `(4,5)`.
    Stage 2: Matched-filter early direct-wave gating (`+/- gate_half_s` Hann window around
             `t_dw_ref_s`) removes target echoes (`>= 35 cm`) before fine RF-coherent refinement.
    Stage 3: When `per_row=True`, refines each receiver board row `r=1..8` within
             `+/- max_row_skew_samples * TS` to eliminate inter-board thermal clock drift.

    Returns `(aligned_spec, dt_rows_s)` where `dt_rows_s` has shape `(8,)`.
    """
    if freqs is None:
        freqs = get_pos_freqs()
    mask = band_mask(freqs, band)

    # Use Row-4 Tx-adjacent pair (4,3) and (4,5) for unambiguous coarse launch offset
    r4_anchor = np.array([channel_id_from_rk(4, 3), channel_id_from_rk(4, 5)], dtype=np.int64)
    cross_init = np.sum(spec_pos[r4_anchor] * np.conj(ref_spec_pos[r4_anchor]), axis=0)
    dt0 = _compute_coarse_delay(cross_init, mask, coarse_upsample=16)

    # Gate only the early direct-wave pulse in MF domain so near targets never bias alignment
    t_axis = np.arange(NP, dtype=np.float64) * TS
    dt_circ = (t_axis[None, :] - t_dw_ref_s[:, None] + TP / 2.0) % TP - TP / 2.0
    win = np.where(
        np.abs(dt_circ) <= gate_half_s,
        0.5 * (1.0 + np.cos(np.pi * dt_circ / gate_half_s)),
        0.0,
    )

    mf_ref = matched_filter_analytic(ref_spec_pos, freqs, band=band, upsample=1)
    g_ref = np.fft.fft(mf_ref * win, axis=-1)[:, : len(freqs)]

    spec_c = shift_2nd_nyquist(spec_pos, freqs, dt0)
    mf_c = matched_filter_analytic(spec_c, freqs, band=band, upsample=1)
    g_c = np.fft.fft(mf_c * win, axis=-1)[:, : len(freqs)]

    r4_cids = get_row_rx_indices(4)
    cross4 = np.sum(g_c[r4_cids] * np.conj(g_ref[r4_cids]), axis=0)
    dt4_fine = _maximize_real_objective(
        weights=cross4[mask],
        freq_coeff=-(FS - freqs[mask]),
        dt_center=0.0,
        half_width_s=1.5 * TS,
        n_grid=1201,
    )
    dt_base = float((dt0 + dt4_fine) % TP)

    if not per_row:
        al = shift_2nd_nyquist(spec_pos, freqs, dt_base)
        return al, np.full(N_ROWS, dt_base, dtype=np.float64)

    spec_b = shift_2nd_nyquist(spec_pos, freqs, dt_base)
    mf_b = matched_filter_analytic(spec_b, freqs, band=band, upsample=1)
    g_b = np.fft.fft(mf_b * win, axis=-1)[:, : len(freqs)]

    al_pr = spec_b.copy()
    dt_rows = np.full(N_ROWS, dt_base, dtype=np.float64)
    for r in range(1, N_ROWS + 1):
        cids = get_row_rx_indices(r)
        cr = np.sum(g_b[cids] * np.conj(g_ref[cids]), axis=0)
        dtr = _maximize_real_objective(
            weights=cr[mask],
            freq_coeff=-(FS - freqs[mask]),
            dt_center=0.0,
            half_width_s=max_row_skew_samples * TS,
            n_grid=851,
        )
        dt_rows[r - 1] = float((dt_base + dtr) % TP)
        al_pr[cids] = shift_2nd_nyquist(spec_b[cids], freqs, dtr)

    return al_pr, dt_rows


def mf_to_pos_spec(
    mf_upsample1: np.ndarray,
    freqs: np.ndarray | None = None,
    band: tuple[float, float] = BAND_WORK,
    ref_spec_pos: np.ndarray | None = None,
) -> np.ndarray:
    """Invert analytic matched-filter signal `(..., NP)` back to in-band positive spectrum.

    In `matched_filter_analytic(..., upsample=1)`:
      `mf = ifft(2 * spec_pos * conj(S_D))` (masked to `band`).
    Therefore `fft(mf)[:, bins] / (2 * conj(S_D[bins]))` recovers `spec_pos` exactly in-band.
    """
    if freqs is None:
        freqs = get_pos_freqs()
    if ref_spec_pos is None:
        ref_spec_pos = get_lfm_reference_pos_spec()

    mask = band_mask(freqs, band)
    idx_bins = np.flatnonzero(mask)
    mf_fft = np.fft.fft(mf_upsample1, axis=-1)
    spec_out = np.zeros((*mf_upsample1.shape[:-1], len(freqs)), dtype=np.complex128)
    denom = 2.0 * np.conj(ref_spec_pos[idx_bins])
    spec_out[..., idx_bins] = mf_fft[..., idx_bins] / denom
    return spec_out


def save_calibration_bundle(bundle: dict[str, Any], path: str | Path) -> Path:
    """Save calibration & direct-wave bundle to compressed `.npz` file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    for key in BUNDLE_REQUIRED_KEYS:
        if key not in bundle:
            raise KeyError(f"Missing required bundle key {key!r}")

    payload = {
        "freqs": np.asarray(bundle["freqs"], dtype=np.float64),
        "band_work": np.asarray(bundle["band_work"], dtype=np.float64),
        "ref_ch_id": np.asarray(int(bundle["ref_ch_id"]), dtype=np.int64),
        "tau0_sys_s": np.asarray(float(bundle["tau0_sys_s"]), dtype=np.float64),
        "tau0_sys_std_s": np.asarray(float(bundle["tau0_sys_std_s"]), dtype=np.float64),
        "ref_empty_spec": np.asarray(bundle["ref_empty_spec"], dtype=np.complex128),
        "H_hat": np.asarray(bundle["H_hat"], dtype=np.complex128),
        "wiener_filters": np.asarray(bundle["wiener_filters"], dtype=np.complex128),
        "channel_weights": np.asarray(bundle["channel_weights"], dtype=np.float64),
        "delta_tau_s": np.asarray(bundle["delta_tau_s"], dtype=np.float64),
        "gain_mean": np.asarray(bundle["gain_mean"], dtype=np.float64),
        "phase_resid_rms_rad": np.asarray(bundle["phase_resid_rms_rad"], dtype=np.float64),
        "empty_cal_template_spec": np.asarray(bundle["empty_cal_template_spec"], dtype=np.complex128),
        "empty_cal_svd_basis": np.asarray(bundle["empty_cal_svd_basis"], dtype=np.complex128),
        "dw_window_bounds_s": np.asarray(bundle["dw_window_bounds_s"], dtype=np.float64),
        "t_dw_ref_s": np.asarray(bundle["t_dw_ref_s"], dtype=np.float64),
        "tau0_init_s": np.asarray(float(bundle.get("tau0_init_s", bundle["tau0_sys_s"])), dtype=np.float64),
        "tau0_slope_c_mps": np.asarray(float(bundle.get("tau0_slope_c_mps", 299792458.0)), dtype=np.float64),
        "taper": np.asarray(bundle["taper"], dtype=np.float64) if "taper" in bundle else np.ones(len(bundle["freqs"]), dtype=np.float64),
        "phi0_rad": np.asarray(bundle["phi0_rad"], dtype=np.float64) if "phi0_rad" in bundle else np.zeros(N_RX_CHANNELS, dtype=np.float64),
    }
    if "deghost_dtau_s" in bundle:
        payload["deghost_dtau_s"] = np.asarray(float(bundle["deghost_dtau_s"]), dtype=np.float64)
    if "deghost_alpha" in bundle:
        payload["deghost_alpha"] = np.asarray(bundle["deghost_alpha"], dtype=np.complex128)
    if "deghost_phase_coh" in bundle:
        payload["deghost_phase_coh"] = np.asarray(bundle["deghost_phase_coh"], dtype=np.float64)
    if "deghost_filters" in bundle:
        payload["deghost_filters"] = np.asarray(bundle["deghost_filters"], dtype=np.complex128)
    np.savez_compressed(out_path, **payload)
    return out_path


def load_calibration_bundle(path: str | Path) -> dict[str, Any]:
    """Load calibration & direct-wave bundle `.npz` saved by Problem 1."""
    in_path = Path(path)
    if not in_path.is_file():
        raise FileNotFoundError(f"Calibration bundle not found: {in_path}")

    with np.load(in_path, allow_pickle=False) as data:
        for key in BUNDLE_REQUIRED_KEYS:
            if key not in data:
                raise KeyError(f"Bundle {in_path} missing required key {key!r}")
        bundle: dict[str, Any] = {
            "freqs": data["freqs"].astype(np.float64),
            "band_work": tuple(float(x) for x in data["band_work"]),
            "ref_ch_id": int(data["ref_ch_id"].item()),
            "tau0_sys_s": float(data["tau0_sys_s"].item()),
            "tau0_sys_std_s": float(data["tau0_sys_std_s"].item()),
            "ref_empty_spec": data["ref_empty_spec"].astype(np.complex128),
            "H_hat": data["H_hat"].astype(np.complex128),
            "wiener_filters": data["wiener_filters"].astype(np.complex128),
            "channel_weights": data["channel_weights"].astype(np.float64),
            "delta_tau_s": data["delta_tau_s"].astype(np.float64),
            "gain_mean": data["gain_mean"].astype(np.float64),
            "phase_resid_rms_rad": data["phase_resid_rms_rad"].astype(np.float64),
            "empty_cal_template_spec": data["empty_cal_template_spec"].astype(np.complex128),
            "empty_cal_svd_basis": data["empty_cal_svd_basis"].astype(np.complex128),
            "dw_window_bounds_s": data["dw_window_bounds_s"].astype(np.float64),
        }
        if "t_dw_ref_s" in data:
            bundle["t_dw_ref_s"] = data["t_dw_ref_s"].astype(np.float64)
        else:
            mf = matched_filter_analytic(
                bundle["ref_empty_spec"],
                bundle["freqs"],
                band=bundle["band_work"],
                upsample=8,
            )
            bundle["t_dw_ref_s"] = np.argmax(np.abs(mf), axis=-1) * (TS / 8.0)
        if "tau0_init_s" in data:
            bundle["tau0_init_s"] = float(data["tau0_init_s"].item())
        if "tau0_slope_c_mps" in data:
            bundle["tau0_slope_c_mps"] = float(data["tau0_slope_c_mps"].item())
        if "taper" in data:
            bundle["taper"] = data["taper"].astype(np.float64)
        if "phi0_rad" in data:
            bundle["phi0_rad"] = data["phi0_rad"].astype(np.float64)
        if "deghost_dtau_s" in data:
            bundle["deghost_dtau_s"] = float(data["deghost_dtau_s"].item())
        if "deghost_alpha" in data:
            bundle["deghost_alpha"] = data["deghost_alpha"].astype(np.complex128)
        if "deghost_phase_coh" in data:
            bundle["deghost_phase_coh"] = data["deghost_phase_coh"].astype(np.float64)
        if "deghost_filters" in data:
            bundle["deghost_filters"] = data["deghost_filters"].astype(np.complex128)
    return bundle


def preprocess_group_signals(
    raw_63: np.ndarray,
    bundle: dict[str, Any],
    dw_mode: str = "svd",
    per_row_align: bool = True,
    k_svd: int = 1,
    svd_reg: float = 0.05,
    cross_scene_dw_only: bool = False,
    max_sub_delay_after_dw_ns: float | None = None,
    apply_deghosting: bool = False,
) -> dict[str, Any]:
    """End-to-end Problem 1 preprocessing for a `(63, 4000)` folded array.

    Steps:
      1. 2nd-Nyquist MF-gated alignment to `bundle['ref_empty_spec']` (with per-row clock skew fix).
      2. Regularized Wiener channel calibration via `bundle['wiener_filters']`.
      3. Direct-wave suppression according to `dw_mode`:
         - `"svd"`: early-window low-rank subspace projection (`k_svd` components) in MF domain.
           By default (`cross_scene_dw_only=False`), subtracts the full-time rank-1 DW mode so
           array-attached hardware/RF-feeder direct-wave reverberations (`121 / 144.5 / 162.4 / 178.5 / 233.6 cm`,
           cross-scene correlation `0.925–0.998`) are cleanly removed across all scenes (V3-C4).
           Setting `cross_scene_dw_only=True` enables the optional `t_dw + 5.0 ns` smooth right-truncation
           ablation window.
         - `"sub"`: direct subtraction of `bundle['empty_cal_template_spec']`.
         - `"none"`: returns calibrated signals without DW suppression.

    Returns dict with `spec_clean` `(63, 2001)`, `time_clean` `(63, 4000)`,
    `mf_clean_upsample1` `(63, 4000)`, `spec_cal`, `spec_aligned`, `dt_rows_s`, and `dw_mode`.
    """
    arr = np.asarray(raw_63, dtype=np.float64)
    if arr.shape != (N_RX_CHANNELS, NP):
        raise ValueError(f"Expected raw_63 shape ({N_RX_CHANNELS}, {NP}), got {arr.shape}")

    freqs = bundle["freqs"]
    band = tuple(float(x) for x in bundle["band_work"])
    spec_raw = rfft_pos_freq(arr)

    spec_aligned, dt_rows_s = align_mf_dw_gated(
        spec_raw,
        bundle["ref_empty_spec"],
        bundle["t_dw_ref_s"],
        freqs=freqs,
        band=band,
        per_row=per_row_align,
    )
    spec_cal = spec_aligned * bundle["wiener_filters"]

    mode_key = dw_mode.strip().lower()
    if mode_key == "none":
        spec_clean = spec_cal.copy()
        mf_clean = matched_filter_analytic(spec_clean, freqs=freqs, band=band, upsample=1)
        dw_coeffs = None
    elif mode_key == "sub":
        spec_clean = spec_cal - bundle["empty_cal_template_spec"]
        mf_clean = matched_filter_analytic(spec_clean, freqs=freqs, band=band, upsample=1)
        dw_coeffs = None
    elif mode_key == "svd":
        from .direct_wave import suppress_direct_wave_svd

        eff_max_delay = (
            float(max_sub_delay_after_dw_ns)
            if max_sub_delay_after_dw_ns is not None
            else (5.0 if cross_scene_dw_only else None)
        )
        spec_clean, mf_clean, dw_coeffs = suppress_direct_wave_svd(
            spec_cal=spec_cal,
            svd_basis=bundle["empty_cal_svd_basis"],
            dw_window_bounds_s=bundle["dw_window_bounds_s"],
            k_svd=k_svd,
            freqs=freqs,
            band=band,
            reg_higher_modes=svd_reg if k_svd >= 2 else 0.0,
            t_dw_ref_s=bundle.get("t_dw_ref_s"),
            max_sub_delay_after_dw_ns=eff_max_delay,
        )
    else:
        raise ValueError(f"Unknown dw_mode={dw_mode!r}; expected 'svd', 'sub', or 'none'")

    if apply_deghosting:
        if "deghost_filters" not in bundle:
            raise KeyError("Bundle does not contain 'deghost_filters' for causal de-ghosting")
        from .deghosting import apply_causal_deghosting

        spec_clean = apply_causal_deghosting(spec_clean, bundle["deghost_filters"])
        mf_clean = matched_filter_analytic(spec_clean, freqs=freqs, band=band, upsample=1)

    time_clean = irfft_from_pos_freq(spec_clean, n=NP)
    return {
        "spec_clean": spec_clean,
        "time_clean": time_clean,
        "mf_clean_upsample1": mf_clean,
        "spec_cal": spec_cal,
        "spec_aligned": spec_aligned,
        "dt_rows_s": dt_rows_s,
        "dw_coeffs": dw_coeffs,
        "dw_mode": mode_key,
        "deghosting_applied": bool(apply_deghosting),
    }
