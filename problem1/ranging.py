"""Problem 1.3: 63-Channel 2nd-Nyquist Coherent Mirror-Image Focusing and Huber WLS-TOA Ranging."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from common import (
    BAND_WORK,
    C_LIGHT,
    FS,
    NP,
    N_RX_CHANNELS,
    TS,
    eval_analytic_at_tau,
    eval_coherent_2nd_nyquist,
    get_pos_freqs,
    get_tx_rx_positions_m,
    matched_filter_analytic,
)


def detect_first_significant_peak(
    curve: np.ndarray,
    d_grid_m: np.ndarray,
    first_significant_peak: bool = False,
    fsp_thresh: float = 0.40,
    min_sep_m: float = 0.08,
) -> tuple[float, float, list[tuple[float, float]]]:
    """Select target distance from focusing curve `J(d)`, handling wall front vs back echoes.

    Returns `(d_selected_m, d_global_m, top_peaks_list)` where `top_peaks_list` contains
    `(distance_m, normalized_amp)` pairs for up to 3 well-separated local maxima.
    """
    idx_global = int(np.argmax(curve))
    d_global = float(d_grid_m[idx_global])
    pk_max = float(curve[idx_global])

    locs = np.where((curve[1:-1] > curve[:-2]) & (curve[1:-1] >= curve[2:]))[0] + 1
    # Sort local maxima by amplitude descending to list top separated peaks
    locs_sorted = sorted(locs.tolist(), key=lambda i: float(curve[i]), reverse=True)
    top_peaks: list[tuple[float, float]] = []
    for i in locs_sorted:
        dm = float(d_grid_m[i])
        if all(abs(dm - p[0]) >= min_sep_m for p in top_peaks):
            top_peaks.append((dm, float(curve[i] / max(pk_max, 1e-30))))
        if len(top_peaks) >= 3:
            break

    if not first_significant_peak or pk_max <= 0.0:
        return d_global, d_global, top_peaks

    # First significant peak: earliest local maximum above `fsp_thresh * pk_max`
    # Filter closely spaced ripples by scanning ascending and picking prominent early peak
    sig_locs = [i for i in locs if curve[i] >= fsp_thresh * pk_max]
    if not sig_locs:
        return d_global, d_global, top_peaks

    # Take earliest significant cluster maximum within `min_sep_m` of first crossing
    first_i = sig_locs[0]
    d_first = float(d_grid_m[first_i])
    cluster = [i for i in sig_locs if abs(float(d_grid_m[i]) - d_first) < min_sep_m]
    best_first = max(cluster, key=lambda i: float(curve[i]))
    return float(d_grid_m[best_first]), d_global, top_peaks


def coherent_mirror_focusing(
    mf_clean: np.ndarray,
    rho_m: np.ndarray,
    tau0_sys_s: float,
    channel_weights: np.ndarray,
    d_grid_m: np.ndarray,
    upsample: int = 4,
    first_significant_peak: bool = False,
    fsp_thresh: float = 0.40,
    coherent: bool = True,
    second_nyquist: bool = True,
) -> dict[str, Any]:
    """63-channel mirror-image focusing over `d_grid_m`.

    Uses normalized cross-channel spreading weights `omega_i * R_i(d) / mean_i(R_i(d))` so
    outer channels receive spherical-spreading compensation without biasing the peak wrt `d`.

    Modes:
      - `coherent=True, second_nyquist=True`: 2nd-Nyquist RF-demodulated coherent sum `J_coh(d)`
      - `coherent=True, second_nyquist=False`: 1st-Nyquist undemodulated coherent sum (ablation)
      - `coherent=False`: Incoherent magnitude sum `J_incoh(d)`
    """
    r_mat = np.sqrt(rho_m[:, None] ** 2 + (2.0 * d_grid_m[None, :]) ** 2)
    tau_mat = tau0_sys_s + r_mat / C_LIGHT
    w_mat = channel_weights[:, None] * (r_mat / np.mean(r_mat, axis=0, keepdims=True))

    if second_nyquist:
        vals = eval_coherent_2nd_nyquist(mf_clean, upsample=upsample, tau_s=tau_mat)
    else:
        vals = eval_analytic_at_tau(mf_clean, upsample=upsample, tau_s=tau_mat)

    if coherent:
        curve = np.abs(np.sum(w_mat * vals, axis=0))
    else:
        curve = np.sum(w_mat * np.abs(vals), axis=0)

    d_hat, d_global, top_peaks = detect_first_significant_peak(
        curve, d_grid_m, first_significant_peak=first_significant_peak, fsp_thresh=fsp_thresh
    )
    return {
        "d_hat_m": d_hat,
        "d_global_m": d_global,
        "top_peaks": top_peaks,
        "curve": curve,
        "d_grid_m": d_grid_m,
    }


def single_channel_ranging(
    mf_clean: np.ndarray,
    rho_m: np.ndarray,
    tau0_sys_s: float,
    ch_id: int,
    d_grid_m: np.ndarray,
    upsample: int = 4,
    first_significant_peak: bool = False,
    fsp_thresh: float = 0.40,
) -> dict[str, Any]:
    """Single-channel mirror-distance baseline on `ch_id`."""
    r_vec = np.hypot(rho_m[ch_id], 2.0 * d_grid_m)
    tau_vec = tau0_sys_s + r_vec / C_LIGHT
    vals = eval_analytic_at_tau(mf_clean[ch_id], upsample=upsample, tau_s=tau_vec)
    curve = np.abs(vals)
    d_hat, d_global, top_peaks = detect_first_significant_peak(
        curve, d_grid_m, first_significant_peak=first_significant_peak, fsp_thresh=fsp_thresh
    )
    return {
        "d_hat_m": d_hat,
        "d_global_m": d_global,
        "top_peaks": top_peaks,
        "curve": curve,
    }


def wls_toa_ranging(
    mf_clean: np.ndarray,
    rho_m: np.ndarray,
    tau0_sys_s: float,
    channel_weights: np.ndarray,
    d_min_m: float = 0.32,
    d_max_m: float = 1.60,
    upsample: int = 4,
    first_significant_peak: bool = False,
    fsp_thresh: float = 0.45,
    huber_delta_s: float = 0.12e-9,
    n_iter: int = 12,
) -> dict[str, Any]:
    """Huber-weighted nonlinear least-squares TOA ranging across all 63 channels.

    1. Extracts each channel's primary arrival `tau_hat_i` inside `[d_min_m, d_max_m]`
       (with First Significant Peak option for walls).
    2. Computes initial `d_init` from weighted median single-channel distance inversion.
    3. Re-picks local peaks within `+/- 1.0 ns` of `tau_i(d_init)` if a channel jumped to a
       secondary bounce, then refines `d` via Gauss-Newton IRLS with Huber weights.
    """
    n_up = NP * upsample
    t_up = np.arange(n_up, dtype=np.float64) * (TS / upsample)

    tau_obs = np.zeros(N_RX_CHANNELS, dtype=np.float64)
    d_est_ch = np.zeros(N_RX_CHANNELS, dtype=np.float64)
    for ch in range(N_RX_CHANNELS):
        t_lo = tau0_sys_s + float(np.hypot(rho_m[ch], 2.0 * d_min_m)) / C_LIGHT
        t_hi = tau0_sys_s + float(np.hypot(rho_m[ch], 2.0 * d_max_m)) / C_LIGHT
        win = (t_up >= t_lo) & (t_up <= t_hi)
        t_sub = t_up[win]
        env = np.abs(mf_clean[ch, win])
        tau_pk, _, _ = detect_first_significant_peak(
            env, t_sub, first_significant_peak=first_significant_peak, fsp_thresh=fsp_thresh, min_sep_m=0.5e-9
        )
        tau_obs[ch] = tau_pk
        r_ch = max(0.0, (tau_pk - tau0_sys_s) * C_LIGHT)
        d_est_ch[ch] = 0.5 * float(np.sqrt(max(0.0, r_ch**2 - rho_m[ch] ** 2)))

    # Weighted median initialization
    order = np.argsort(d_est_ch)
    cdf = np.cumsum(channel_weights[order])
    d_curr = float(d_est_ch[order[int(np.searchsorted(cdf, 0.5 * cdf[-1]))]])
    d_curr = float(np.clip(d_curr, d_min_m, d_max_m))

    # Re-lock TOAs within +/- 1.2 ns of weighted-median curve to reject stray room multipath
    for ch in range(N_RX_CHANNELS):
        t_pred = tau0_sys_s + float(np.hypot(rho_m[ch], 2.0 * d_curr)) / C_LIGHT
        win_loc = np.abs(t_up - t_pred) <= 1.2e-9
        if np.any(win_loc):
            env_loc = np.abs(mf_clean[ch, win_loc])
            tau_obs[ch] = float(t_up[win_loc][int(np.argmax(env_loc))])

    # Gauss-Newton Huber IRLS
    w_base = channel_weights.copy()
    huber_w = np.ones(N_RX_CHANNELS, dtype=np.float64)
    for _ in range(n_iter):
        r_i = np.hypot(rho_m, 2.0 * d_curr)
        tau_pred = tau0_sys_s + r_i / C_LIGHT
        resid = tau_obs - tau_pred
        abs_r = np.abs(resid)
        huber_w = np.where(abs_r <= huber_delta_s, 1.0, huber_delta_s / np.maximum(abs_r, 1e-18))
        w_eff = w_base * huber_w
        # d(tau_i)/d(d) = (4 * d) / (c * R_i)
        jac = (4.0 * d_curr) / (C_LIGHT * np.maximum(r_i, 1e-6))
        denom = float(np.sum(w_eff * (jac**2))) + 1e-30
        step = float(np.sum(w_eff * jac * resid)) / denom
        d_next = float(np.clip(d_curr + step, d_min_m, d_max_m))
        if abs(d_next - d_curr) < 1e-6:
            d_curr = d_next
            break
        d_curr = d_next

    return {
        "d_hat_m": d_curr,
        "tau_obs_s": tau_obs,
        "huber_weights": huber_w,
        "n_inliers": int(np.sum(huber_w > 0.99)),
    }


def _compute_error_metrics(errors_cm: Sequence[float]) -> dict[str, float]:
    arr = np.asarray(errors_cm, dtype=np.float64)
    return {
        "mae_cm": float(np.mean(np.abs(arr))),
        "rmse_cm": float(np.sqrt(np.mean(arr**2))),
        "max_abs_cm": float(np.max(np.abs(arr))),
        "bias_cm": float(np.mean(arr)),
    }


def evaluate_ranging_suite(
    datasets: dict[str, Sequence[tuple[dict[str, Any], np.ndarray]]],
    calibration_bundle: dict[str, Any],
    dw_model: dict[str, Any],
    d_min_m: float = 0.32,
    d_max_m: float = 1.60,
    d_step_m: float = 0.0005,
    upsample: int = 4,
) -> dict[str, Any]:
    """Evaluate 6 ranging models across multiple splits (Cal, Test, Cross-Target Wall).

    Models evaluated:
      1. Single-ch Ref (Uncalibrated, Template Sub)
      2. Single-ch Ref (Calibrated, SVD DW)
      3. 63-ch Coherent 1st-Nyquist (Calibrated, SVD DW)
      4. 63-ch Incoherent (Calibrated, SVD DW)
      5. 63-ch Huber WLS-TOA (Calibrated, SVD DW)
      6. 63-ch 2nd-Nyquist Coherent Focusing (Calibrated, SVD DW — Main Model)
    """
    from .direct_wave import suppress_direct_wave_sub, suppress_direct_wave_svd

    freqs = calibration_bundle["freqs"]
    band = tuple(float(x) for x in calibration_bundle["band_work"])
    ref_ch_id = int(calibration_bundle["ref_ch_id"])
    tau0_sys_s = float(calibration_bundle["tau0_sys_s"])
    W = calibration_bundle["wiener_filters"]
    omega = calibration_bundle["channel_weights"]
    D_raw = calibration_bundle["D_spec"] if "D_spec" in calibration_bundle else None
    template_cal = dw_model["empty_cal_template_spec"]
    svd_basis = dw_model["empty_cal_svd_basis"]
    dw_bounds = dw_model["dw_window_bounds_s"]

    _, _, rho_m = get_tx_rx_positions_m(0.0)
    d_grid_m = np.arange(d_min_m, d_max_m + 0.5 * d_step_m, d_step_m, dtype=np.float64)

    model_names = [
        "Single-ch (Uncal)",
        "Single-ch (Cal+SVD)",
        "63-ch Coherent 1st-Nyq",
        "63-ch Incoherent",
        "63-ch Huber WLS-TOA",
        "63-ch Coherent 2nd-Nyq (Main)",
    ]

    summary_rows: list[dict[str, Any]] = []
    detail_rows: list[dict[str, Any]] = []
    sample_curves: dict[str, dict[str, Any]] = {}

    for split_name, records in datasets.items():
        # Universal target-blind First Significant Peak criterion (eliminates target-class oracle)
        use_fsp = True
        err_dict: dict[str, list[float]] = {m: [] for m in model_names}

        for grp, al_spec in records:
            d_true_m = float(grp["distance_m"])

            # Uncalibrated baseline (only template sub in BAND_WORK)
            if D_raw is not None:
                e_uncal = al_spec - D_raw
            else:
                e_uncal = al_spec - calibration_bundle["ref_empty_spec"]
            mf_uncal = matched_filter_analytic(e_uncal, freqs=freqs, band=band, upsample=upsample)

            # Calibrated + SVD K=1 DW suppression (zero late-time clutter injection)
            y_cal = al_spec * W
            e_svd, _, _ = suppress_direct_wave_svd(
                y_cal, svd_basis, dw_bounds, k_svd=1, freqs=freqs, band=band
            )
            mf_svd = matched_filter_analytic(e_svd, freqs=freqs, band=band, upsample=upsample)

            res_u1 = single_channel_ranging(
                mf_uncal, rho_m, tau0_sys_s, ref_ch_id, d_grid_m, upsample=upsample, first_significant_peak=use_fsp
            )
            res_s1 = single_channel_ranging(
                mf_svd, rho_m, tau0_sys_s, ref_ch_id, d_grid_m, upsample=upsample, first_significant_peak=use_fsp
            )
            res_1st = coherent_mirror_focusing(
                mf_svd, rho_m, tau0_sys_s, omega, d_grid_m, upsample=upsample,
                first_significant_peak=use_fsp, coherent=True, second_nyquist=False,
            )
            res_inc = coherent_mirror_focusing(
                mf_svd, rho_m, tau0_sys_s, omega, d_grid_m, upsample=upsample,
                first_significant_peak=use_fsp, coherent=False, second_nyquist=True,
            )
            res_wls = wls_toa_ranging(
                mf_svd, rho_m, tau0_sys_s, omega, d_min_m=d_min_m, d_max_m=d_max_m,
                upsample=upsample, first_significant_peak=use_fsp,
            )
            res_main = coherent_mirror_focusing(
                mf_svd, rho_m, tau0_sys_s, omega, d_grid_m, upsample=upsample,
                first_significant_peak=use_fsp, coherent=True, second_nyquist=True,
            )

            preds = {
                "Single-ch (Uncal)": res_u1["d_hat_m"],
                "Single-ch (Cal+SVD)": res_s1["d_hat_m"],
                "63-ch Coherent 1st-Nyq": res_1st["d_hat_m"],
                "63-ch Incoherent": res_inc["d_hat_m"],
                "63-ch Huber WLS-TOA": res_wls["d_hat_m"],
                "63-ch Coherent 2nd-Nyq (Main)": res_main["d_hat_m"],
            }
            for m_name, d_pred in preds.items():
                err_cm = (d_pred - d_true_m) * 100.0
                err_dict[m_name].append(err_cm)
                detail_rows.append(
                    {
                        "split": split_name,
                        "group": grp["name"],
                        "distance_true_cm": d_true_m * 100.0,
                        "model": m_name,
                        "distance_pred_cm": d_pred * 100.0,
                        "error_cm": err_cm,
                        "abs_error_cm": abs(err_cm),
                        "top_peaks": str([(round(p[0] * 100.0, 2), round(p[1], 3)) for p in res_main["top_peaks"]]),
                    }
                )

            # Save representative focusing curves for plotting (e.g. near/mid/far)
            key = f"{split_name}::{grp['name']}"
            sample_curves[key] = {
                "d_grid_cm": d_grid_m * 100.0,
                "true_cm": d_true_m * 100.0,
                "J_coh": res_main["curve"],
                "J_incoh": res_inc["curve"],
                "J_1st_nyq": res_1st["curve"],
                "J_single_cal": res_s1["curve"],
                "d_hat_cm": res_main["d_hat_m"] * 100.0,
                "top_peaks": res_main["top_peaks"],
            }

        for m_name in model_names:
            metrics = _compute_error_metrics(err_dict[m_name])
            summary_rows.append({"split": split_name, "model": m_name, **metrics})

    return {
        "summary": summary_rows,
        "details": detail_rows,
        "sample_curves": sample_curves,
    }
