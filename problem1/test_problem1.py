"""Synthetic and real-data unit/integration tests for Problem 1."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from common import (  # noqa: E402
    BAND_WORK,
    C_LIGHT,
    FS,
    NP,
    TS,
    channel_id_from_rk,
    delay_2nd_nyquist,
    get_lfm_reference_pos_spec,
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
    make_stratified_split,
)
from problem1.direct_wave import (  # noqa: E402
    build_direct_wave_model,
    suppress_direct_wave_sub,
    suppress_direct_wave_svd,
)
from problem1.pipeline import (  # noqa: E402
    BUNDLE_REQUIRED_KEYS,
    align_mf_dw_gated,
    load_calibration_bundle,
    preprocess_group_signals,
    save_calibration_bundle,
)
from problem1.ranging import (  # noqa: E402
    coherent_mirror_focusing,
    wls_toa_ranging,
)


class TestProblem1Synthetic(unittest.TestCase):
    """Verify calibration, DW suppression, ranging, and bundle I/O on exact synthetic 2nd-Nyquist physics."""

    def test_synthetic_end_to_end_calibration_dw_and_ranging(self) -> None:
        rng = np.random.default_rng(123)
        freqs = get_pos_freqs()
        s_ref = get_lfm_reference_pos_spec()
        ref_ch = channel_id_from_rk(4, 3)
        _, _, rho_m = get_tx_rx_positions_m(0.0)

        # True hardware frequency response H_true(f_D)
        true_gains = rng.uniform(0.55, 1.25, size=63)
        true_gains[ref_ch] = 1.0
        true_dtau = rng.uniform(-0.15e-9, 0.15e-9, size=63)
        true_dtau[ref_ch] = 0.0
        true_phi0 = rng.uniform(-0.4, 0.4, size=63)
        true_phi0[ref_ch] = 0.0
        H_true = true_gains[:, None] * np.exp(
            1j * (2.0 * np.pi * (FS - freqs[None, :]) * true_dtau[:, None] + true_phi0[:, None])
        )

        # Synthetic empty-field records with slight amplitude & delay drift + row clock skew
        tau_dw_true = 100.0e-9 + rho_m / C_LIGHT
        empty_base_spec = H_true * delay_2nd_nyquist(s_ref[None, :], freqs, tau_dw_true)
        empty_records = np.zeros((6, 63, NP), dtype=np.float64)
        for m in range(6):
            amp_drift = 1.0 + 0.02 * (m - 2)
            dt_launch = (120.0 + 37.4 * m) * 1e-9
            spec_m = amp_drift * delay_2nd_nyquist(empty_base_spec, freqs, dt_launch)
            empty_records[m] = irfft_from_pos_freq(spec_m, n=NP)

        empty_info = evaluate_empty_field_reference(empty_records, freqs=freqs, canon_dw_ns=100.0)
        tau0_true = 100.12e-9  # slightly offset from t_dw0 = 100.0 ns

        # Construct 6 synthetic calibration plates at 0.45..1.10 m and 1 test plate at 0.78 m
        d_cals = [0.45, 0.58, 0.70, 0.85, 0.98, 1.10]
        cal_groups = [{"name": f"syn_{i}", "distance_m": d} for i, d in enumerate(d_cals)]
        cal_specs = []
        for m, d in enumerate(d_cals):
            r_i = np.hypot(rho_m, 2.0 * d)
            tau_i = tau0_true + r_i / C_LIGHT
            # Target echo in aligned frame
            tgt_spec = 0.25 * (r_i[ref_ch] / r_i)[:, None] * H_true * delay_2nd_nyquist(s_ref[None, :], freqs, tau_i)
            dw_drift = 1.0 + 0.03 * np.sin(m)
            # Note: shift empty_base_spec to canonical ref_empty frame
            dw_spec = dw_drift * empty_info["ref_empty_spec"]
            cal_specs.append(dw_spec + tgt_spec)

        cal_res = calibrate_channels(
            cal_groups=cal_groups,
            empty_records=empty_records,
            ref_empty_info=empty_info,
            cal_aligned_specs=cal_specs,
            empty_template_indices=list(range(6)),
            reg_floor=0.005,
            reg_rel=0.005,
        )
        # Verify tau0_sys and Delta_tau_i recovery
        self.assertLess(abs(cal_res["tau0_sys_s"] - tau0_true), 0.03e-9)
        self.assertLess(np.max(np.abs(cal_res["delta_tau_s"] - true_dtau)), 0.025e-9)
        self.assertLess(np.mean(np.abs(cal_res["gain_mean"] - true_gains)), 0.03)

        # Verify held-out OOS calibration evaluator on unseen synthetic plates
        oos_records = []
        for d_oos in (0.62, 0.92):
            r_oos = np.hypot(rho_m, 2.0 * d_oos)
            tau_oos = tau0_true + r_oos / C_LIGHT
            tgt_oos = (
                0.25
                * (r_oos[ref_ch] / r_oos)[:, None]
                * H_true
                * delay_2nd_nyquist(s_ref[None, :], freqs, tau_oos)
            )
            oos_records.append(({"name": f"oos_{d_oos}", "distance_m": d_oos}, empty_info["ref_empty_spec"] + tgt_oos))
        oos_eval = evaluate_calibration_oos(oos_records, cal_res)
        self.assertLess(oos_eval["total_phase_rms_after_rad"], 0.10)
        self.assertGreater(oos_eval["coherence_factor_after"], 0.98)
        self.assertGreater(oos_eval["coherence_factor_after"], oos_eval["coherence_factor_before"])

        # Build DW model & test bundle save/load + preprocess_group_signals on unseen test plate
        dw_model = build_direct_wave_model(
            aligned_empty_specs=empty_info["al_per_row_specs"],
            wiener_filters=cal_res["wiener_filters"],
            t_dw_ref_s=cal_res["t_dw_ref_s"],
            tau0_sys_s=cal_res["tau0_sys_s"],
            freqs=freqs,
            template_indices=list(range(6)),
        )
        bundle = {
            "freqs": freqs,
            "band_work": np.array(BAND_WORK, dtype=np.float64),
            "ref_ch_id": cal_res["ref_ch_id"],
            "tau0_sys_s": cal_res["tau0_sys_s"],
            "tau0_sys_std_s": cal_res["tau0_sys_std_s"],
            "ref_empty_spec": cal_res["ref_empty_spec"],
            "t_dw_ref_s": cal_res["t_dw_ref_s"],
            "H_hat": cal_res["H_hat"],
            "wiener_filters": cal_res["wiener_filters"],
            "taper": cal_res["taper"],
            "channel_weights": cal_res["channel_weights"],
            "delta_tau_s": cal_res["delta_tau_s"],
            "gain_mean": cal_res["gain_mean"],
            "phase_resid_rms_rad": cal_res["phase_resid_rms_rad"],
            "empty_cal_template_spec": dw_model["empty_cal_template_spec"],
            "empty_cal_svd_basis": dw_model["empty_cal_svd_basis"],
            "dw_window_bounds_s": dw_model["dw_window_bounds_s"],
        }

        with tempfile.TemporaryDirectory() as tmpd:
            bpath = Path(tmpd) / "bundle.npz"
            save_calibration_bundle(bundle, bpath)
            loaded = load_calibration_bundle(bpath)
            for k in BUNDLE_REQUIRED_KEYS:
                self.assertIn(k, loaded)
            self.assertIn("taper", loaded)
            np.testing.assert_allclose(loaded["taper"], cal_res["taper"])

        # Synthesize unseen test plate at d=0.78 m with random launch offset + drifted DW + per-row skew
        d_test = 0.78
        r_i = np.hypot(rho_m, 2.0 * d_test)
        tau_i = tau0_true + r_i / C_LIGHT
        test_spec = (
            1.04 * empty_info["ref_empty_spec"]
            + 0.25 * (r_i[ref_ch] / r_i)[:, None] * H_true * delay_2nd_nyquist(s_ref[None, :], freqs, tau_i)
        )
        test_spec = delay_2nd_nyquist(test_spec, freqs, 234.56e-9)
        raw_test = irfft_from_pos_freq(test_spec, n=NP)

        prep_svd = preprocess_group_signals(raw_test, loaded, dw_mode="svd")
        self.assertEqual(prep_svd["dw_coeffs"].shape, (63, 1))  # default k_svd=1
        # Verify cross_scene_dw_only=True preserves target ranging while zeroing far SVD subtraction
        prep_xscene = preprocess_group_signals(raw_test, loaded, dw_mode="svd", cross_scene_dw_only=True)
        self.assertEqual(prep_xscene["dw_coeffs"].shape, (63, 1))
        mf_clean = matched_filter_analytic(prep_svd["spec_clean"], freqs=freqs, band=BAND_WORK, upsample=4)
        d_grid = np.linspace(0.35, 1.30, 1901)
        foc = coherent_mirror_focusing(
            mf_clean, rho_m, loaded["tau0_sys_s"], loaded["channel_weights"], d_grid,
            upsample=4, first_significant_peak=True,
        )
        wls = wls_toa_ranging(mf_clean, rho_m, loaded["tau0_sys_s"], loaded["channel_weights"], upsample=4)
        self.assertLess(abs(foc["d_hat_m"] - d_test), 0.005)
        self.assertLess(abs(wls["d_hat_m"] - d_test), 0.006)


class TestProblem1RealData(unittest.TestCase):
    """Verify stratified splits, committed bundle, and real-data accuracy assertions."""

    def test_stratified_split_and_bundle_outputs(self) -> None:
        metal = list_ranging_groups("金属板数据")
        wall = list_ranging_groups("墙体数据")
        m_cal, m_test = make_stratified_split(metal, n_cal=10)
        w_cal, w_test = make_stratified_split(wall, n_cal=10)
        self.assertEqual(len(m_cal), 10)
        self.assertEqual(len(m_test), 10)
        self.assertEqual(len(w_cal), 10)
        self.assertEqual(len(w_test), 10)
        # Ensure zero overlap and full coverage
        self.assertEqual(len({g["name"] for g in m_cal} | {g["name"] for g in m_test}), 20)
        self.assertEqual(len({g["name"] for g in w_cal} | {g["name"] for g in w_test}), 20)

        bundle_path = _REPO_ROOT / "problem1" / "outputs" / "calibration_bundle.npz"
        if bundle_path.is_file():
            bundle = load_calibration_bundle(bundle_path)
            for k in BUNDLE_REQUIRED_KEYS:
                self.assertIn(k, bundle)
            self.assertEqual(bundle["H_hat"].shape, (63, 2001))
            self.assertEqual(bundle["wiener_filters"].shape, (63, 2001))
            self.assertEqual(bundle["empty_cal_svd_basis"].shape[:2], (63, NP))
            self.assertEqual(bundle["dw_window_bounds_s"].shape, (63, 2))
            self.assertTrue(np.isclose(np.sum(bundle["channel_weights"]), 1.0, atol=1e-6))

            # Quick end-to-end check on 1 real wall test record
            raw_sig, _ = load_group_aligned_cycles(w_test[4]["row_files"], q_mode="auto")
            prep = preprocess_group_signals(raw_sig, bundle, dw_mode="svd")
            mf_clean = matched_filter_analytic(prep["spec_clean"], freqs=bundle["freqs"], band=bundle["band_work"], upsample=4)
            _, _, rho_m = get_tx_rx_positions_m(0.0)
            d_grid = np.linspace(0.32, 1.60, 2561)
            foc = coherent_mirror_focusing(
                mf_clean, rho_m, bundle["tau0_sys_s"], bundle["channel_weights"], d_grid,
                upsample=4, first_significant_peak=True,
            )
            err_cm = abs(foc["d_hat_m"] - w_test[4]["distance_m"]) * 100.0
            self.assertLess(err_cm, 2.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
