"""Unit and real-data verification tests for `common/`."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

# Ensure repo root is importable when invoked as `python tests/test_common.py`
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from common import (  # noqa: E402
    AMP_REF,
    BAND_FULL,
    BAND_WORK,
    BW,
    CHIRP_SLOPE,
    C_LIGHT,
    FS,
    F_START,
    F_STOP,
    NP,
    N_ROWS,
    N_RX_CHANNELS,
    TP,
    TS,
    TX_COL_IN_ROW_IDX,
    TX_ROW_IDX,
    Z_ROWS_CM,
    align_empty_field_group,
    align_record_to_ref,
    channel_id_from_rk,
    delay_2nd_nyquist,
    estimate_record_delay_2nd_nyq,
    eval_analytic_at_tau,
    eval_coherent_2nd_nyquist,
    generate_lfm_reference,
    get_channel_table,
    get_data_root,
    get_direct_wave_channel_ids,
    get_imaging_dir,
    get_imaging_positions_m,
    get_lfm_reference_pos_spec,
    get_pos_freqs,
    get_ranging_dir,
    get_repo_root,
    get_row_rx_indices,
    get_tx_rx_positions_m,
    irfft_from_pos_freq,
    list_imaging_groups,
    list_ranging_groups,
    load_empty_field_dataset,
    load_group_aligned_cycles,
    matched_filter_analytic,
    parse_distance_m,
    read_dat_packets,
    rfft_pos_freq,
    shift_2nd_nyquist,
)
from common.radar_io import _read_dat_packets_general  # noqa: E402


def _synthesize_continuous_2nd_nyq_delayed(tau_s: float) -> np.ndarray:
    """Directly sample continuous RF LFM signal s_R(t - tau) cyclically on [0, TP)."""
    n = np.arange(NP, dtype=np.float64)
    # Cyclic evaluation modulo TP reproduces periodic LFM transmission
    t_eff = (n * TS - tau_s) % TP
    win = 0.54 - 0.46 * np.cos(2.0 * np.pi * t_eff / ((NP - 1) * TS))
    phi_d = 2.0 * np.pi * (F_START * t_eff + 0.5 * CHIRP_SLOPE * t_eff**2)
    return AMP_REF * win * np.cos(2.0 * np.pi * FS * (n * TS - tau_s) - phi_d)


class TestConfigAndGeometry(unittest.TestCase):
    """Verify physical constants, path resolution, array coordinates, and file grouping."""

    def test_constants_and_paths(self) -> None:
        self.assertEqual(C_LIGHT, 299792458.0)
        self.assertEqual(FS, 4e9)
        self.assertAlmostEqual(TS, 2.5e-10)
        self.assertEqual(NP, 4000)
        self.assertAlmostEqual(TP, 1e-6)
        self.assertAlmostEqual(BW, 1.4e9)
        self.assertTrue(np.isclose(CHIRP_SLOPE, 1.4e15, rtol=1e-12))
        self.assertEqual(TX_ROW_IDX, 3)
        self.assertEqual(TX_COL_IN_ROW_IDX, 3)
        self.assertEqual(len(Z_ROWS_CM), N_ROWS)

        self.assertTrue(get_repo_root().is_dir())
        data_root = get_data_root()
        self.assertTrue(data_root.is_dir())
        self.assertTrue(get_ranging_dir().is_dir())
        self.assertTrue(get_imaging_dir().is_dir())

    def test_staggered_array_geometry(self) -> None:
        table = get_channel_table()
        self.assertEqual(len(table), N_RX_CHANNELS)
        self.assertEqual(len(get_row_rx_indices(4)), 7)
        for r in (1, 2, 3, 5, 6, 7, 8):
            self.assertEqual(len(get_row_rx_indices(r)), 8)

        with self.assertRaises(KeyError):
            channel_id_from_rk(4, 4)

        ch11 = table[channel_id_from_rk(1, 1)]
        self.assertEqual(ch11.grid_col, 1)
        self.assertAlmostEqual(ch11.x_local_cm, 24.5)
        self.assertAlmostEqual(ch11.z_cm, 75.5)

        ch21 = table[channel_id_from_rk(2, 1)]
        self.assertEqual(ch21.grid_col, 2)
        self.assertAlmostEqual(ch21.x_local_cm, 21.0)
        self.assertAlmostEqual(ch21.z_cm, 68.5)

        ch43 = table[channel_id_from_rk(4, 3)]
        self.assertEqual(ch43.grid_col, 6)
        self.assertAlmostEqual(ch43.x_local_cm, 7.0)
        self.assertAlmostEqual(ch43.z_cm, 54.5)
        self.assertAlmostEqual(ch43.rho_m, 0.07)

        tx_pos, rx_pos, rho_m = get_tx_rx_positions_m(x_j_m=0.5)
        self.assertEqual(tx_pos.shape, (3,))
        self.assertEqual(rx_pos.shape, (63, 3))
        self.assertEqual(rho_m.shape, (63,))
        np.testing.assert_allclose(tx_pos, [0.5, 0.0, 0.545])
        np.testing.assert_allclose(np.linalg.norm(rx_pos - tx_pos, axis=1), rho_m)

        idw = get_direct_wave_channel_ids()
        self.assertEqual(len(idw), 6)
        self.assertTrue(np.all(rho_m[idw] <= 0.085))


class TestSecondNyquistSignalModel(unittest.TestCase):
    """Synthetic verification of 2nd-Nyquist spectral shift and coherent matched filtering."""

    def test_lfm_reference_and_rfft_roundtrip(self) -> None:
        s_ref = generate_lfm_reference()
        self.assertEqual(s_ref.shape, (NP,))
        self.assertAlmostEqual(float(np.max(np.abs(s_ref))), AMP_REF, delta=10.0)
        freqs = get_pos_freqs()
        self.assertEqual(freqs.shape, (NP // 2 + 1,))
        self.assertAlmostEqual(float(freqs[1] - freqs[0]), 1e6)

        spec = rfft_pos_freq(s_ref)
        recon = irfft_from_pos_freq(spec)
        np.testing.assert_allclose(recon, s_ref, atol=1e-9)

    def test_2nd_nyquist_delay_matches_continuous_rf_sampling(self) -> None:
        freqs = get_pos_freqs()
        spec_ref = get_lfm_reference_pos_spec()
        mask = (freqs >= BAND_WORK[0]) & (freqs <= BAND_WORK[1])

        # Half-sample fractional delay tau = 125.47 * TS
        tau_s = 125.47 * TS
        y_cont = _synthesize_continuous_2nd_nyq_delayed(tau_s)
        spec_cont = rfft_pos_freq(y_cont)
        spec_op = delay_2nd_nyquist(spec_ref, freqs, tau_s)

        rel_err = np.linalg.norm(spec_op[mask] - spec_cont[mask]) / np.linalg.norm(spec_cont[mask])
        self.assertLess(rel_err, 1e-3)

        # Compensating delay recovers original waveform
        spec_comp = shift_2nd_nyquist(spec_op, freqs, tau_s)
        np.testing.assert_allclose(spec_comp, spec_ref, rtol=1e-12, atol=1e-9)

    def test_matched_filter_upsample_invariance_and_coherent_phase(self) -> None:
        freqs = get_pos_freqs()
        spec_ref = get_lfm_reference_pos_spec()

        # Peak amplitude invariance across upsample factors
        peaks = []
        for up in (1, 4, 8, 16):
            mf = matched_filter_analytic(spec_ref, freqs, band=BAND_FULL, upsample=up)
            peaks.append(float(np.abs(mf[0])))
        for p in peaks[1:]:
            self.assertAlmostEqual(p, peaks[0], places=6)

        # Sub-sample fractional delays: 2nd-Nyq coherent demodulation yields phase ~0 rad
        # while 1st-Nyq (undemodulated) phase wraps near pi at half-sample offset.
        for frac in (0.15, 0.50, 0.73):
            tau_s = (80.0 + frac) * TS
            spec_delayed = delay_2nd_nyquist(spec_ref, freqs, tau_s)
            mf_up = matched_filter_analytic(spec_delayed, freqs, band=BAND_FULL, upsample=16)

            val_2nd = eval_coherent_2nd_nyquist(mf_up, upsample=16, tau_s=tau_s)
            val_1st = eval_analytic_at_tau(mf_up, upsample=16, tau_s=tau_s)

            phase_2nd = abs(float(np.angle(val_2nd)))
            phase_1st = abs(float(np.angle(val_1st)))
            self.assertLess(phase_2nd, 1e-3, f"Expected ~0 phase for frac={frac}, got {phase_2nd}")
            if abs(frac - 0.5) < 0.05:
                self.assertGreater(phase_1st, 2.5, f"1st-Nyq should fail near pi at half-sample, got {phase_1st}")

        # Vectorized batch evaluation over (63,) and (63, 5)
        mf_batch = matched_filter_analytic(
            np.tile(spec_ref, (63, 1)), freqs, band=BAND_FULL, upsample=8
        )
        taus_1d = np.linspace(1e-8, 5e-8, 63)
        out_1d = eval_coherent_2nd_nyquist(mf_batch, upsample=8, tau_s=taus_1d)
        self.assertEqual(out_1d.shape, (63,))
        taus_2d = np.linspace(1e-8, 5e-8, 63 * 5).reshape(63, 5)
        out_2d = eval_coherent_2nd_nyquist(mf_batch, upsample=8, tau_s=taus_2d)
        self.assertEqual(out_2d.shape, (63, 5))

    def test_synthetic_63ch_subsample_alignment(self) -> None:
        rng = np.random.default_rng(42)
        freqs = get_pos_freqs()
        spec_ref_1ch = get_lfm_reference_pos_spec()
        # Construct 63 channels with distinct amplitudes and fixed delays
        gains = rng.uniform(0.4, 1.5, size=(63, 1))
        ch_taus = rng.uniform(5e-9, 25e-9, size=(63,))
        ref_spec = gains * delay_2nd_nyquist(spec_ref_1ch[None, :], freqs, ch_taus)
        ref_time = irfft_from_pos_freq(ref_spec, n=NP)

        true_dt = 374.6134e-9  # ~1498.4536 * TS (fractional ~0.4536 Ts)
        delayed_spec = delay_2nd_nyquist(ref_spec, freqs, true_dt)
        delayed_time = irfft_from_pos_freq(delayed_spec, n=NP)

        dt_hat, _ = estimate_record_delay_2nd_nyq(delayed_spec, ref_spec, freqs=freqs)
        self.assertLess(abs(dt_hat - true_dt), 1e-13)

        al_2nd, _, info_2nd = align_record_to_ref(delayed_time, ref_time, mode="2nd_nyq")
        _, _, info_1st = align_record_to_ref(delayed_time, ref_time, mode="1st_nyq")
        _, _, info_1st_env = align_record_to_ref(delayed_time, ref_time, mode="1st_nyq_env")

        self.assertLess(info_2nd["residual_all_db"], -100.0)
        self.assertGreater(info_1st["residual_all_db"], -5.0)
        self.assertGreater(info_1st_env["residual_all_db"], 4.0)
        np.testing.assert_allclose(al_2nd, ref_time, rtol=1e-5, atol=1e-2)


class TestRealDatasets(unittest.TestCase):
    """Verify binary I/O, dataset counts, period folding, and 2nd-Nyquist real alignment."""

    def test_fast_vs_general_dat_reader(self) -> None:
        empty_groups = list_ranging_groups("空场数据")
        self.assertEqual(len(empty_groups), 10)
        sample_file = empty_groups[0]["row_files"][3]
        pkts_fast, cnts_fast = read_dat_packets(sample_file)
        pkts_gen, cnts_gen = _read_dat_packets_general(sample_file.read_bytes(), sample_file)
        np.testing.assert_array_equal(cnts_fast, cnts_gen)
        self.assertEqual(len(pkts_fast), len(pkts_gen))
        for a, b in zip(pkts_fast, pkts_gen):
            np.testing.assert_array_equal(a, b)
            self.assertEqual(a.shape, (8, 16000))

    def test_ranging_and_imaging_group_counts(self) -> None:
        self.assertEqual(parse_distance_m("data1-42cm"), 0.42)
        self.assertIsNone(parse_distance_m("data1"))

        metal_ranging = list_ranging_groups("金属板数据")
        wall_ranging = list_ranging_groups("墙体数据")
        self.assertEqual(len(metal_ranging), 20)
        self.assertEqual(len(wall_ranging), 20)
        self.assertAlmostEqual(metal_ranging[0]["distance_m"], 0.69)
        self.assertAlmostEqual(wall_ranging[0]["distance_m"], 0.42)

        # Verify sync_packet_cnt intersection handles wall data10-82cm mismatch cleanly
        w10, diag_w10 = load_group_aligned_cycles(wall_ranging[9]["row_files"])
        self.assertEqual(w10.shape, (63, 4000))
        self.assertEqual(diag_w10["common_sync_cnts"], [398, 399])

        wall_img = list_imaging_groups(get_imaging_dir("墙体"))
        metal_img = list_imaging_groups(get_imaging_dir("金属柱和金属铲"))
        self.assertEqual(len(wall_img), 33)
        self.assertEqual(len(metal_img), 27)
        self.assertTrue(
            all(g.timestamp != "2026-11-12-22-50-31" for g in metal_img),
            "0-byte incomplete timestamp must be skipped",
        )
        np.testing.assert_allclose(get_imaging_positions_m(33, "wall")[[0, -1]], [-0.20, 1.40])
        np.testing.assert_allclose(get_imaging_positions_m(27, "metal")[[0, -1]], [0.00, 1.30])

        # Load one group from each imaging scene to verify end-to-end
        w_sig, w_diag = load_group_aligned_cycles(wall_img[0].row_files)
        m_sig, m_diag = load_group_aligned_cycles(metal_img[0].row_files)
        self.assertEqual(w_sig.shape, (63, 4000))
        self.assertEqual(m_sig.shape, (63, 4000))
        self.assertLess(w_diag["period_rel_diff"], 0.05)
        self.assertLess(m_diag["period_rel_diff"], 0.05)

    def test_empty_field_periodicity_and_alignment_ablation(self) -> None:
        empty_q4, diags_q4 = load_empty_field_dataset(q_mode="Q4")
        empty_q3, diags_q3 = load_empty_field_dataset(q_mode="Q3")
        self.assertEqual(empty_q4.shape, (10, 63, 4000))
        self.assertEqual(empty_q3.shape, (10, 63, 4000))

        q4_rels = [d["q4_rel_diff"] for d in diags_q4]
        q3_rels = [d["q3_rel_diff"] for d in diags_q3]
        q4_stds = [d["q4_std_rel"] for d in diags_q4]
        q3_stds = [d["q3_std_rel"] for d in diags_q3]

        self.assertTrue(all(r < 0.08 for r in q4_rels))
        self.assertTrue(all(r < 0.08 for r in q3_rels))

        # Check alignment across all 10 empty-field records against data1 (ref_idx=0) and data9 (ref_idx=8)
        res_ref0_2nd = align_empty_field_group(empty_q4, ref_idx=0, mode="2nd_nyq")
        res_ref0_1st = align_empty_field_group(empty_q4, ref_idx=0, mode="1st_nyq")
        res_ref0_1st_env = align_empty_field_group(empty_q4, ref_idx=0, mode="1st_nyq_env")

        res_ref8_2nd = align_empty_field_group(empty_q4, ref_idx=8, mode="2nd_nyq")
        res_ref8_1st = align_empty_field_group(empty_q4, ref_idx=8, mode="1st_nyq")
        res_ref8_1st_env = align_empty_field_group(empty_q4, ref_idx=8, mode="1st_nyq_env")

        # 2nd-Nyquist strictly beats 1st-Nyquist on direct-wave and full-array residuals
        self.assertLess(res_ref0_2nd["mean_nonref_dw_db"], res_ref0_1st["mean_nonref_dw_db"])
        self.assertLess(res_ref0_2nd["mean_nonref_all_db"], res_ref0_1st["mean_nonref_all_db"])
        self.assertLess(res_ref8_2nd["mean_nonref_dw_db"], res_ref8_1st["mean_nonref_dw_db"])
        self.assertLess(res_ref8_2nd["mean_nonref_all_db"], res_ref8_1st["mean_nonref_all_db"])

        # For half-sample offset records (data7..data10 vs data1), verify 2nd-Nyq < -11 dB on I_dw
        # while 1st-Nyq stays worse than -5 dB (and 1st_nyq_env > +4 dB).
        for m in (6, 7, 8, 9):
            self.assertLess(res_ref0_2nd["residual_dw_db"][m], -11.0)
            self.assertGreater(res_ref0_1st["residual_dw_db"][m], -5.0)
            self.assertGreater(res_ref0_1st_env["residual_dw_db"][m], 4.0)

        print("\n=== Period Consistency Stats (空场数据 data1..data10) ===")
        print(
            f"Q4 rel_diff mean={np.mean(q4_rels):.4f} (range {min(q4_rels):.4f}..{max(q4_rels):.4f}), "
            f"unbiased std_rel mean={np.mean(q4_stds):.4f}"
        )
        print(
            f"Q3 rel_diff mean={np.mean(q3_rels):.4f} (range {min(q3_rels):.4f}..{max(q3_rels):.4f}), "
            f"unbiased std_rel mean={np.mean(q3_stds):.4f}"
        )

        print("\n=== Empty-Field Alignment Residual Ablation (dB) ===")
        print(
            f"[ref=data1] mean non-ref DW:  2nd_nyq={res_ref0_2nd['mean_nonref_dw_db']:.2f} dB | "
            f"1st_nyq={res_ref0_1st['mean_nonref_dw_db']:.2f} dB | "
            f"1st_nyq_env={res_ref0_1st_env['mean_nonref_dw_db']:.2f} dB"
        )
        print(
            f"[ref=data1] mean non-ref All: 2nd_nyq={res_ref0_2nd['mean_nonref_all_db']:.2f} dB | "
            f"1st_nyq={res_ref0_1st['mean_nonref_all_db']:.2f} dB | "
            f"1st_nyq_env={res_ref0_1st_env['mean_nonref_all_db']:.2f} dB"
        )
        print(
            f"[ref=data9] mean non-ref DW:  2nd_nyq={res_ref8_2nd['mean_nonref_dw_db']:.2f} dB | "
            f"1st_nyq={res_ref8_1st['mean_nonref_dw_db']:.2f} dB | "
            f"1st_nyq_env={res_ref8_1st_env['mean_nonref_dw_db']:.2f} dB"
        )
        print(
            f"[ref=data9] mean non-ref All: 2nd_nyq={res_ref8_2nd['mean_nonref_all_db']:.2f} dB | "
            f"1st_nyq={res_ref8_1st['mean_nonref_all_db']:.2f} dB | "
            f"1st_nyq_env={res_ref8_1st_env['mean_nonref_all_db']:.2f} dB"
        )
        for m in range(10):
            print(
                f"  data{m+1:2d} vs data1: dt={res_ref0_2nd['delays_s'][m]*1e9:8.4f} ns | "
                f"DW(2nd={res_ref0_2nd['residual_dw_db'][m]:6.2f}, "
                f"1st={res_ref0_1st['residual_dw_db'][m]:6.2f}, "
                f"1st_env={res_ref0_1st_env['residual_dw_db'][m]:6.2f}) dB"
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
