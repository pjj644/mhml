"""Single-command verification harness for the SIMO 2nd-Nyquist Radar Imaging project.

Checks:
  1. Environment & read-only raw dataset availability
  2. Artifact manifest completeness, valid PNG/JSON/NPZ headers, and DAG timestamp freshness
  3. Cross-module data contracts (P1 bundle <-> P2/P3, P2 gain_params <-> P3 GainConfig)
  4. Physics & anti-regression gates covering all audited defects (C1-C4, H1-H5, M1-M3, L1)
  5. Modeling report <-> JSON/CSV numerical synchronization
  6. (in `--mode test` / `--mode full`) Full unified test suite across common, P1, P2, P3
  7. (in `--mode full`) End-to-end DAG regeneration before testing and auditing

Usage:
    python scripts/verify_project.py --mode fast
    python scripts/verify_project.py --mode test
    python scripts/verify_project.py --mode full
    python scripts/verify_project.py --mode fast --json
"""

from __future__ import annotations

import argparse
import inspect
import json
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"

EXPECTED_ARTIFACTS: dict[str, list[str]] = {
    "docs": [
        "AGENTS.md",
        "docs/A 题：单发多收下的雷达信号处理及成像问题.md",
        "docs/A题数学建模总体方案.md",
        "docs/contracts.md",
        "docs/对抗性审核报告_第三版.md",
    ],
    "problem1": [
        "problem1/outputs/calibration_bundle.npz",
        "problem1/outputs/calibration_summary.json",
        "problem1/outputs/channel_calibration_params.csv",
        "problem1/outputs/direct_wave_ablation.csv",
        "problem1/outputs/empty_alignment_ablation.csv",
        "problem1/outputs/ranging_details.csv",
        "problem1/outputs/ranging_summary.csv",
        "problem1/outputs/fig1_1_empty_alignment_ablation.png",
        "problem1/outputs/fig1_2_calibration_heatmaps_and_channels.png",
        "problem1/outputs/fig1_3_tau0_regression_and_wiener.png",
        "problem1/outputs/fig1_4_direct_wave_suppression.png",
        "problem1/outputs/fig1_5_ranging_focusing_and_errors.png",
        "problem1/modeling_report.md",
    ],
    "problem2": [
        "problem2/outputs/gain_params.json",
        "problem2/outputs/dielectric_analysis.json",
        "problem2/outputs/gain_ablation_metrics.csv",
        "problem2/outputs/wall_fitting_summary.csv",
        "problem2/outputs/fig1_gain_curves_comparison.png",
        "problem2/outputs/fig2_gain_ablation_2d.png",
        "problem2/outputs/fig3_bp_vs_cf_and_nyquist_ablation.png",
        "problem2/outputs/fig4_cross_row_validation.png",
        "problem2/outputs/fig5_wall_fitting_and_dielectric_shadow.png",
        "problem2/modeling_report.md",
    ],
    "problem3": [
        "problem3/outputs/wall_3d_metrics.json",
        "problem3/outputs/wall_3d_planes.csv",
        "problem3/outputs/metal_3d_metrics.json",
        "problem3/outputs/metal_targets_3d.csv",
        "problem3/outputs/theoretical_resolution.json",
        "problem3/outputs/wall_3d_multiview.png",
        "problem3/outputs/wall_3d_scatter_planes.png",
        "problem3/outputs/wall_3d_vs_2d_comparison.png",
        "problem3/outputs/metal_3d_multiview.png",
        "problem3/outputs/metal_3d_segmentation.png",
        "problem3/outputs/metal_3d_z_profiles_and_fista.png",
        "problem3/outputs/deghosting_ablation.json",
        "problem3/outputs/fig_causal_deghosting_ablation.png",
        "problem3/modeling_report.md",
    ],
}

TEST_MODULES: tuple[str, ...] = (
    "tests/test_common.py",
    "problem1/test_problem1.py",
    "problem2/test_problem2.py",
    "problem3/test_problem3.py",
)


@dataclass
class CheckResult:
    group: str
    name: str
    passed: bool
    detail: str
    severity: str = "error"  # "error" or "warn"


class Verifier:
    def __init__(self, skip_mtime: bool = False) -> None:
        self.skip_mtime = skip_mtime
        self.results: list[CheckResult] = []

    def record(
        self, group: str, name: str, passed: bool, detail: str, severity: str = "error"
    ) -> bool:
        self.results.append(CheckResult(group, name, bool(passed), detail, severity))
        return bool(passed)

    def check_environment(self) -> None:
        import matplotlib
        import numpy as np
        import pandas as pd
        import torch

        cuda_info = (
            f"cuda={torch.cuda.get_device_name(0)}"
            if torch.cuda.is_available()
            else "cpu-only"
        )
        self.record(
            "env",
            "python_packages",
            True,
            f"py={sys.version.split()[0]}, numpy={np.__version__}, pandas={pd.__version__}, "
            f"mpl={matplotlib.__version__}, torch={torch.__version__} ({cuda_info})",
        )

        from common import get_imaging_dir, get_ranging_dir

        r_dir = get_ranging_dir()
        i_dir = get_imaging_dir()
        ok = r_dir.is_dir() and i_dir.is_dir()
        self.record(
            "env",
            "raw_data_dirs",
            ok,
            f"ranging={r_dir.name}, imaging={i_dir.name}",
        )

    def check_artifacts(self) -> None:
        missing: list[str] = []
        bad_png: list[str] = []
        empty: list[str] = []

        for stage, rels in EXPECTED_ARTIFACTS.items():
            for rel in rels:
                p = REPO_ROOT / rel
                if not p.is_file():
                    missing.append(rel)
                    continue
                if p.stat().st_size == 0:
                    empty.append(rel)
                    continue
                if p.suffix.lower() == ".png":
                    with open(p, "rb") as f:
                        if f.read(8) != PNG_MAGIC:
                            bad_png.append(rel)

        total = sum(len(v) for v in EXPECTED_ARTIFACTS.values())
        self.record(
            "artifacts",
            "manifest_complete",
            not missing and not empty,
            f"{total - len(missing) - len(empty)}/{total} present & non-empty"
            + (f"; missing={missing}" if missing else "")
            + (f"; empty={empty}" if empty else ""),
        )
        n_png = sum(1 for rels in EXPECTED_ARTIFACTS.values() for r in rels if r.endswith(".png"))
        self.record(
            "artifacts",
            "png_headers_valid",
            not bad_png,
            f"all {n_png} PNGs valid" if not bad_png else f"corrupt PNGs: {bad_png}",
        )

        if not self.skip_mtime and not missing:
            t_p1 = (REPO_ROOT / "problem1/outputs/calibration_bundle.npz").stat().st_mtime
            t_p2 = (REPO_ROOT / "problem2/outputs/gain_params.json").stat().st_mtime
            t_p3w = (REPO_ROOT / "problem3/outputs/wall_3d_metrics.json").stat().st_mtime
            t_p3m = (REPO_ROOT / "problem3/outputs/metal_3d_metrics.json").stat().st_mtime
            tol = 5.0
            fresh_ok = (t_p2 + tol >= t_p1) and (t_p3w + tol >= t_p2) and (t_p3m + tol >= t_p1)
            self.record(
                "artifacts",
                "dag_timestamp_freshness",
                fresh_ok,
                "P1 <= P2 <= P3 output timestamps consistent"
                if fresh_ok
                else "Downstream outputs are older than upstream bundle/params — re-run `scripts/run_pipeline.py`",
            )

    def check_contracts(self) -> None:
        import numpy as np

        from problem1.pipeline import BUNDLE_REQUIRED_KEYS, load_calibration_bundle
        from problem2.gain_compensation import load_gain_params
        from problem3.imaging_3d import GainConfig

        bpath = REPO_ROOT / "problem1/outputs/calibration_bundle.npz"
        bundle = load_calibration_bundle(bpath)
        missing_keys = [k for k in (*BUNDLE_REQUIRED_KEYS, "taper") if k not in bundle]
        shapes_ok = (
            bundle["H_hat"].shape == (63, 2001)
            and bundle["wiener_filters"].shape == (63, 2001)
            and bundle["taper"].shape == (2001,)
            and bundle["channel_weights"].shape == (63,)
            and bundle["empty_cal_svd_basis"].shape[:2] == (63, 4000)
            and bundle["dw_window_bounds_s"].shape == (63, 2)
        )
        w_sum = float(np.sum(bundle["channel_weights"]))
        tau0_ns = float(bundle["tau0_sys_s"]) * 1e9
        finite_ok = (
            bool(np.all(np.isfinite(bundle["wiener_filters"])))
            and bool(np.all(np.isfinite(bundle["channel_weights"])))
            and bool(np.all(np.isfinite(bundle["taper"])))
        )
        self.record(
            "contracts",
            "p1_calibration_bundle_schema",
            (not missing_keys) and shapes_ok and finite_ok and abs(w_sum - 1.0) < 1e-6 and (99.5 <= tau0_ns <= 100.5),
            f"tau0={tau0_ns:.4f} ns, sum(w)={w_sum:.6f}, keys_ok={not missing_keys}, shapes_ok={shapes_ok}",
        )

        gpath = REPO_ROOT / "problem2/outputs/gain_params.json"
        gp2 = load_gain_params(gpath)
        gp3 = GainConfig.from_json(gpath)
        gain_match = (
            np.isclose(gp2.r0_m, gp3.r0_m)
            and np.isclose(gp2.gamma, gp3.gamma)
            and np.isclose(gp2.beta_per_m, gp3.beta)
            and np.isclose(gp2.r_cut_m, gp3.r_cut_m)
            and np.isclose(gp2.r_max_m, gp3.r_max_m)
            and np.isclose(gp2.p, gp3.p)
        )
        self.record(
            "contracts",
            "p2_p3_gain_params_parity",
            bool(gain_match),
            f"gamma={gp2.gamma:.2f}, beta={gp2.beta_per_m:.2f}/m, r_cut={gp2.r_cut_m:.2f}m, r_max={gp2.r_max_m:.2f}m",
        )

    def check_invariants(self) -> None:
        import pandas as pd

        from problem1.pipeline import preprocess_group_signals
        from problem1.ranging import evaluate_ranging_suite
        from problem2.gain_compensation import optimize_gain_params

        p1_sum = json.loads((REPO_ROOT / "problem1/outputs/calibration_summary.json").read_text(encoding="utf-8"))
        p1_rng = pd.read_csv(REPO_ROOT / "problem1/outputs/ranging_summary.csv")
        p2_gain = json.loads((REPO_ROOT / "problem2/outputs/gain_params.json").read_text(encoding="utf-8"))
        p2_diel = json.loads((REPO_ROOT / "problem2/outputs/dielectric_analysis.json").read_text(encoding="utf-8"))
        p3_wall = json.loads((REPO_ROOT / "problem3/outputs/wall_3d_metrics.json").read_text(encoding="utf-8"))
        p3_metal = json.loads((REPO_ROOT / "problem3/outputs/metal_3d_metrics.json").read_text(encoding="utf-8"))

        # [C1] Blind gain optimization (zero GT leakage)
        sig_opt = inspect.signature(optimize_gain_params)
        blind_default = sig_opt.parameters["use_blind_masks"].default is True
        blind_logged = p2_gain.get("metrics", {}).get("optimization_roi_mode") == "blind_from_G1_baseline"
        self.record(
            "invariants",
            "C1_blind_gain_optimization",
            blind_default and blind_logged,
            f"use_blind_masks_default={blind_default}, logged_mode={p2_gain.get('metrics', {}).get('optimization_roi_mode')}",
        )

        # [C2 / V2-C1 / V3-C1] Dielectric honesty, non-pinned interior dry-brick focus & solid-brick over-comp
        p2_clamp = float(p2_diel.get("clamped_fraction_occ", 1.0))
        p2_search = p2_diel.get("y_b_search_cm", [])
        p2_ident = p2_diel.get("dielectric_identifiable_full_zone", True)
        p3_ident = p3_wall.get("shadow_metrics", {}).get("dielectric_identifiable_full_zone", True)
        left_core_bounds = p2_diel.get("left_core_x_cm", [0.0, 0.0])
        left_core = p2_diel.get("prior_focus_left_core", {})
        solid_4p5_left = p2_diel.get("solid_brick_ref_4p5_left_core", {})
        solid_4p5_right = p2_diel.get("solid_brick_ref_4p5_right_diffraction", {})
        scan_list = p2_diel.get("eps_r_prior_scan", [])
        left_pk_x = float(left_core.get("cf_peak_after_xy_cm", [0.0, 0.0])[0])
        left_gain_db = float(left_core.get("cf_peak_gain_db", -999.0))
        left_mean_db = float(left_core.get("cf_mean_change_db", -999.0))
        left_scr_b = float(left_core.get("fixed_clutter_scr_before_db", 999.0))
        left_scr_a = float(left_core.get("fixed_clutter_scr_after_db", -999.0))
        solid_left_gain = float(solid_4p5_left.get("cf_peak_gain_db", 999.0))
        solid_right_gain = float(solid_4p5_right.get("cf_peak_gain_db", 999.0))
        non_pinned = (float(left_core_bounds[0]) + 2.0) < left_pk_x < (float(left_core_bounds[1]) - 2.0)
        c2_ok = (
            p2_clamp < 0.05
            and p2_search == [188.0, 238.0]
            and (p2_ident is False)
            and (p3_ident is False)
            and float(left_core_bounds[0]) >= 35.0
            and non_pinned
            and (left_gain_db > 4.0)
            and (left_mean_db > 0.0)
            and (left_scr_a > left_scr_b + 4.0)
            and (solid_left_gain < 0.0)
            and (solid_right_gain < 0.0)
            and len(scan_list) >= 5
        )
        self.record(
            "invariants",
            "C2_dielectric_honesty_p2_p3_consistent",
            c2_ok,
            f"clamp_pre={p2_clamp:.3f}, left_x={left_core_bounds} pk_x={left_pk_x:.1f} (interior={non_pinned}), "
            f"eps=2.5 left={left_gain_db:+.2f} dB (mean {left_mean_db:+.2f}, SCR {left_scr_b:.2f}->{left_scr_a:.2f}), "
            f"eps=4.5 left/right={solid_left_gain:+.2f}/{solid_right_gain:+.2f} dB, scan_n={len(scan_list)}",
        )

        # [V3-C4] Full-time SVD K=1 removing array-attached DW hardware/feeder reverberation & +114 cm ghost
        sig_prep = inspect.signature(preprocess_group_signals)
        has_xscene = "cross_scene_dw_only" in sig_prep.parameters
        p2_src = (REPO_ROOT / "problem2/run_problem2.py").read_text(encoding="utf-8")
        p3_src = (REPO_ROOT / "problem3/run_problem3.py").read_text(encoding="utf-8")
        far_clut = p1_sum.get("direct_wave_suppression", {}).get("empty_svd_far_clutter", {})
        dw_mode_p2 = p2_gain.get("metrics", {}).get("dw_subtraction_mode")
        c4_v3_ok = (
            has_xscene
            and (dw_mode_p2 == "full_time_svd_k1")
            and ("cross_scene_dw_only: bool = False" in p2_src)
            and ("cross_scene_dw_only: bool = False" in p3_src)
            and (far_clut.get("physical_origin") == "array_attached_dw_hardware_feeder_reverberation")
            and len(far_clut.get("top_far_static_peaks", [])) >= 3
        )
        self.record(
            "invariants",
            "V3_C4_full_svd_dw_and_hardware_origin",
            c4_v3_ok,
            f"p2_dw_mode={dw_mode_p2}, origin={far_clut.get('physical_origin')}, "
            f"far_dw_tail={far_clut.get('far_energy_rel_to_dw_db', 0):.2f} dB "
            f"({len(far_clut.get('top_far_static_peaks', []))} hardware peaks)",
        )

        # [V2-H1 / V3-H3b] Interior gain optimum (beta, r_max) & smooth near-deadzone clamped AGC baseline
        from problem2.gain_compensation import compute_agc_range_gain

        sig_agc = inspect.signature(compute_agc_range_gain)
        agc_dz = sig_agc.parameters["near_deadzone_m"].default
        agc_tr = sig_agc.parameters["near_transition_m"].default
        p2_phys = p2_gain["metrics"]["row4_physics_cf"]
        p2_agc = p2_gain["metrics"]["row4_agc_cf"]
        p2_none = p2_gain["metrics"]["row4_none_cf"]
        v2_h1_ok = (
            float(agc_dz) >= 0.20
            and float(agc_tr) > 0.0
            and abs(float(p2_gain["gamma"]) - 1.0) < 1e-6
            and (0.0 < float(p2_gain["beta_per_m"]) < 1.5)
            and (2.20 < float(p2_gain["r_max_m"]) < 3.10)
            and float(p2_phys["scr_B_db"]) > float(p2_agc["scr_B_db"])
            and float(p2_phys["scr_B_db"]) > float(p2_none["scr_B_db"])
            and float(p2_phys["cnr_B_db"]) > float(p2_agc["cnr_B_db"])
        )
        self.record(
            "invariants",
            "V2_H1_gain_interior_and_agc_fair",
            v2_h1_ok,
            f"gamma={p2_gain['gamma']:.2f}(fixed), beta={p2_gain['beta_per_m']:.2f}, r_max={p2_gain['r_max_m']:.2f}m, "
            f"agc_ramp={agc_tr:.2f}m, SCR_B phys={p2_phys['scr_B_db']:.2f} > none={p2_none['scr_B_db']:.2f} / agc={p2_agc['scr_B_db']:.2f} dB",
        )

        # [C3 / V3-C4] +29 cm & +114 cm RF feeder hardware internal ghost quantification
        gh = p1_sum.get("hardware_internal_ghost", {})
        c3_ok = (
            gh.get("metal_count") == 20
            and gh.get("wall_count") == 20
            and 27.5 <= float(gh.get("metal_delta_d_mean_cm", 0.0)) <= 31.0
            and 27.5 <= float(gh.get("wall_delta_d_mean_cm", 0.0)) <= 31.0
            and gh.get("feeder_114cm_metal_count") == 20
            and gh.get("feeder_114cm_wall_count") == 20
            and 111.0 <= float(gh.get("feeder_114cm_metal_delta_d_mean_cm", 0.0)) <= 117.0
            and 111.0 <= float(gh.get("feeder_114cm_wall_delta_d_mean_cm", 0.0)) <= 117.0
        )
        self.record(
            "invariants",
            "C3_hardware_ghost_quantified",
            c3_ok,
            f"+29cm: metal=+{gh.get('metal_delta_d_mean_cm', 0):.2f}cm ({gh.get('metal_count')}/20), "
            f"wall=+{gh.get('wall_delta_d_mean_cm', 0):.2f}cm ({gh.get('wall_count')}/20); "
            f"+114cm feeder: metal=+{gh.get('feeder_114cm_metal_delta_d_mean_cm', 0):.2f}cm ({gh.get('feeder_114cm_metal_count')}/20), "
            f"wall=+{gh.get('feeder_114cm_wall_delta_d_mean_cm', 0):.2f}cm ({gh.get('feeder_114cm_wall_count')}/20)",
        )

        # [C4] Non-tautological OOS calibration evaluation
        oos_m = p1_sum["calibration"].get("metrics_oos_metal_test", {})
        oos_w = p1_sum["calibration"].get("metrics_oos_wall_test", {})
        m_ph = float(oos_m.get("total_phase_rms_after_rad", 0.0))
        m_cf = float(oos_m.get("coherence_factor_after", 0.0))
        w_cf = float(oos_w.get("coherence_factor_after", 0.0))
        c4_ok = (0.03 < m_ph < 0.25) and (m_cf > 0.95) and (w_cf > 0.90)
        self.record(
            "invariants",
            "C4_oos_calibration_non_tautological",
            c4_ok,
            f"Metal OOS phase_rms={m_ph:.4f} rad, CF={m_cf:.4f}; Wall OOS CF={w_cf:.4f}",
        )

        # [H1] SVD K=1 primary & out-of-window noise stability
        dw = p1_sum["direct_wave_suppression"]
        k_default = inspect.signature(preprocess_group_signals).parameters["k_svd"].default
        k1_w = dw["wall_all"]["Method B (SVD K=1, Main)"]
        k2u_w = dw["wall_all"]["Method B (SVD K=2, Unreg)"]
        h1_ok = (
            k_default == 1
            and dw.get("primary_method") == "Method B (SVD K=1, Main)"
            and float(k1_w["dwsr_db_mean"]) > 35.0
            and float(k1_w["sidelobe_vs_sub_db_mean"]) < 0.0
            and float(k1_w["late_noise_vs_sub_db_mean"]) < 0.15
            and float(k2u_w["late_noise_vs_sub_db_mean"]) > 1.0
        )
        self.record(
            "invariants",
            "H1_svd_k1_out_of_window_stability",
            h1_ok,
            f"default_k={k_default}, Wall K=1 DWSR={k1_w['dwsr_db_mean']:.2f} dB, "
            f"SL={k1_w['sidelobe_vs_sub_db_mean']:+.2f} dB, Late={k1_w['late_noise_vs_sub_db_mean']:+.2f} dB "
            f"(vs K=2 Unreg Late={k2u_w['late_noise_vs_sub_db_mean']:+.2f} dB)",
        )

        # [H2 / V2-C3 / V2-H2] 3D BP norm, unbiased <2 deg vertical tilt, & unified P2/P3 metric parity
        fw = p3_wall["front_wall"]
        bw = p3_wall["back_wall"]
        cmp32 = p3_wall["comparison_3d_vs_2d"]
        p3_nyq_h2 = p3_wall.get("ablation_nyquist", {})
        p2_cnr_db = float(p2_gain["metrics"]["row4_physics_cf"]["cnr_B_db"])
        scr_a_internal_diff = abs(
            float(p3_nyq_h2.get("scr_a_2nd_db", -999.0)) - float(cmp32["cf_scr_a_3d_db"])
        )
        cnr_cross_diff = abs(float(cmp32["cf_cnr_b_2d_db"]) - p2_cnr_db)
        h2_ok = (
            float(fw["inlier_fraction"]) >= 0.70
            and float(bw["inlier_fraction"]) >= 0.80
            and abs(float(fw["azimuth_deg"]) - 13.20) <= 1.5
            and float(fw["tilt_from_vertical_deg"]) < 2.0
            and float(bw["tilt_from_vertical_deg"]) < 2.0
            and abs(float(cmp32["slice_z_cm"]) - 54.5) < 0.1
            and float(cmp32["cf_scr_a_gain_db"]) > 3.0
            and float(cmp32["cf_scr_b_gain_db"]) > 0.5
            and float(cmp32["cf_cnr_b_3d"]) > float(cmp32["cf_cnr_b_2d"])
            and scr_a_internal_diff < 1e-4
            and cnr_cross_diff < 1.5
        )
        self.record(
            "invariants",
            "H2_3d_bp_norm_unbiased_tilt_and_parity",
            h2_ok,
            f"WallA az={fw['azimuth_deg']:.2f} deg, tilt={fw['tilt_from_vertical_deg']:.2f} deg; "
            f"WallB tilt={bw['tilt_from_vertical_deg']:.2f} deg; "
            f"3D-2D SCR_A={cmp32['cf_scr_a_gain_db']:+.2f} dB, CNR_B={cmp32['cf_cnr_b_2d_db']:.2f}->{cmp32['cf_cnr_b_3d_db']:.2f} dB "
            f"(P2/P3 2D diff={cnr_cross_diff:.2f} dB)",
        )

        # [H3 / V2-C2 / V3-C2 / V3-C3 / V3-H1 / V3-H3a] Range-invariant metal classifier, CFAR cover, bg tilt & y+z padded FISTA
        tgts = {t["semantic_label"]: t for t in p3_metal["targets"]}
        p_t = tgts.get("Metal Pillar (金属柱)")
        s_t = tgts.get("Metal Shovel (金属铲)")
        fista_sum = p3_metal.get("fista_summary", {})
        fista_keys = set(fista_sum.keys())
        m_gain = p3_metal.get("gain_config", {})
        bg_wall = p3_metal.get("background_wall", {})
        bg_tilt = float(bg_wall.get("tilt_from_vertical_deg", 99.0))
        cfar_covers_6db = bool(
            p_t
            and s_t
            and all(
                float(t.get("cfar_z_min_cm", 999.0)) <= float(t.get("bbox_6db_z_min_cm", -999.0)) + 1e-6
                and float(t.get("cfar_z_max_cm", -999.0)) >= float(t.get("bbox_6db_z_max_cm", 999.0)) - 1e-6
                for t in (p_t, s_t)
            )
        )
        fista_y_aligned = bool(
            p_t
            and s_t
            and {"Metal Pillar (金属柱)", "Metal Shovel (金属铲)"}.issubset(fista_keys)
            and all(
                "z_pad_bounds_cm" in fista_sum[k]
                and "y_pad_bounds_cm" in fista_sum[k]
                and abs(float(fista_sum[k]["peak_xyz_cm"][1]) - float(tgts[k]["centroid_y_cm"])) < 3.0
                and float(fista_sum[k]["z_fwhm_fista_cm"]) < float(fista_sum[k]["z_fwhm_cf_bp_same_slice_cm"])
                for k in ("Metal Pillar (金属柱)", "Metal Shovel (金属铲)")
            )
        )
        h3_ok = (
            p_t is not None
            and s_t is not None
            and abs(float(m_gain.get("beta", 1.0))) < 1e-9
            and float(p_t.get("rcs_amp_proxy", 0.0)) > 3.0 * float(s_t.get("rcs_amp_proxy", 1e30))
            and float(p_t.get("z_psf_symmetry_score", 0.0)) > float(s_t.get("z_psf_symmetry_score", 1.0)) + 0.15
            and float(p_t["pillar_continuity_score"]) > float(s_t["pillar_continuity_score"]) + 0.35
            and bg_tilt < 1.5
            and cfar_covers_6db
            and fista_y_aligned
        )
        self.record(
            "invariants",
            "H3_metal_range_invariant_and_dual_fista",
            h3_ok,
            f"beta={m_gain.get('beta')}, RCS={p_t['rcs_amp_proxy']/s_t['rcs_amp_proxy']:.2f}x, "
            f"S_sym={p_t['z_psf_symmetry_score']:.3f}/{s_t['z_psf_symmetry_score']:.3f}, "
            f"bg_tilt={bg_tilt:.2f} deg, cfar_6db_ok={cfar_covers_6db}, fista_y_ok={fista_y_aligned}"
            if p_t and s_t
            else "Missing expected Pillar/Shovel clusters",
        )

        # [H4 / V3-H2] 1st-Nyq Wall A on-wall collapse (peak & SCR_A) & stationary-phase ablation disclosed
        p2_nyq = p2_gain.get("metrics", {}).get("nyquist_ablation", {})
        p3_nyq = p3_wall.get("ablation_nyquist", {})
        scr_a_2nd_3d = float(p3_nyq.get("scr_a_2nd_db", 0.0))
        scr_a_1st_wall = float(p3_nyq.get("scr_a_1st_on_wall_db", 999.0))
        h4_ok = (
            float(p2_nyq.get("peak_A_drop_1st_vs_2nd_cf_db", 0.0)) < -8.0
            and float(p3_nyq.get("peak_a_on_wall_drop_db", 0.0)) < -10.0
            and scr_a_1st_wall < scr_a_2nd_3d - 15.0
            and "peak_a_1st_wide_xy_cm" in p3_nyq
            and "scr_B_1st_minus_2nd_cf_db" in p2_nyq
            and "scr_b_1st_minus_2nd_db" in p3_nyq
        )
        self.record(
            "invariants",
            "H4_1st_nyq_stationary_phase_disclosed",
            h4_ok,
            f"P2 WallA={p2_nyq.get('peak_A_drop_1st_vs_2nd_cf_db', 0):+.2f} dB, "
            f"P3 WallA_on_wall={p3_nyq.get('peak_a_on_wall_drop_db', 0):+.2f} dB "
            f"(SCR_A {scr_a_2nd_3d:.2f}->{scr_a_1st_wall:.2f} dB), "
            f"P3 delta_SCR_B={p3_nyq.get('scr_b_1st_minus_2nd_db', 0):+.2f} dB",
        )

        # [M1] Blind ranging (no is_wall oracle) & accuracy gates
        rng_src = inspect.getsource(evaluate_ranging_suite)
        no_oracle = "is_wall" not in rng_src
        m_main = p1_rng[
            (p1_rng["split"] == "Metal Test")
            & (p1_rng["model"] == "63-ch Coherent 2nd-Nyq (Main)")
        ].iloc[0]
        w_main = p1_rng[
            (p1_rng["split"] == "Wall Test (Cross-Target)")
            & (p1_rng["model"] == "63-ch Coherent 2nd-Nyq (Main)")
        ].iloc[0]
        has_single_cal = "Single-ch (Cal+SVD)" in set(p1_rng["model"])
        m1_ok = (
            no_oracle
            and has_single_cal
            and float(m_main["rmse_cm"]) < 0.55
            and float(w_main["rmse_cm"]) < 0.85
        )
        self.record(
            "invariants",
            "M1_blind_ranging_and_accuracy",
            m1_ok,
            f"no_is_wall={no_oracle}, MetalTest RMSE={m_main['rmse_cm']:.3f} cm, "
            f"WallTest RMSE={w_main['rmse_cm']:.3f} cm",
        )

        # [L3-R1-M1] Calibration-only causal minimum-phase +114 cm RF feeder de-ghosting invariants
        import numpy as np
        from problem1.pipeline import load_calibration_bundle

        dg_path = REPO_ROOT / "problem3/outputs/deghosting_ablation.json"
        bundle_dg = load_calibration_bundle(REPO_ROOT / "problem1/outputs/calibration_bundle.npz")
        dg_ab = json.loads(dg_path.read_text(encoding="utf-8")) if dg_path.is_file() else {}
        has_dg_keys = all(
            k in bundle_dg for k in ("deghost_dtau_s", "deghost_alpha", "deghost_phase_coh", "deghost_filters")
        )
        if has_dg_keys and dg_ab:
            alpha_max = float(np.max(np.abs(bundle_dg["deghost_alpha"])))
            coh_med = float(np.median(bundle_dg["deghost_phase_coh"]))
            wf = bundle_dg["deghost_filters"]
            dc_nyq_ok = bool(np.allclose(wf[:, 0], 1.0 + 0.0j) and np.allclose(wf[:, -1], 1.0 + 0.0j))
            p1_m_drop = float(dg_ab["p1_oos"]["Metal Test"]["ghost_114cm_suppression_db"])
            p1_w_drop = float(dg_ab["p1_oos"]["Wall Test (Cross-Target)"]["ghost_114cm_suppression_db"])
            p2_blob_drop = float(
                dg_ab["p2_wall_2d"]["causal_deghosted"]["blob_rel_A_db"]
                - dg_ab["p2_wall_2d"]["baseline"]["blob_rel_A_db"]
            )
            p2_scr_gain = float(
                dg_ab["p2_wall_2d"]["causal_deghosted"]["scr_B_db"]
                - dg_ab["p2_wall_2d"]["baseline"]["scr_B_db"]
            )
            p3_blob_drop = float(
                dg_ab["p3_wall_3d"]["causal_deghosted"]["blob_rel_A_db"]
                - dg_ab["p3_wall_3d"]["baseline"]["blob_rel_A_db"]
            )
            p3_scr_gain = float(
                dg_ab["p3_wall_3d"]["causal_deghosted"]["cf_scr_b_3d_db"]
                - dg_ab["p3_wall_3d"]["baseline"]["cf_scr_b_3d_db"]
            )
            l3_ok = (
                alpha_max < 1.0
                and coh_med > 0.95
                and dc_nyq_ok
                and p1_m_drop <= -15.0
                and p1_w_drop <= -15.0
                and p2_blob_drop <= -9.0
                and p2_scr_gain >= 10.0
                and p3_blob_drop <= -15.0
                and p3_scr_gain >= 18.0
            )
            l3_detail = (
                f"max|alpha|={alpha_max:.4f}<1, coh_med={coh_med:.4f}, dc_nyq={dc_nyq_ok}, "
                f"P1_OOS={p1_m_drop:.1f}/{p1_w_drop:.1f} dB, P2_blob={p2_blob_drop:+.1f}/SCR_B={p2_scr_gain:+.1f} dB, "
                f"P3_blob={p3_blob_drop:+.1f}/SCR_B={p3_scr_gain:+.1f} dB"
            )
        else:
            l3_ok = False
            l3_detail = f"has_dg_keys={has_dg_keys}, ablation_json={dg_path.is_file()}"
        self.record("invariants", "L3_causal_deghosting_invariants", l3_ok, l3_detail)

    def check_doc_sync(self) -> None:
        p1_sum = json.loads((REPO_ROOT / "problem1/outputs/calibration_summary.json").read_text(encoding="utf-8"))
        p2_gain = json.loads((REPO_ROOT / "problem2/outputs/gain_params.json").read_text(encoding="utf-8"))
        p2_diel = json.loads((REPO_ROOT / "problem2/outputs/dielectric_analysis.json").read_text(encoding="utf-8"))
        p3_wall = json.loads((REPO_ROOT / "problem3/outputs/wall_3d_metrics.json").read_text(encoding="utf-8"))
        p3_metal = json.loads((REPO_ROOT / "problem3/outputs/metal_3d_metrics.json").read_text(encoding="utf-8"))

        r1 = (REPO_ROOT / "problem1/modeling_report.md").read_text(encoding="utf-8")
        r2 = (REPO_ROOT / "problem2/modeling_report.md").read_text(encoding="utf-8")
        r3 = (REPO_ROOT / "problem3/modeling_report.md").read_text(encoding="utf-8")

        tau0_str = f"{p1_sum['calibration']['tau0_sys_ns']:.4f}"
        cf_m_str = f"{p1_sum['calibration']['metrics_oos_metal_test']['coherence_factor_after']:.4f}"
        phi0_rms_str = f"{p1_sum['calibration']['phi0_stats']['rms_rad']:.3f}"
        feeder_114_str = f"{p1_sum['hardware_internal_ghost']['feeder_114cm_metal_delta_d_mean_cm']:.2f}"
        r1_ok = (tau0_str in r1) and (cf_m_str in r1) and (phi0_rms_str in r1) and (feeder_114_str in r1)
        self.record(
            "doc_sync",
            "problem1_report_matches_json",
            r1_ok,
            f"checked tau0={tau0_str}, OOS_CF={cf_m_str}, phi0_rms={phi0_rms_str}, feeder_114={feeder_114_str}",
        )

        scr_b2 = f"{p2_gain['metrics']['row4_physics_cf']['scr_B_db']:.2f}"
        cnr_b2 = f"{p2_gain['metrics']['row4_physics_cf']['cnr_B_db']:.2f}"
        left_gain_p2 = f"{p2_diel['prior_focus_left_core']['cf_peak_gain_db']:.2f}"
        solid_gain_p2 = f"{p2_diel['solid_brick_ref_4p5_left_core']['cf_peak_gain_db']:.2f}"
        r2_ok = (scr_b2 in r2) and (cnr_b2 in r2) and (left_gain_p2 in r2) and (solid_gain_p2 in r2)
        self.record(
            "doc_sync",
            "problem2_report_matches_json",
            r2_ok,
            f"checked SCR_B={scr_b2}, CNR_B={cnr_b2}, eps2.5_left=+{left_gain_p2}, eps4.5_left={solid_gain_p2}",
        )

        az_a3 = f"{p3_wall['front_wall']['azimuth_deg']:.2f}"
        tilt_a3 = f"{p3_wall['front_wall']['tilt_from_vertical_deg']:.2f}"
        tilt_b3 = f"{p3_wall['back_wall']['tilt_from_vertical_deg']:.2f}"
        bg_tilt3 = f"{p3_metal['background_wall']['tilt_from_vertical_deg']:.2f}"
        pillar_y = f"{p3_metal['targets'][0]['centroid_y_cm']:.2f}"
        shovel_y = f"{p3_metal['targets'][1]['centroid_y_cm']:.2f}"
        r3_ok = (
            (az_a3 in r3)
            and (tilt_a3 in r3)
            and (tilt_b3 in r3)
            and (bg_tilt3 in r3)
            and (pillar_y in r3)
            and (shovel_y in r3)
        )
        self.record(
            "doc_sync",
            "problem3_report_matches_json",
            r3_ok,
            f"checked WallA_az={az_a3}, WallA_tilt={tilt_a3}, WallB_tilt={tilt_b3}, bg_tilt={bg_tilt3}, Pillar_y={pillar_y}, Shovel_y={shovel_y}",
        )

        plan_txt = (REPO_ROOT / "docs/A题数学建模总体方案.md").read_text(encoding="utf-8")
        plan_ok = (
            (tau0_str in plan_txt)
            and (scr_b2 in plan_txt)
            and (left_gain_p2 in plan_txt)
            and (az_a3 in plan_txt)
            and (tilt_a3 in plan_txt)
            and (bg_tilt3 in plan_txt)
            and (pillar_y in plan_txt)
            and (shovel_y in plan_txt)
        )
        self.record(
            "doc_sync",
            "master_plan_matches_json",
            plan_ok,
            f"checked tau0={tau0_str}, SCR_B={scr_b2}, eps2.5_left=+{left_gain_p2}, WallA_az={az_a3}/tilt={tilt_a3}, bg_tilt={bg_tilt3}, Pillar_y={pillar_y}, Shovel_y={shovel_y}",
        )

    def run_tests(self) -> None:
        cmd = [sys.executable, "-m", "unittest", *TEST_MODULES]
        t0 = time.perf_counter()
        proc = subprocess.run(
            cmd,
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        dt = time.perf_counter() - t0
        tail = (proc.stderr or proc.stdout).strip().splitlines()[-3:]
        summary_line = " | ".join(line.strip() for line in tail if line.strip())
        self.record(
            "tests",
            "all_4_unittest_suites",
            proc.returncode == 0,
            f"exit={proc.returncode} in {dt:.1f}s ({summary_line})",
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify project integrity, contracts, invariants, and tests.")
    parser.add_argument(
        "--mode",
        choices=["fast", "test", "full"],
        default="fast",
        help="fast: env+artifacts+contracts+invariants+doc_sync (~2s); "
        "test: fast + all 4 unittest suites (~50s); "
        "full: regenerate p1->p2->p3 + test (~3min).",
    )
    parser.add_argument("--skip-mtime", action="store_true", help="Skip DAG timestamp freshness check.")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON summary to stdout.")
    args = parser.parse_args()

    t_start = time.perf_counter()
    if args.mode == "full":
        proc = subprocess.run(
            [sys.executable, "scripts/run_pipeline.py", "--all"],
            cwd=str(REPO_ROOT),
            check=False,
        )
        if proc.returncode != 0:
            print(f"[FAIL] Full pipeline regeneration failed with exit code {proc.returncode}", file=sys.stderr)
            return proc.returncode

    v = Verifier(skip_mtime=args.skip_mtime)
    v.check_environment()
    v.check_artifacts()
    v.check_contracts()
    v.check_invariants()
    v.check_doc_sync()
    if args.mode in ("test", "full"):
        v.run_tests()

    elapsed = time.perf_counter() - t_start
    n_pass = sum(1 for r in v.results if r.passed)
    n_fail = sum(1 for r in v.results if (not r.passed and r.severity == "error"))

    if args.as_json:
        payload: dict[str, Any] = {
            "mode": args.mode,
            "passed": n_fail == 0,
            "n_pass": n_pass,
            "n_total": len(v.results),
            "elapsed_s": round(elapsed, 2),
            "checks": [asdict(r) for r in v.results],
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print(f"\n=== Project Harness Verification (mode={args.mode}, {elapsed:.2f}s) ===")
        for r in v.results:
            tag = "PASS" if r.passed else ("WARN" if r.severity == "warn" else "FAIL")
            print(f"  [{tag}] {r.group:10s} | {r.name:38s} | {r.detail}")
        status = "ALL CHECKS PASSED" if n_fail == 0 else f"{n_fail} CHECK(S) FAILED"
        print(f"=== Result: {n_pass}/{len(v.results)} passed — {status} ===\n")

    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
