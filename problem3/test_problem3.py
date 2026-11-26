"""Unit and synthetic-3D verification tests for Problem 3."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from common import (  # noqa: E402
    C_LIGHT,
    FS,
    eval_coherent_2nd_nyquist,
    get_imaging_dir,
    get_imaging_positions_m,
    get_tx_rx_positions_m,
    list_imaging_groups,
    matched_filter_analytic,
)
from problem3.imaging_3d import (  # noqa: E402
    BackProjectionConfig,
    GainConfig,
    compute_matched_filter_batch,
    compute_theoretical_resolution,
    make_voxel_grid,
    reconstruct_2d_row_slice,
    reconstruct_3d,
    simulate_scatterer_echoes,
)
from problem3.metal_3d import (  # noqa: E402
    analyze_metal_targets_3d,
    cfar_3d_ca,
    connected_components_3d,
    sparse_fista_refine_roi,
)
from problem3.wall_3d import analyze_wall_3d  # noqa: E402


class TestImaging3DEngine(unittest.TestCase):
    """Verify GPU/CPU PyTorch 3D BP, interpolation fidelity, and theoretical bounds."""

    def test_cuda_availability_and_resolution_bounds(self) -> None:
        self.assertTrue(torch.cuda.is_available(), "CUDA GPU expected on host RTX 5060")
        res = compute_theoretical_resolution(y_ref_m=1.50, aperture_x_m=1.60, aperture_z_m=0.49)
        self.assertAlmostEqual(res.delta_y_m * 100.0, 10.70687, places=3)
        self.assertTrue(4.0 <= res.delta_x_m * 100.0 <= 6.0)
        self.assertTrue(28.0 <= res.delta_z_m * 100.0 <= 33.0)

    def test_gpu_matched_filter_and_coherent_interp_matches_common(self) -> None:
        x_pos = np.array([0.0, 0.25], dtype=np.float64)
        pt = np.array([[0.15, 0.90, 0.55]], dtype=np.float64)
        tau0 = 3.2e-9
        specs = simulate_scatterer_echoes(pt, np.array([1.0]), x_pos, tau0_sys_s=tau0)
        mf_p3 = compute_matched_filter_batch(specs.reshape(-1, specs.shape[-1]), upsample=8)
        mf_common = matched_filter_analytic(specs[0, 0], upsample=8)
        np.testing.assert_allclose(mf_p3[0], mf_common, rtol=1e-5, atol=1e-3)

        # Verify zero-phase coherent evaluation at exact scatterer travel time
        tx0, rx0, _ = get_tx_rx_positions_m(0.0)
        tau_exact = tau0 + (np.linalg.norm(pt[0] - tx0) + np.linalg.norm(pt[0] - rx0[0])) / C_LIGHT
        val = eval_coherent_2nd_nyquist(mf_common, upsample=8, tau_s=tau_exact)
        self.assertLess(abs(float(np.angle(val))), 5e-3)

    def test_synthetic_point_target_localization_and_cpu_gpu_parity(self) -> None:
        x_pos = get_imaging_positions_m(11, "metal")[::1] * 2.0  # 0..1.20 m step 10 cm
        x_pos = np.linspace(0.0, 1.20, 13)
        target_xyz_m = np.array([[0.58, 1.04, 0.50]], dtype=np.float64)
        tau0 = 4.1e-9
        specs = simulate_scatterer_echoes(
            target_xyz_m, np.array([1.0]), x_pos, tau0_sys_s=tau0, atten_mode="point"
        )
        grid = make_voxel_grid((35.0, 80.0), (80.0, 130.0), (30.0, 70.0), step_cm=(2.0, 2.0, 2.0))
        cfg_gpu = BackProjectionConfig(upsample=8, interp="cubic", cf_eta=0.7, device="cuda")
        cfg_cpu = BackProjectionConfig(upsample=8, interp="cubic", cf_eta=0.7, device="cpu")
        res_gpu = reconstruct_3d(specs, x_pos, grid, tau0_sys_s=tau0, bp_config=cfg_gpu)
        res_cpu = reconstruct_3d(specs, x_pos, grid, tau0_sys_s=tau0, bp_config=cfg_cpu)

        np.testing.assert_allclose(res_gpu.v_cf, res_cpu.v_cf, rtol=1e-4, atol=1e-4)

        ix, iy, iz = np.unravel_index(int(np.argmax(res_gpu.v_cf)), res_gpu.v_cf.shape)
        est_cm = np.array([grid.x_cm[ix], grid.y_cm[iy], grid.z_cm[iz]])
        err_cm = float(np.linalg.norm(est_cm - target_xyz_m[0] * 100.0))
        self.assertLess(err_cm, 2.0, f"Expected < 2 cm error, got {err_cm:.2f} cm at {est_cm}")
        # Under 1/(R_tx*R_rx) spreading without range gain, weighted Cauchy-Schwarz CF ~ E[a]^2/E[a^2] ~ 0.85
        self.assertGreater(float(res_gpu.cf[ix, iy, iz]), 0.82)
        self.assertLessEqual(float(np.max(res_gpu.cf)), 1.0 + 1e-6)

        # 1st-Nyquist ablation degrades peak CF/BP focus significantly
        cfg_1st = BackProjectionConfig(upsample=8, interp="cubic", phase_mode="1st_nyq", cf_eta=0.7, device="cuda")
        res_1st = reconstruct_3d(specs, x_pos, grid, tau0_sys_s=tau0, bp_config=cfg_1st)
        self.assertGreater(float(np.max(res_gpu.v_cf)), 2.0 * float(np.max(res_1st.v_cf)))


class TestWall3DSynthetic(unittest.TestCase):
    """Verify Problem 3.1 plane fitting accuracy and 3D vs 2D clutter rejection on synthetic walls."""

    def test_synthetic_tilted_front_wall_and_flat_back_wall(self) -> None:
        x_pos = get_imaging_positions_m(17, "wall")[::1]  # wait, use every 2nd of 33 -> 17 stations
        x_pos = np.linspace(-0.20, 1.40, 17)
        tau0 = 2.5e-9

        # Front Wall A: (25, 37) -> (106, 56) cm, z in [20, 80] cm (rough-brick phase scatterers)
        rng = np.random.default_rng(123)
        t_a = np.linspace(0.0, 1.0, 35)
        xa = 0.25 + (1.06 - 0.25) * t_a
        ya = 0.37 + (0.56 - 0.37) * t_a
        za = np.linspace(0.20, 0.80, 25)
        pts_a = np.array([[xa[i], ya[i], z] for i in range(xa.size) for z in za], dtype=np.float64)
        amps_a = np.exp(1j * rng.uniform(-np.pi, np.pi, pts_a.shape[0]))

        # Back Wall B: y = 2.00 m, x in [-0.20, 1.40] m, z in [20, 80] cm (weaker amplitude)
        xb = np.linspace(-0.20, 1.40, 65)
        pts_b = np.array([[x, 2.00, z] for x in xb for z in za], dtype=np.float64)
        amps_b = 0.45 * np.exp(1j * rng.uniform(-np.pi, np.pi, pts_b.shape[0]))

        # Out-of-plane floor/ceiling clutter scatterer at z = 0.20 m (away from Row 4 z=0.545 m)
        pts_clutter = np.array([[0.60, 1.30, 0.20]], dtype=np.float64)
        amps_clutter = np.array([2.0], dtype=np.complex128)

        pts_all = np.vstack([pts_a, pts_b, pts_clutter])
        amps_all = np.concatenate([amps_a, amps_b, amps_clutter])
        specs = simulate_scatterer_echoes(
            pts_all, amps_all, x_pos, tau0_sys_s=tau0, atten_mode="wall", beam_cos_power=0.5
        )

        grid = make_voxel_grid((-20.0, 140.0), (0.0, 250.0), (20.0, 80.0), step_cm=(2.0, 2.0, 4.0))
        gain = GainConfig(r0_m=0.50, gamma=1.1, beta=0.8, r_cut_m=0.75, r_max_m=2.45, p=6.0)
        bp_cfg = BackProjectionConfig(upsample=8, interp="cubic", cf_eta=0.7, device="cuda")

        res_3d = reconstruct_3d(specs, x_pos, grid, tau0_sys_s=tau0, gain_config=gain, bp_config=bp_cfg)
        res_2d = reconstruct_2d_row_slice(
            specs, x_pos, (-20.0, 140.0), (0.0, 250.0), step_cm=(2.0, 2.0), row=4,
            tau0_sys_s=tau0, gain_config=gain, bp_config=bp_cfg,
        )
        analysis = analyze_wall_3d(res_3d, result_2d_row=res_2d)

        # True Wall A azimuth = arctan((56-37)/(106-25)) = 13.20 deg, vertical tilt = 0 deg
        true_az = float(np.rad2deg(np.arctan2(19.0, 81.0)))
        self.assertLess(abs(analysis.front_wall.azimuth_deg - true_az), 2.5)
        self.assertLess(analysis.front_wall.tilt_from_vertical_deg, 3.0)
        self.assertLess(analysis.front_wall.inlier_rmse_cm, 2.5)

        # True Wall B at y = 200 cm, azimuth = 0 deg, vertical tilt = 0 deg
        self.assertLess(abs(analysis.back_wall.y_at_x0_zmid_cm - 200.0), 2.0)
        self.assertLess(abs(analysis.back_wall.azimuth_deg), 2.0)
        self.assertLess(analysis.back_wall.tilt_from_vertical_deg, 3.0)
        self.assertLess(analysis.back_wall.inlier_rmse_cm, 2.5)

        # 3D full-array suppresses out-of-plane z=20cm clutter at z=54.5 slice vs 2D single-row
        self.assertIsNotNone(analysis.comparison_3d_vs_2d)
        self.assertGreater(analysis.comparison_3d_vs_2d["cf_scr_b_3d_db"], analysis.comparison_3d_vs_2d["cf_scr_b_2d_db"])


class TestMetal3DSynthetic(unittest.TestCase):
    """Verify Problem 3.2 CFAR, BFS clustering, Pillar-vs-Shovel separation, and FISTA refinement."""

    def test_pure_numpy_cfar_and_bfs(self) -> None:
        vol = np.random.default_rng(7).uniform(0.0, 0.05, size=(20, 25, 15)).astype(np.float32)
        vol[4:7, 15:18, 2:13] = 1.0  # Tall pillar
        vol[14:17, 6:9, 6:9] = 0.7  # Compact shovel
        mask, _ = cfar_3d_ca(vol, guard_radius=(2, 2, 2), train_radius=(5, 5, 4), alpha_scale=5.0)
        labels, n_cc = connected_components_3d(mask, connectivity=26)
        self.assertEqual(n_cc, 2)
        self.assertEqual(labels.shape, vol.shape)

    def test_synthetic_pillar_shovel_and_back_wall_localization(self) -> None:
        x_pos = np.linspace(0.0, 1.30, 14)
        tau0 = 3.0e-9

        # Synthetic Metal Pillar at (x=30 cm, y=145 cm), full height z in [24, 76] cm
        zs_p = np.linspace(0.24, 0.76, 11)
        pts_pillar = np.array([[0.30, 1.45, z] for z in zs_p], dtype=np.float64)
        amps_pillar = np.ones(pts_pillar.shape[0], dtype=np.complex128) * 1.2

        # Synthetic Metal Shovel at (x=95 cm, y=80 cm), finite height z in [44, 58] cm
        zs_s = np.linspace(0.44, 0.58, 4)
        pts_shovel = np.array([[0.95, 0.80, z] for z in zs_s], dtype=np.float64)
        amps_shovel = np.ones(pts_shovel.shape[0], dtype=np.complex128) * 0.9

        # Synthetic Background Wall at y=205 cm
        xw = np.linspace(0.0, 1.30, 15)
        zw = np.linspace(0.25, 0.75, 6)
        pts_wall = np.array([[x, 2.05, z] for x in xw for z in zw], dtype=np.float64)
        amps_wall = np.ones(pts_wall.shape[0], dtype=np.complex128) * 0.25

        pts = np.vstack([pts_pillar, pts_shovel, pts_wall])
        amps = np.concatenate([amps_pillar, amps_shovel, amps_wall])
        specs = simulate_scatterer_echoes(pts, amps, x_pos, tau0_sys_s=tau0, atten_mode="point")

        grid = make_voxel_grid((0.0, 130.0), (0.0, 250.0), (20.0, 80.0), step_cm=(2.0, 2.0, 2.0))
        gain = GainConfig(r0_m=0.50, gamma=1.15, beta=0.35, r_cut_m=0.80, r_max_m=2.45, p=6.0)
        bp_cfg = BackProjectionConfig(upsample=8, interp="cubic", cf_eta=0.8, device="cuda")
        res_3d = reconstruct_3d(specs, x_pos, grid, tau0_sys_s=tau0, gain_config=gain, bp_config=bp_cfg)

        analysis = analyze_metal_targets_3d(res_3d)
        self.assertEqual(len(analysis.targets), 2)
        by_lbl = {t.semantic_label: t for t in analysis.targets}
        pillar = by_lbl["Metal Pillar (金属柱)"]
        shovel = by_lbl["Metal Shovel (金属铲)"]

        err_p = np.hypot(pillar.centroid_x_cm - 30.0, pillar.centroid_y_cm - 145.0)
        err_s = np.linalg.norm([shovel.centroid_x_cm - 95.0, shovel.centroid_y_cm - 80.0, shovel.centroid_z_cm - 51.0])
        self.assertLess(err_p, 2.0, f"Pillar xy error {err_p:.2f} cm")
        self.assertLess(err_s, 2.0, f"Shovel xyz error {err_s:.2f} cm")
        self.assertGreater(pillar.z_fwhm_cm, shovel.z_fwhm_cm)
        self.assertGreater(pillar.pillar_continuity_score, shovel.pillar_continuity_score)
        self.assertGreater(pillar.rcs_amp_proxy, shovel.rcs_amp_proxy)
        self.assertGreater(pillar.z_psf_symmetry_score, shovel.z_psf_symmetry_score)
        self.assertIsNotNone(analysis.background_wall)
        self.assertLess(abs(analysis.background_wall.y_at_x0_zmid_cm - 205.0), 3.0)
        self.assertLess(analysis.background_wall.tilt_from_vertical_deg, 1.5)
        # V3-C3: CFAR cloud z-span must cover the -6 dB core bounding box for both targets
        for tgt in (pillar, shovel):
            self.assertLessEqual(tgt.cfar_z_min_cm, tgt.bbox_6db_cm["z_min_cm"] + 1e-6)
            self.assertGreaterEqual(tgt.cfar_z_max_cm, tgt.bbox_6db_cm["z_max_cm"] - 1e-6)

        # Verify L1 FISTA compresses z-FWHM on localized shovel without y-boundary pile-up (V3-C2)
        fista = sparse_fista_refine_roi(
            specs, x_pos, center_xy_cm=(shovel.centroid_x_cm, shovel.centroid_y_cm),
            tau0_sys_s=tau0, roi_half_xy_cm=(4.0, 6.0), step_cm=(2.0, 2.0, 2.0),
        )
        self.assertIn("y_pad_bounds_cm", fista)
        self.assertLess(abs(fista["peak_xyz_cm"][1] - shovel.centroid_y_cm), 3.0)
        self.assertLess(fista["z_fwhm_fista_cm"], shovel.z_fwhm_cm)

    def test_v2_c2_swapped_near_pillar_far_shovel_and_equal_point_invariance(self) -> None:
        """V2-C2 anti-regression: classifier must remain 100% accurate when Pillar is NEAR and Shovel is FAR,
        and must NOT assign far-range inflation to identical zero-height point targets."""
        x_pos = np.linspace(0.0, 1.30, 14)
        tau0 = 3.0e-9
        grid = make_voxel_grid((0.0, 130.0), (0.0, 250.0), (20.5, 80.5), step_cm=(2.0, 2.0, 2.0))
        gain = GainConfig(r0_m=0.50, gamma=1.50, beta=0.0, r_cut_m=0.80, r_max_m=2.45, p=6.0)
        bp_cfg = BackProjectionConfig(upsample=8, interp="cubic", cf_eta=0.8, device="cuda")

        # 1. Swapped scene: 60 cm Pillar NEAR at (96.4, 81.8) cm, 10 cm Shovel FAR at (29.2, 147.0) cm
        zs_p = np.linspace(0.20, 0.80, 13)
        zs_s = np.linspace(0.42, 0.52, 3)
        pts_swap = np.vstack(
            [
                [[0.964, 0.818, z] for z in zs_p],
                [[0.292, 1.470, z] for z in zs_s],
            ]
        )
        amps_swap = np.ones(pts_swap.shape[0], dtype=np.complex128)
        specs_swap = simulate_scatterer_echoes(pts_swap, amps_swap, x_pos, tau0_sys_s=tau0, atten_mode="point")
        res_swap = reconstruct_3d(specs_swap, x_pos, grid, tau0_sys_s=tau0, gain_config=gain, bp_config=bp_cfg)
        an_swap = analyze_metal_targets_3d(res_swap, fg_y_bounds_cm=(20.0, 180.0))
        self.assertEqual(len(an_swap.targets), 2)
        by_lbl = {t.semantic_label: t for t in an_swap.targets}
        p_near = by_lbl["Metal Pillar (金属柱)"]
        s_far = by_lbl["Metal Shovel (金属铲)"]
        self.assertLess(abs(p_near.centroid_y_cm - 81.8), 3.5, f"Expected near Pillar at y~82, got {p_near.centroid_y_cm}")
        self.assertLess(abs(s_far.centroid_y_cm - 147.0), 3.5, f"Expected far Shovel at y~147, got {s_far.centroid_y_cm}")
        # After V3-H1 removes asymmetric far-grid S_sym bias, a symmetric floating far shovel (without brick support)
        # has symmetric tails by construction, so separation comes cleanly from the range-invariant RCS proxy (~1.47x, ~+0.13).
        self.assertGreater(p_near.rcs_amp_proxy, 1.3 * s_far.rcs_amp_proxy)
        self.assertGreater(p_near.pillar_continuity_score, s_far.pillar_continuity_score + 0.10)
        # Single-target consistency check: near Pillar alone must still classify as Pillar
        from problem3.metal_3d import _assign_semantic_labels
        single_p = _assign_semantic_labels([p_near])[0]
        self.assertEqual(single_p.semantic_label, "Metal Pillar (金属柱)")

        # 2. Equal point targets at (29.2, 147.0) and (96.4, 81.8): both RCS proxy AND S_sym must be range-invariant (V2-C2 / V3-H1)
        pts_eq = np.array([[0.292, 1.470, 0.48], [0.964, 81.8 / 100.0, 0.48]], dtype=np.float64)
        specs_eq = simulate_scatterer_echoes(pts_eq, np.array([1.0, 1.0]), x_pos, tau0_sys_s=tau0, atten_mode="point")
        res_eq = reconstruct_3d(specs_eq, x_pos, grid, tau0_sys_s=tau0, gain_config=gain, bp_config=bp_cfg)
        an_eq = analyze_metal_targets_3d(res_eq, fg_y_bounds_cm=(20.0, 180.0))
        self.assertEqual(len(an_eq.targets), 2)
        rcs_ratio = max(an_eq.targets[0].rcs_amp_proxy, an_eq.targets[1].rcs_amp_proxy) / max(
            min(an_eq.targets[0].rcs_amp_proxy, an_eq.targets[1].rcs_amp_proxy), 1e-18
        )
        self.assertLess(rcs_ratio, 1.15, f"Expected range-invariant RCS proxy (<1.15x), got {rcs_ratio:.3f}x")
        sym_diff = abs(an_eq.targets[0].z_psf_symmetry_score - an_eq.targets[1].z_psf_symmetry_score)
        self.assertLess(sym_diff, 0.03, f"Expected range-invariant S_sym (<0.03), got {sym_diff:.4f}")


class TestImagingGroupDiscovery(unittest.TestCase):
    """Verify Phase A real-disk group enumeration in `.worktrees/q3`."""

    def test_wall_and_metal_group_counts(self) -> None:
        wall_groups = list_imaging_groups(get_imaging_dir("墙体"))
        metal_groups = list_imaging_groups(get_imaging_dir("金属柱和金属铲"))
        self.assertEqual(len(wall_groups), 33)
        self.assertEqual(len(metal_groups), 27)


if __name__ == "__main__":
    unittest.main(verbosity=2)
