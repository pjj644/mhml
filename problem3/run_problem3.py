"""End-to-end execution script for Problem 3 (3D Wall & Metal Target Imaging)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from common import (  # noqa: E402
    get_imaging_dir,
    get_imaging_positions_m,
    list_imaging_groups,
    load_group_aligned_cycles,
)
from problem3.imaging_3d import (  # noqa: E402
    BackProjectionConfig,
    GainConfig,
    compute_theoretical_resolution,
    make_voxel_grid,
    reconstruct_2d_row_slice,
    reconstruct_3d,
)
from problem3.metal_3d import (  # noqa: E402
    analyze_metal_targets_3d,
    evaluate_metal_sensitivity_and_generalization,
    plot_metal_3d_results,
    sparse_fista_refine_roi,
)
from problem3.wall_3d import (  # noqa: E402
    analyze_wall_3d,
    plot_wall_3d_results,
)


def _load_p1_pipeline() -> tuple[Any, Any]:
    """Import Problem 1's shared calibration loader and preprocessor."""
    from problem1.pipeline import load_calibration_bundle, preprocess_group_signals

    return load_calibration_bundle, preprocess_group_signals


def _preprocess_scene_groups(
    groups: list[Any],
    bundle: Any,
    preprocess_fn: Any,
    dw_mode: str = "svd",
    cross_scene_dw_only: bool = False,
    packet_diags_out: list[dict[str, Any]] | None = None,
) -> np.ndarray:
    """Load and preprocess all groups `(J, 63, NP)` via Problem 1 pipeline.

    Uses full-time `SVD K=1` (`cross_scene_dw_only=False`, V3-C4) because empty-field peaks
    at 121 / 144.5 / 162.4 / 178.5 / 233.6 cm correlate 0.925–0.998 across Empty, Wall, and
    Metal scenes as array-attached hardware/RF-feeder direct-wave reverberations.
    """
    processed = []
    for grp in groups:
        raw_63, diag = load_group_aligned_cycles(grp.row_files, q_mode="auto")
        if packet_diags_out is not None:
            packet_diags_out.append(
                {
                    "name": grp.timestamp,
                    "packet_rel_diff": float(diag["packet_rel_diff"]),
                    "n_packets": int(diag["n_packets"]),
                }
            )
        res = preprocess_fn(raw_63, bundle, dw_mode=dw_mode, cross_scene_dw_only=cross_scene_dw_only)
        if isinstance(res, dict):
            sig = res.get("spec_clean", res.get("clean_spec", res.get("clean_time")))
            if sig is None:
                sig = res.get("signals", res.get("signal"))
        elif isinstance(res, tuple):
            sig = res[0]
        else:
            sig = res
        processed.append(np.asarray(sig))
    return np.stack(processed, axis=0)


def _extract_bundle_fields(bundle: Any) -> tuple[float, np.ndarray | None]:
    """Extract `(tau0_sys_s, channel_weights)` cleanly from Problem 1 bundle dict/NpzFile."""
    tau0 = float(bundle["tau0_sys_s"])
    w_ch = np.asarray(bundle["channel_weights"], dtype=np.float64) if "channel_weights" in bundle else None
    return tau0, w_ch


def _summarize_packet_diags(diags: list[dict[str, Any]]) -> dict[str, Any]:
    normal = [d["packet_rel_diff"] for d in diags if d["packet_rel_diff"] <= 0.10]
    return {
        "n_checked": len(diags),
        "anomalous_groups": [d for d in diags if d["packet_rel_diff"] > 0.10],
        "normal_min_pct": float(min(normal) * 100.0) if normal else 0.0,
        "normal_max_pct": float(max(normal) * 100.0) if normal else 0.0,
    }


def run_wall_3d_pipeline(
    bundle: Any,
    preprocess_fn: Any,
    gain_wall: GainConfig,
    output_dir: Path,
    step_cm: tuple[float, float, float] = (1.5, 1.5, 2.0),
) -> dict[str, Any]:
    """Execute Problem 3.1 on all 33 real wall imaging groups."""
    groups = list_imaging_groups(get_imaging_dir("墙体"))
    x_pos_m = get_imaging_positions_m(len(groups), "wall")
    tau0_sys_s, ch_weights = _extract_bundle_fields(bundle)
    wall_pkt_diags: list[dict[str, Any]] = []
    data = _preprocess_scene_groups(groups, bundle, preprocess_fn, packet_diags_out=wall_pkt_diags)

    grid = make_voxel_grid(
        x_bounds_cm=(-20.0, 140.0),
        y_bounds_cm=(0.0, 250.0),
        z_bounds_cm=(20.5, 80.5),
        step_cm=step_cm,
    )
    bp_cfg = BackProjectionConfig(upsample=8, interp="cubic", phase_mode="2nd_nyq", cf_eta=0.75)
    res_3d = reconstruct_3d(
        data,
        x_pos_m,
        grid=grid,
        tau0_sys_s=tau0_sys_s,
        channel_weights=ch_weights,
        gain_config=gain_wall,
        bp_config=bp_cfg,
    )
    res_2d = reconstruct_2d_row_slice(
        data,
        x_pos_m,
        x_bounds_cm=(-20.0, 140.0),
        y_bounds_cm=(0.0, 250.0),
        step_cm=(step_cm[0], step_cm[1]),
        row=4,
        tau0_sys_s=tau0_sys_s,
        channel_weights=ch_weights,
        gain_config=gain_wall,
        bp_config=bp_cfg,
    )
    bp_1st = BackProjectionConfig(upsample=8, interp="cubic", phase_mode="1st_nyq", cf_eta=0.75)
    res_3d_1st = reconstruct_3d(
        data,
        x_pos_m,
        grid=grid,
        tau0_sys_s=tau0_sys_s,
        channel_weights=ch_weights,
        gain_config=gain_wall,
        bp_config=bp_1st,
    )

    analysis = analyze_wall_3d(res_3d, result_2d_row=res_2d, result_3d_1st_nyq=res_3d_1st)
    plot_wall_3d_results(
        res_3d,
        analysis,
        output_dir=output_dir,
        result_2d_row=res_2d,
        result_3d_1st_nyq=res_3d_1st,
    )

    df_planes = pd.DataFrame([analysis.front_wall.to_dict(), analysis.back_wall.to_dict()])
    df_planes.to_csv(output_dir / "wall_3d_planes.csv", index=False, encoding="utf-8-sig")

    summary = {
        "n_groups": len(groups),
        "n_traces": res_3d.n_traces,
        "grid_shape": list(grid.shape),
        "step_cm": list(step_cm),
        "elapsed_s": res_3d.elapsed_s,
        "device": res_3d.device_used,
        "front_wall": analysis.front_wall.to_dict(),
        "back_wall": analysis.back_wall.to_dict(),
        "shadow_metrics": analysis.shadow_metrics,
        "comparison_3d_vs_2d": analysis.comparison_3d_vs_2d,
        "ablation_nyquist": analysis.ablation_nyquist,
        "packet_consistency": _summarize_packet_diags(wall_pkt_diags),
    }
    with open(output_dir / "wall_3d_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    return summary


def run_metal_3d_pipeline(
    bundle: Any,
    preprocess_fn: Any,
    output_dir: Path,
    step_cm: tuple[float, float, float] = (1.5, 1.5, 2.0),
) -> dict[str, Any]:
    """Execute Problem 3.2 on all 27 valid metal target imaging groups."""
    groups = list_imaging_groups(get_imaging_dir("金属柱和金属铲"))
    x_pos_m = get_imaging_positions_m(len(groups), "metal")
    tau0_sys_s, ch_weights = _extract_bundle_fields(bundle)
    metal_pkt_diags: list[dict[str, Any]] = []
    data = _preprocess_scene_groups(groups, bundle, preprocess_fn, packet_diags_out=metal_pkt_diags)

    grid = make_voxel_grid(
        x_bounds_cm=(0.0, 130.0),
        y_bounds_cm=(0.0, 250.0),
        z_bounds_cm=(20.5, 80.5),
        step_cm=step_cm,
    )
    # Free-space geometric spreading compensation + soft rolloff (beta=0 since no front wall exists, V2-H3)
    gain_metal = GainConfig(r0_m=0.50, gamma=1.50, beta=0.0, r_cut_m=0.80, r_max_m=2.45, p=6.0)
    bp_cfg = BackProjectionConfig(upsample=8, interp="cubic", phase_mode="2nd_nyq", cf_eta=0.8)
    res_3d = reconstruct_3d(
        data,
        x_pos_m,
        grid=grid,
        tau0_sys_s=tau0_sys_s,
        channel_weights=ch_weights,
        gain_config=gain_metal,
        bp_config=bp_cfg,
    )

    analysis = analyze_metal_targets_3d(res_3d)
    freq_taper = np.asarray(bundle["taper"], dtype=np.float64) if "taper" in bundle else None
    for t in analysis.targets:
        f_res = sparse_fista_refine_roi(
            data,
            x_pos_m,
            center_xy_cm=(t.centroid_x_cm, t.centroid_y_cm),
            tau0_sys_s=tau0_sys_s,
            channel_weights=ch_weights,
            freq_taper=freq_taper,
            roi_half_xy_cm=(6.0, 8.0),
            z_bounds_cm=(20.5, 80.5),
            step_cm=(2.0, 2.0, 2.0),
        )
        analysis.fista_comparisons[t.semantic_label] = f_res

    plot_metal_3d_results(res_3d, analysis, output_dir=output_dir)

    df_targets = pd.DataFrame([t.to_dict() for t in analysis.targets])
    df_targets.to_csv(output_dir / "metal_targets_3d.csv", index=False, encoding="utf-8-sig")

    from problem3.metal_3d import _compute_z_extent_fwhm

    fista_summary: dict[str, Any] = {}
    for k, v in analysis.fista_comparisons.items():
        t_match = next((t for t in analysis.targets if t.semantic_label == k), None)
        cf_slice_fwhm = 0.0
        if t_match is not None:
            xm_s = np.abs(grid.x_cm - t_match.centroid_x_cm) <= 6.0
            ym_s = np.abs(grid.y_cm - t_match.centroid_y_cm) <= 2.01
            if np.any(xm_s) and np.any(ym_s):
                z_cf_s = np.max(res_3d.v_cf[np.ix_(xm_s, ym_s, np.arange(grid.z_cm.size))], axis=(0, 1))
                cf_slice_fwhm = float(_compute_z_extent_fwhm(grid.z_cm, z_cf_s, frac=0.50))
        fista_summary[k] = {
            "z_fwhm_fista_cm": float(v["z_fwhm_fista_cm"]),
            "z_fwhm_peak_slice_cm": float(v.get("z_fwhm_peak_slice_cm", v["z_fwhm_fista_cm"])),
            "z_fwhm_cf_bp_same_slice_cm": cf_slice_fwhm,
            "peak_xyz_cm": list(v["peak_xyz_cm"]),
            "y_pad_bounds_cm": list(v.get("y_pad_bounds_cm", [])),
            "z_pad_bounds_cm": list(v.get("z_pad_bounds_cm", [20.5, 80.5])),
            "out_of_grid_energy_absorbed_frac": float(v.get("out_of_grid_energy_absorbed_frac", 0.0)),
        }
    sensitivity_and_generalization = evaluate_metal_sensitivity_and_generalization(
        result_3d=res_3d,
        analysis=analysis,
        data=data,
        x_pos_m=x_pos_m,
        tau0_sys_s=tau0_sys_s,
        channel_weights=ch_weights,
        freq_taper=freq_taper,
        seed=2027,
        n_synthetic_scenes=12,
    )

    summary = {
        "n_groups": len(groups),
        "n_traces": res_3d.n_traces,
        "grid_shape": list(grid.shape),
        "step_cm": list(step_cm),
        "elapsed_s": res_3d.elapsed_s,
        "device": res_3d.device_used,
        "gain_config": gain_metal.to_dict(),
        "targets": [t.to_dict() for t in analysis.targets],
        "background_wall": analysis.background_wall.to_dict() if analysis.background_wall else None,
        "occlusion_metrics": analysis.occlusion_metrics,
        "fista_summary": fista_summary,
        "sensitivity_and_generalization": sensitivity_and_generalization,
        "packet_consistency": _summarize_packet_diags(metal_pkt_diags),
    }
    with open(output_dir / "metal_3d_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    return summary


def main() -> None:
    output_dir = Path(__file__).resolve().parent / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    bundle_path = _REPO_ROOT / "problem1" / "outputs" / "calibration_bundle.npz"
    if not bundle_path.is_file():
        raise FileNotFoundError(
            f"Missing {bundle_path}. Run synthetic verification via `python problem3/test_problem3.py` "
            "or merge Problem 1 outputs before running real-data 3D imaging."
        )

    load_calibration_bundle, preprocess_group_signals = _load_p1_pipeline()
    bundle = load_calibration_bundle(bundle_path)

    gain_json = _REPO_ROOT / "problem2" / "outputs" / "gain_params.json"
    gain_wall = GainConfig.from_json(gain_json) if gain_json.is_file() else GainConfig()

    res_bounds = {
        "wall_y150": compute_theoretical_resolution(y_ref_m=1.50, aperture_x_m=1.60).to_dict(),
        "metal_y080": compute_theoretical_resolution(y_ref_m=0.80, aperture_x_m=1.30).to_dict(),
        "metal_y145": compute_theoretical_resolution(y_ref_m=1.45, aperture_x_m=1.30).to_dict(),
    }
    with open(output_dir / "theoretical_resolution.json", "w", encoding="utf-8") as f:
        json.dump(res_bounds, f, indent=2, ensure_ascii=False)

    wall_sum = run_wall_3d_pipeline(bundle, preprocess_group_signals, gain_wall, output_dir)
    metal_sum = run_metal_3d_pipeline(bundle, preprocess_group_signals, output_dir)

    print("=== Problem 3.1 (Wall 3D) ===")
    print("Front Wall A eq:", wall_sum["front_wall"])
    print("Back Wall B eq:", wall_sum["back_wall"])
    print("3D vs 2D:", wall_sum["comparison_3d_vs_2d"])
    print("=== Problem 3.2 (Metal Targets 3D) ===")
    for t in metal_sum["targets"]:
        print(
            f"{t['semantic_label']}: centroid=({t['centroid_x_cm']:.2f}, {t['centroid_y_cm']:.2f}, {t['centroid_z_cm']:.2f}) cm, "
            f"z-FWHM={t['z_fwhm_cm']:.2f} cm, SCR={t['scr_3d_db']:.2f} dB"
        )


if __name__ == "__main__":
    main()
