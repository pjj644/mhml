"""Problem 2: Physics-Driven Far-Range Gain Compensation and 2D Wall Profile Imaging."""

from .gain_compensation import (
    GainParams,
    compute_agc_range_gain,
    compute_gain_curve,
    compute_none_gain,
    compute_physics_gain,
    compute_sec_gain,
    evaluate_wall_image_metrics,
    load_gain_params,
    optimize_gain_params,
    save_gain_params,
)
from .imaging_2d import (
    Imaging2DResult,
    backproject_2d,
    compute_beam_weights,
    make_grid_2d,
    prepare_row_mf_bank,
)
from .wall_fitting import (
    DielectricAnalysisResult,
    WallLineFit,
    analyze_through_wall_dielectric,
    compare_walls_to_ground_truth,
    compute_through_wall_delay_map_s,
    extract_wall_ridge_points,
    fit_line_ransac_wtls,
    fit_line_wtls,
)

__all__ = [
    "DielectricAnalysisResult",
    "GainParams",
    "Imaging2DResult",
    "WallLineFit",
    "analyze_through_wall_dielectric",
    "backproject_2d",
    "compare_walls_to_ground_truth",
    "compute_agc_range_gain",
    "compute_beam_weights",
    "compute_gain_curve",
    "compute_none_gain",
    "compute_physics_gain",
    "compute_sec_gain",
    "compute_through_wall_delay_map_s",
    "evaluate_wall_image_metrics",
    "extract_wall_ridge_points",
    "fit_line_ransac_wtls",
    "fit_line_wtls",
    "load_gain_params",
    "make_grid_2d",
    "optimize_gain_params",
    "prepare_row_mf_bank",
    "save_gain_params",
]
