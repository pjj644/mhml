"""Problem 3: GPU-accelerated full-array 3D imaging and spatial localization."""

from .imaging_3d import (
    BackProjectionConfig,
    GainConfig,
    ImagingResult3D,
    TheoreticalResolution,
    VoxelGrid3D,
    compute_matched_filter_batch,
    compute_theoretical_resolution,
    configure_matplotlib_chinese,
    make_voxel_grid,
    reconstruct_2d_row_slice,
    reconstruct_3d,
    simulate_scatterer_echoes,
)
from .wall_3d import (
    PlaneFitResult,
    WallAnalysisResult,
    analyze_wall_3d,
    compare_3d_vs_2d_wall,
    extract_wall_ridge_points,
    fit_plane_ransac_svd,
)
from .metal_3d import (
    MetalAnalysisResult,
    MetalTargetCluster,
    analyze_metal_targets_3d,
    cfar_3d_ca,
    connected_components_3d,
    sparse_fista_refine_roi,
)

__all__ = [
    # imaging_3d
    "BackProjectionConfig",
    "GainConfig",
    "ImagingResult3D",
    "TheoreticalResolution",
    "VoxelGrid3D",
    "compute_matched_filter_batch",
    "compute_theoretical_resolution",
    "configure_matplotlib_chinese",
    "make_voxel_grid",
    "reconstruct_2d_row_slice",
    "reconstruct_3d",
    "simulate_scatterer_echoes",
    # wall_3d
    "PlaneFitResult",
    "WallAnalysisResult",
    "analyze_wall_3d",
    "compare_3d_vs_2d_wall",
    "extract_wall_ridge_points",
    "fit_plane_ransac_svd",
    # metal_3d
    "MetalAnalysisResult",
    "MetalTargetCluster",
    "analyze_metal_targets_3d",
    "cfar_3d_ca",
    "connected_components_3d",
    "sparse_fista_refine_roi",
]
