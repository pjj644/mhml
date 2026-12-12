"""Problem 3.2: Metal target 3D CFAR detection, BFS clustering, localization, and FISTA refinement."""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch

from common import BAND_WORK, C_LIGHT, FS, NP, band_mask, get_lfm_reference_pos_spec, get_pos_freqs

from .imaging_3d import (
    ImagingResult3D,
    VoxelGrid3D,
    assemble_array_positions,
    configure_matplotlib_chinese,
    make_voxel_grid,
)
from .wall_3d import PlaneFitResult, extract_wall_ridge_points, fit_plane_ransac_svd


@dataclass(frozen=True)
class MetalTargetCluster:
    """Quantitative 3D spatial localization and uncertainty record for one metal target."""

    cluster_id: int
    semantic_label: str
    peak_x_cm: float
    peak_y_cm: float
    peak_z_cm: float
    centroid_x_cm: float
    centroid_y_cm: float
    centroid_z_cm: float
    centroid_3db_x_cm: float
    centroid_3db_y_cm: float
    centroid_3db_z_cm: float
    bbox_3db_cm: dict[str, float]
    bbox_6db_cm: dict[str, float]
    z_fwhm_cm: float
    z_3db_cm: float
    z_coverage_ratio: float
    sigma_x_cm: float
    sigma_y_cm: float
    sigma_z_cm: float
    peak_amp: float
    integrated_energy: float
    scr_3d_db: float
    n_voxels_6db: int
    z_psf_cm: float = 0.0
    z_fwhm_over_psf: float = 0.0
    z_12db_cm: float = 0.0
    z_15db_cm: float = 0.0
    z_15db_over_psf: float = 0.0
    z_upper_persistence: float = 0.0
    rcs_amp_proxy: float = 0.0
    rcs_rel_db: float = 0.0
    z_psf_upper_bp: float = 0.0
    z_psf_lower_bp: float = 0.0
    z_psf_upper_lower_ratio_bp: float = 0.0
    z_psf_upper_lower_ratio_cf: float = 0.0
    z_psf_symmetry_score: float = 0.0
    pillar_continuity_score: float = 0.0
    cfar_n_voxels: int = 0
    cfar_z_min_cm: float = 0.0
    cfar_z_max_cm: float = 0.0
    cfar_min_rel_db: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        for pfx, box in (("3db", self.bbox_3db_cm), ("6db", self.bbox_6db_cm)):
            for k, v in box.items():
                d[f"bbox_{pfx}_{k}"] = v
        d.pop("bbox_3db_cm", None)
        d.pop("bbox_6db_cm", None)
        return d


@dataclass
class MetalAnalysisResult:
    """Complete segmentation, localization, background wall, and FISTA results for Problem 3.2."""

    targets: list[MetalTargetCluster]
    background_wall: PlaneFitResult | None
    label_volume: np.ndarray  # (Nx, Ny, Nz) int32 cluster labels in foreground
    cfar_mask: np.ndarray  # (Nx, Ny, Nz) bool
    occlusion_metrics: dict[str, float]
    fista_comparisons: dict[str, dict[str, Any]]


def _box_sum_3d_integral(arr: np.ndarray, radius: tuple[int, int, int]) -> np.ndarray:
    """Compute centered 3D box sum with zero-padded boundaries in O(N_vox) using 3D prefix sums."""
    rx, ry, rz = int(radius[0]), int(radius[1]), int(radius[2])
    nx, ny, nz = arr.shape
    padded = np.pad(arr.astype(np.float64), ((rx + 1, rx), (ry + 1, ry), (rz + 1, rz)), mode="constant")
    sat = padded.cumsum(axis=0).cumsum(axis=1).cumsum(axis=2)

    x0, x1 = 0, 2 * rx + 1
    y0, y1 = 0, 2 * ry + 1
    z0, z1 = 0, 2 * rz + 1
    return (
        sat[x1 : x1 + nx, y1 : y1 + ny, z1 : z1 + nz]
        - sat[x0 : x0 + nx, y1 : y1 + ny, z1 : z1 + nz]
        - sat[x1 : x1 + nx, y0 : y0 + ny, z1 : z1 + nz]
        - sat[x1 : x1 + nx, y1 : y1 + ny, z0 : z0 + nz]
        + sat[x0 : x0 + nx, y0 : y0 + ny, z1 : z1 + nz]
        + sat[x0 : x0 + nx, y1 : y1 + ny, z0 : z0 + nz]
        + sat[x1 : x1 + nx, y0 : y0 + ny, z0 : z0 + nz]
        - sat[x0 : x0 + nx, y0 : y0 + ny, z0 : z0 + nz]
    )


def cfar_3d_ca(
    volume: np.ndarray,
    guard_radius: tuple[int, int, int] = (3, 4, 3),
    train_radius: tuple[int, int, int] = (7, 9, 6),
    alpha_scale: float = 6.0,
    rel_amp_floor: float = 0.16,
    power_mode: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy 3D Cell-Averaging CFAR detector via 3D summed-area tables (no scipy).

    Returns `(detection_mask, threshold_volume)` matching `volume` shape.
    """
    field = (volume.astype(np.float64) ** 2) if power_mode else volume.astype(np.float64)
    ones = np.ones_like(field, dtype=np.float64)

    sum_train = _box_sum_3d_integral(field, train_radius)
    cnt_train = _box_sum_3d_integral(ones, train_radius)
    sum_guard = _box_sum_3d_integral(field, guard_radius)
    cnt_guard = _box_sum_3d_integral(ones, guard_radius)

    bg_sum = np.maximum(sum_train - sum_guard, 0.0)
    bg_cnt = np.maximum(cnt_train - cnt_guard, 1.0)
    bg_mean = bg_sum / bg_cnt

    thresh_field = alpha_scale * bg_mean
    amp_floor = rel_amp_floor * float(np.max(volume))
    mask = (field > thresh_field) & (volume >= amp_floor)
    thresh_amp = np.sqrt(thresh_field) if power_mode else thresh_field
    return mask, thresh_amp.astype(np.float32)


def connected_components_3d(
    binary_mask: np.ndarray,
    connectivity: int = 26,
) -> tuple[np.ndarray, int]:
    """Pure-NumPy/Python 3D connected-component labeling via BFS queue (no scipy)."""
    mask = np.asarray(binary_mask, dtype=bool)
    nx, ny, nz = mask.shape
    labels = np.zeros(mask.shape, dtype=np.int32)
    coords = np.argwhere(mask)
    if coords.size == 0:
        return labels, 0

    if connectivity == 6:
        offsets = [(-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1)]
    elif connectivity == 26:
        offsets = [
            (dx, dy, dz)
            for dx in (-1, 0, 1)
            for dy in (-1, 0, 1)
            for dz in (-1, 0, 1)
            if not (dx == 0 and dy == 0 and dz == 0)
        ]
    else:
        raise ValueError(f"Expected connectivity 6 or 26, got {connectivity}")

    curr_label = 0
    for start in coords:
        sx, sy, sz = int(start[0]), int(start[1]), int(start[2])
        if labels[sx, sy, sz] != 0:
            continue
        curr_label += 1
        labels[sx, sy, sz] = curr_label
        queue: deque[tuple[int, int, int]] = deque([(sx, sy, sz)])
        while queue:
            cx, cy, cz = queue.popleft()
            for dx, dy, dz in offsets:
                nx_i, ny_i, nz_i = cx + dx, cy + dy, cz + dz
                if (
                    0 <= nx_i < nx
                    and 0 <= ny_i < ny
                    and 0 <= nz_i < nz
                    and mask[nx_i, ny_i, nz_i]
                    and labels[nx_i, ny_i, nz_i] == 0
                ):
                    labels[nx_i, ny_i, nz_i] = curr_label
                    queue.append((nx_i, ny_i, nz_i))

    return labels, curr_label


def _parabolic_peak_3d(vol: np.ndarray, ix: int, iy: int, iz: int, grid: VoxelGrid3D) -> tuple[float, float, float]:
    """Sub-voxel quadratic peak refinement in `(x, y, z)` returned in cm."""
    def _off(axis_vals: np.ndarray, idx: int) -> float:
        if idx <= 0 or idx >= axis_vals.size - 1:
            return 0.0
        vm, v0, vp = float(axis_vals[idx - 1]), float(axis_vals[idx]), float(axis_vals[idx + 1])
        denom = vm - 2.0 * v0 + vp
        if denom >= -1e-18:
            return 0.0
        return float(np.clip(0.5 * (vm - vp) / denom, -0.5, 0.5))

    dx_cm = grid.dx_m * 100.0
    dy_cm = grid.dy_m * 100.0
    dz_cm = grid.dz_m * 100.0
    ox = _off(vol[:, iy, iz], ix)
    oy = _off(vol[ix, :, iz], iy)
    oz = _off(vol[ix, iy, :], iz)
    return (
        float(grid.x_cm[ix] + ox * dx_cm),
        float(grid.y_cm[iy] + oy * dy_cm),
        float(grid.z_cm[iz] + oz * dz_cm),
    )


def _compute_z_extent_fwhm(z_cm: np.ndarray, z_prof: np.ndarray, frac: float = 0.5) -> float:
    """Compute contiguous main-peak FWHM (cm) along z where `z_prof >= frac * max(z_prof)`."""
    if z_prof.size < 2 or float(np.max(z_prof)) <= 0.0:
        return 0.0
    i_pk = int(np.argmax(z_prof))
    thresh = frac * float(z_prof[i_pk])
    i_lo = i_pk
    while i_lo > 0 and z_prof[i_lo - 1] >= thresh:
        i_lo -= 1
    i_hi = i_pk
    while i_hi < z_prof.size - 1 and z_prof[i_hi + 1] >= thresh:
        i_hi += 1

    dz = float(z_cm[1] - z_cm[0])
    if i_lo > 0:
        t = (thresh - float(z_prof[i_lo - 1])) / max(float(z_prof[i_lo] - z_prof[i_lo - 1]), 1e-18)
        z_lo = float(z_cm[i_lo - 1]) + float(np.clip(t, 0.0, 1.0)) * dz
    else:
        z_lo = float(z_cm[0]) - 0.5 * dz

    if i_hi < z_prof.size - 1:
        t = (float(z_prof[i_hi]) - thresh) / max(float(z_prof[i_hi] - z_prof[i_hi + 1]), 1e-18)
        z_hi = float(z_cm[i_hi]) + float(np.clip(t, 0.0, 1.0)) * dz
    else:
        z_hi = float(z_cm[-1]) + 0.5 * dz

    return max(0.0, z_hi - z_lo)


def _merge_vertical_fragments(
    labels: np.ndarray,
    n_labels: int,
    vol: np.ndarray,
    grid: VoxelGrid3D,
    xy_merge_cm: float = 16.0,
) -> tuple[np.ndarray, list[int]]:
    """Merge connected components that share nearly identical (x, y) coordinates (vertical splits)."""
    if n_labels == 0:
        return labels, []
    summaries: list[tuple[int, float, float, float]] = []
    for cid in range(1, n_labels + 1):
        mask = labels == cid
        if not np.any(mask):
            continue
        w = vol[mask].astype(np.float64) ** 2
        pts = np.argwhere(mask)
        w_sum = float(np.sum(w)) + 1e-18
        cx = float(np.sum(grid.x_cm[pts[:, 0]] * w) / w_sum)
        cy = float(np.sum(grid.y_cm[pts[:, 1]] * w) / w_sum)
        pk = float(np.max(vol[mask]))
        summaries.append((cid, cx, cy, pk))

    summaries.sort(key=lambda t: t[3], reverse=True)
    remap: dict[int, int] = {}
    kept_centers: list[tuple[int, float, float]] = []
    for cid, cx, cy, _ in summaries:
        merged_to = None
        for k_id, kx, ky in kept_centers:
            if np.hypot(cx - kx, cy - ky) <= xy_merge_cm:
                merged_to = k_id
                break
        if merged_to is None:
            new_id = len(kept_centers) + 1
            remap[cid] = new_id
            kept_centers.append((new_id, cx, cy))
        else:
            remap[cid] = merged_to

    out_labels = np.zeros_like(labels)
    for old_id, new_id in remap.items():
        out_labels[labels == old_id] = new_id
    return out_labels, [t[0] for t in kept_centers]


def _extract_cluster_stats(
    cid: int,
    cluster_mask: np.ndarray,
    vol_fg: np.ndarray,
    grid_fg: VoxelGrid3D,
    fg_noise_rms: float,
    vol_bp_degain_fg: np.ndarray | None = None,
    radius_xy_cm: float = 18.0,
) -> MetalTargetCluster:
    """Compute centroid, -3dB/-6dB bounding boxes, z-FWHM, uncertainty, and 3D-SCR."""
    # Anchor around peak within cluster_mask, then evaluate core in local cylinder so -6dB/-3dB
    # boundaries are crisp and uncontaminated by distant targets
    masked_vals = np.where(cluster_mask, vol_fg, 0.0)
    ix_pk, iy_pk, iz_pk = np.unravel_index(int(np.argmax(masked_vals)), vol_fg.shape)
    peak_amp = float(vol_fg[ix_pk, iy_pk, iz_pk])
    pk_x, pk_y, pk_z = _parabolic_peak_3d(vol_fg, int(ix_pk), int(iy_pk), int(iz_pk), grid_fg)

    # V3-C3: Record exact per-target CFAR detection volume metadata for dynamic legend & regression gates
    cfar_pts = np.argwhere(cluster_mask)
    cfar_n_voxels = int(cfar_pts.shape[0])
    if cfar_n_voxels > 0:
        cfar_z_min = float(np.min(grid_fg.z_cm[cfar_pts[:, 2]]))
        cfar_z_max = float(np.max(grid_fg.z_cm[cfar_pts[:, 2]]))
        cfar_min_amp = float(np.min(vol_fg[cluster_mask]))
        cfar_min_rel_db = float(20.0 * np.log10(max(cfar_min_amp, 1e-18) / max(peak_amp, 1e-18)))
    else:
        cfar_z_min, cfar_z_max, cfar_min_rel_db = float(pk_z), float(pk_z), 0.0

    dx_grid = grid_fg.x_cm[:, None, None] - grid_fg.x_cm[ix_pk]
    dy_grid = grid_fg.y_cm[None, :, None] - grid_fg.y_cm[iy_pk]
    local_cyl = (dx_grid**2 + dy_grid**2) <= (radius_xy_cm**2)

    core_6db = local_cyl & (vol_fg >= 0.50 * peak_amp)
    core_3db = local_cyl & (vol_fg >= 0.70710678 * peak_amp)
    if not np.any(core_6db):
        core_6db = cluster_mask
    if not np.any(core_3db):
        core_3db = core_6db

    def _weighted_stats(mask: np.ndarray) -> tuple[float, float, float, float, float, float, dict[str, float]]:
        pts = np.argwhere(mask)
        xs = grid_fg.x_cm[pts[:, 0]]
        ys = grid_fg.y_cm[pts[:, 1]]
        zs = grid_fg.z_cm[pts[:, 2]]
        w = vol_fg[mask].astype(np.float64) ** 2
        w_sum = float(np.sum(w)) + 1e-18
        mx = float(np.sum(xs * w) / w_sum)
        my = float(np.sum(ys * w) / w_sum)
        mz = float(np.sum(zs * w) / w_sum)
        sx = float(np.sqrt(np.sum(((xs - mx) ** 2) * w) / w_sum))
        sy = float(np.sqrt(np.sum(((ys - my) ** 2) * w) / w_sum))
        sz = float(np.sqrt(np.sum(((zs - mz) ** 2) * w) / w_sum))
        box = {
            "x_min_cm": float(np.min(xs)),
            "x_max_cm": float(np.max(xs)),
            "y_min_cm": float(np.min(ys)),
            "y_max_cm": float(np.max(ys)),
            "z_min_cm": float(np.min(zs)),
            "z_max_cm": float(np.max(zs)),
        }
        return mx, my, mz, sx, sy, sz, box

    cx6, cy6, cz6, sx6, sy6, sz6, box6 = _weighted_stats(core_6db)
    cx3, cy3, cz3, _, _, _, box3 = _weighted_stats(core_3db)

    # Vertical z profile inside local xy neighborhood of the target peak
    xy_core = (dx_grid[:, :, 0] ** 2 + dy_grid[:, :, 0] ** 2) <= (10.0**2)
    z_prof = np.max(vol_fg[xy_core, :], axis=0)
    z_prof_norm = z_prof / max(float(np.max(z_prof)), 1e-18)
    z_fwhm = _compute_z_extent_fwhm(grid_fg.z_cm, z_prof, frac=0.50)
    z_3db = _compute_z_extent_fwhm(grid_fg.z_cm, z_prof, frac=0.70710678)
    z_12db = _compute_z_extent_fwhm(grid_fg.z_cm, z_prof, frac=0.25118864)
    z_15db = _compute_z_extent_fwhm(grid_fg.z_cm, z_prof, frac=0.17782794)
    z_span = max(1e-6, float(grid_fg.z_cm[-1] - grid_fg.z_cm[0]))
    z_cov = float(np.clip(z_fwhm / z_span, 0.0, 1.0))

    # Range-dependent one-way elevation PSF: Delta_z_PSF(y) = lambda_c * y / L_z (lambda_c=10 cm, L_z=49 cm)
    z_psf_cm = float((C_LIGHT / 3.0e9 * 100.0) * max(cy6, 10.0) / 49.0)
    z_fwhm_over_psf = float(z_fwhm / max(z_psf_cm, 1e-6))
    z_15db_over_psf = float(z_15db / max(z_psf_cm, 1e-6))

    # Legacy diagnostic: fixed z >= 62 cm persistence (reported only for transparency; NOT used in classification)
    upper_mask = grid_fg.z_cm >= 62.0
    z_upper_persistence = float(np.mean(z_prof_norm[upper_mask])) if np.any(upper_mask) else 0.0

    # V2-C2: Strictly range-invariant physics features (swap-proof & equal-point invariant):
    # 1) Free-space two-way spreading-compensated physical RCS amplitude proxy: |V_BP(G=1)| * y_m^2
    bp_src = vol_bp_degain_fg if vol_bp_degain_fg is not None else vol_fg
    z_prof_bp = np.max(bp_src[xy_core, :], axis=0)
    pk_bp_degain = float(np.max(z_prof_bp))
    rcs_amp_proxy = float(pk_bp_degain * ((max(cy6, 10.0) / 100.0) ** 2))
    z_prof_bp_norm = z_prof_bp / max(pk_bp_degain, 1e-18)

    # 2) Dimensionless PSF-normalized elevation coordinate z_tilde = (z - z_pk) / Delta_z_PSF(y)
    #    Compare symmetrically capped upper tail [+0.55, +z_cap] vs lower tail [-z_cap, -0.55] on
    #    both CF-BP and de-gained BP (V3-H1: prevents fixed-grid asymmetric truncation bias at far y).
    #    Smooth full-height vertical pillar reflects symmetrically across SIMO band [40.5, 65.0] cm,
    #    while finite-height shovel sitting on brick supports exhibits strong lower-tail asymmetry.
    z_pk_prof = float(grid_fg.z_cm[int(np.argmax(z_prof))])
    z_tilde = (grid_fg.z_cm - z_pk_prof) / max(z_psf_cm, 1e-6)
    z_cap = min(1.35, float(np.max(z_tilde)), float(-np.min(z_tilde)))
    if z_cap < 0.60:
        z_cap = 1.35
    u_band = (z_tilde >= 0.55) & (z_tilde <= z_cap)
    l_band = (z_tilde <= -0.55) & (z_tilde >= -z_cap)
    up_bp = float(np.mean(z_prof_bp_norm[u_band])) if np.any(u_band) else 0.0
    lo_bp = float(np.mean(z_prof_bp_norm[l_band])) if np.any(l_band) else 0.0
    up_cf = float(np.mean(z_prof_norm[u_band])) if np.any(u_band) else 0.0
    lo_cf = float(np.mean(z_prof_norm[l_band])) if np.any(l_band) else 0.0
    ratio_ul_bp = float(up_bp / max(lo_bp, 1e-4))
    ratio_ul_cf = float(up_cf / max(lo_cf, 1e-4))
    sym_score = float(
        0.60 * min(ratio_ul_cf / 1.2, 1.0)
        + 0.40 * min(ratio_ul_bp / 1.2, 1.0)
    )
    # Intrinsic single-target score before peer RCS normalization (finalized in `_assign_semantic_labels`)
    pillar_score = float(0.50 * 0.50 + 0.50 * sym_score)

    int_energy = float(np.sum(vol_fg[core_6db].astype(np.float64) ** 2))
    scr_db = float(20.0 * np.log10(peak_amp / max(fg_noise_rms, 1e-18)))

    return MetalTargetCluster(
        cluster_id=cid,
        semantic_label="",
        peak_x_cm=pk_x,
        peak_y_cm=pk_y,
        peak_z_cm=pk_z,
        centroid_x_cm=cx6,
        centroid_y_cm=cy6,
        centroid_z_cm=cz6,
        centroid_3db_x_cm=cx3,
        centroid_3db_y_cm=cy3,
        centroid_3db_z_cm=cz3,
        bbox_3db_cm=box3,
        bbox_6db_cm=box6,
        z_fwhm_cm=z_fwhm,
        z_3db_cm=z_3db,
        z_coverage_ratio=z_cov,
        sigma_x_cm=sx6,
        sigma_y_cm=sy6,
        sigma_z_cm=sz6,
        peak_amp=peak_amp,
        integrated_energy=int_energy,
        scr_3d_db=scr_db,
        n_voxels_6db=int(np.count_nonzero(core_6db)),
        z_psf_cm=z_psf_cm,
        z_fwhm_over_psf=z_fwhm_over_psf,
        z_12db_cm=z_12db,
        z_15db_cm=z_15db,
        z_15db_over_psf=z_15db_over_psf,
        z_upper_persistence=z_upper_persistence,
        rcs_amp_proxy=rcs_amp_proxy,
        rcs_rel_db=0.0,
        z_psf_upper_bp=up_bp,
        z_psf_lower_bp=lo_bp,
        z_psf_upper_lower_ratio_bp=ratio_ul_bp,
        z_psf_upper_lower_ratio_cf=ratio_ul_cf,
        z_psf_symmetry_score=sym_score,
        pillar_continuity_score=pillar_score,
        cfar_n_voxels=cfar_n_voxels,
        cfar_z_min_cm=cfar_z_min,
        cfar_z_max_cm=cfar_z_max,
        cfar_min_rel_db=cfar_min_rel_db,
    )


def _assign_semantic_labels(clusters: list[MetalTargetCluster]) -> list[MetalTargetCluster]:
    """Classify clusters into Metal Pillar vs Metal Shovel via range-invariant physics features (V2-C2).

    Combines:
      1. Free-space range-normalized RCS proxy `|V_BP(G=1)| * y^2` (peer-relative dB advantage);
      2. Dimensionless PSF-normalized upper/lower tail symmetry ratio `S_ul` on `z_tilde = (z-z_pk)/Delta_z_PSF`.
    Passes equal-point range invariance, normal far-pillar/near-shovel, and swapped near-pillar/far-shovel tests.
    """
    if not clusters:
        return []
    if len(clusters) == 1:
        c = clusters[0]
        score = float(0.50 * 0.50 + 0.50 * c.z_psf_symmetry_score)
        lbl = "Metal Pillar (金属柱)" if score >= 0.55 else "Metal Shovel (金属铲)"
        return [MetalTargetCluster(**{**asdict(c), "pillar_continuity_score": score, "semantic_label": lbl})]

    # Compute peer-relative free-space RCS advantage across the top 2 foreground metal targets
    rcs_vals = np.array([max(c.rcs_amp_proxy, 1e-18) for c in clusters[:2]], dtype=np.float64)
    rcs_geo = float(np.exp(np.mean(np.log(rcs_vals))))
    rescored: list[MetalTargetCluster] = []
    for c in clusters[:2]:
        rcs_rel_db = float(20.0 * np.log10(max(c.rcs_amp_proxy, 1e-18) / max(rcs_geo, 1e-18)))
        rcs_score = float(0.50 + 0.50 * np.tanh(rcs_rel_db / 6.0))
        final_score = float(0.50 * rcs_score + 0.50 * c.z_psf_symmetry_score)
        rescored.append(
            MetalTargetCluster(
                **{
                    **asdict(c),
                    "rcs_rel_db": rcs_rel_db,
                    "pillar_continuity_score": final_score,
                }
            )
        )

    top2 = sorted(
        rescored,
        key=lambda c: (c.pillar_continuity_score, c.z_psf_symmetry_score, c.rcs_amp_proxy),
        reverse=True,
    )
    pillar = MetalTargetCluster(**{**asdict(top2[0]), "semantic_label": "Metal Pillar (金属柱)"})
    shovel = MetalTargetCluster(**{**asdict(top2[1]), "semantic_label": "Metal Shovel (金属铲)"})
    labeled = [pillar, shovel]
    for extra in clusters[2:]:
        labeled.append(
            MetalTargetCluster(**{**asdict(extra), "semantic_label": f"Secondary Clutter #{extra.cluster_id}"})
        )
    return labeled


def _detect_background_wall_y_cm(vol: np.ndarray, grid: VoxelGrid3D) -> float:
    """Data-driven detection of the far background wall range y_wall_cm without hardcoded split."""
    y_cm = grid.y_cm
    far_mask = (y_cm >= 150.0) & (y_cm <= min(float(y_cm[-1]) - 5.0, 240.0))
    if not np.any(far_mask):
        return 205.0
    far_y = y_cm[far_mask]
    # Max over z, then 70th percentile across x highlights horizontally continuous background wall
    xy_mip = np.max(vol[:, far_mask, :], axis=2)  # (Nx, Ny_far)
    horiz_prof = np.quantile(xy_mip, 0.70, axis=0)
    return float(far_y[int(np.argmax(horiz_prof))])


def analyze_metal_targets_3d(
    result_3d: ImagingResult3D,
    fg_y_bounds_cm: tuple[float, float] | None = None,
    bg_y_bounds_cm: tuple[float, float] | None = None,
    cfar_alpha: float = 5.5,
    rel_amp_floor: float = 0.02,
    max_targets: int = 2,
) -> MetalAnalysisResult:
    """Segment foreground metal targets from occluded background wall and compute 3D localizations.

    When `fg_y_bounds_cm` / `bg_y_bounds_cm` are None, automatically locates the background wall
    range `y_wall_est` from the far-range horizontal energy profile and places the foreground/
    background split 25 cm in front of the detected wall.
    """
    grid = result_3d.grid
    vol = result_3d.v_cf
    y_cm = grid.y_cm

    y_wall_est = _detect_background_wall_y_cm(vol, grid)
    if fg_y_bounds_cm is None:
        fg_y_hi = float(np.clip(y_wall_est - 25.0, 140.0, 185.0))
        fg_y_bounds_cm = (20.0, fg_y_hi)
    if bg_y_bounds_cm is None:
        bg_y_lo = float(np.clip(y_wall_est - 25.0, 160.0, float(y_cm[-1]) - 20.0))
        bg_y_hi = float(min(float(y_cm[-1]), y_wall_est + 38.0))
        bg_y_bounds_cm = (bg_y_lo, bg_y_hi)

    iy_fg = np.flatnonzero((y_cm >= fg_y_bounds_cm[0]) & (y_cm <= fg_y_bounds_cm[1]))
    if iy_fg.size < 5:
        raise ValueError("Foreground y ROI is empty")

    grid_fg = VoxelGrid3D(x_m=grid.x_m, y_m=grid.y_m[iy_fg], z_m=grid.z_m)
    vol_fg = vol[:, iy_fg, :]

    dx_cm = max(0.5, grid_fg.dx_m * 100.0)
    dy_cm = max(0.5, grid_fg.dy_m * 100.0)
    dz_cm = max(0.5, grid_fg.dz_m * 100.0)
    guard_r = (
        max(2, int(round(6.0 / dx_cm))),
        max(3, int(round(9.0 / dy_cm))),
        max(2, int(round(8.0 / dz_cm))),
    )
    train_r = (
        max(guard_r[0] + 3, int(round(14.0 / dx_cm))),
        max(guard_r[1] + 4, int(round(20.0 / dy_cm))),
        max(guard_r[2] + 3, int(round(16.0 / dz_cm))),
    )
    cfar_fg, _ = cfar_3d_ca(
        vol_fg,
        guard_radius=guard_r,
        train_radius=train_r,
        alpha_scale=cfar_alpha,
        rel_amp_floor=rel_amp_floor,
        power_mode=True,
    )
    raw_labels, n_raw = connected_components_3d(cfar_fg, connectivity=26)
    merged_labels, kept_ids = _merge_vertical_fragments(raw_labels, n_raw, vol_fg, grid_fg, xy_merge_cm=16.0)

    # Fallback: if CFAR misses weak second target or merges everything, adapt relative floor
    if len(kept_ids) < 2:
        fallback_mask = vol_fg >= max(0.09 * float(np.max(vol_fg)), 1e-12)
        fb_labels, n_fb = connected_components_3d(fallback_mask, connectivity=26)
        merged_labels, kept_ids = _merge_vertical_fragments(
            fb_labels, n_fb, vol_fg, grid_fg, xy_merge_cm=16.0
        )
        cfar_fg = cfar_fg | fallback_mask

    # Filter out tiny noise specks and rank by peak amplitude (0.04 floor preserves weak near Shovel
    # under beta=0 free-space gain without truncating its local CA-CFAR cloud, V3-C3)
    valid_ids: list[tuple[int, float]] = []
    fg_max = float(np.max(vol_fg))
    for cid in kept_ids:
        m = merged_labels == cid
        cnt = int(np.count_nonzero(m))
        pk = float(np.max(vol_fg[m]))
        if cnt >= 4 and pk >= 0.04 * fg_max:
            valid_ids.append((cid, pk))
    valid_ids.sort(key=lambda t: t[1], reverse=True)
    selected_ids = [cid for cid, _ in valid_ids[:max_targets]]

    # Background noise RMS in foreground outside selected target cylinders
    noise_mask = np.ones(vol_fg.shape, dtype=bool)
    for cid in selected_ids:
        m = merged_labels == cid
        ix_pk, iy_pk, _ = np.unravel_index(int(np.argmax(np.where(m, vol_fg, 0.0))), vol_fg.shape)
        dx_g = grid_fg.x_cm[:, None, None] - grid_fg.x_cm[ix_pk]
        dy_g = grid_fg.y_cm[None, :, None] - grid_fg.y_cm[iy_pk]
        noise_mask &= (dx_g**2 + dy_g**2) > (18.0**2)
    fg_noise_rms = float(np.sqrt(np.mean(vol_fg[noise_mask] ** 2))) if np.any(noise_mask) else float(
        np.percentile(vol_fg, 50)
    )

    if result_3d.gain_config.enabled:
        g_y_full = result_3d.gain_config.evaluate_numpy(grid.y_m)[None, :, None]
        vol_bp_degain = result_3d.v_bp_abs / np.maximum(g_y_full, 1e-6)
    else:
        vol_bp_degain = result_3d.v_bp_abs
    vol_bp_degain_fg = vol_bp_degain[:, iy_fg, :]

    clusters = [
        _extract_cluster_stats(
            cid=i + 1,
            cluster_mask=(merged_labels == cid),
            vol_fg=vol_fg,
            grid_fg=grid_fg,
            fg_noise_rms=fg_noise_rms,
            vol_bp_degain_fg=vol_bp_degain_fg,
        )
        for i, cid in enumerate(selected_ids)
    ]
    clusters = _assign_semantic_labels(clusters)

    # Map foreground labels back onto full grid using contiguous slice (view, not fancy-index copy)
    iy_lo, iy_hi = int(iy_fg[0]), int(iy_fg[-1]) + 1
    full_labels = np.zeros(vol.shape, dtype=np.int32)
    full_cfar = np.zeros(vol.shape, dtype=bool)
    for idx_c, cid in enumerate(selected_ids):
        sub_m = merged_labels == cid
        full_labels[:, iy_lo:iy_hi, :][sub_m] = idx_c + 1
    full_cfar[:, iy_lo:iy_hi, :] = cfar_fg

    # Background wall fit + occlusion check behind detected targets (V2-C3 pure de-gained ridge;
    # V3-H3a excludes foreground target shadow columns |x - x_c| <= 12 cm to eliminate asymmetric tilt)
    bg_wall: PlaneFitResult | None = None
    occlusion: dict[str, float] = {}
    try:
        pts_bg, w_bg = extract_wall_ridge_points(
            vol_bp_degain,
            grid,
            y_bounds_cm=bg_y_bounds_cm,
            z_bounds_cm=(24.0, 76.0),
            amp_rel_thresh=0.25,
            first_peak_frac=0.65,
        )
        clear_pt_mask = np.ones(pts_bg.shape[0], dtype=bool)
        for c in clusters:
            clear_pt_mask &= np.abs(pts_bg[:, 0] * 100.0 - c.centroid_x_cm) > 12.0
        if int(np.count_nonzero(clear_pt_mask)) >= 10:
            pts_bg_fit = pts_bg[clear_pt_mask]
            w_bg_fit = w_bg[clear_pt_mask]
        else:
            pts_bg_fit = pts_bg
            w_bg_fit = w_bg
        bg_wall = fit_plane_ransac_svd(
            pts_bg_fit,
            w_bg_fit,
            label="Occluded Background Wall (遮蔽背景后墙)",
            inlier_thresh_m=0.05,
            seed=44,
        )
        iy_bg = np.flatnonzero((y_cm >= bg_y_bounds_cm[0]) & (y_cm <= bg_y_bounds_cm[1]))
        wall_profile_x = np.max(vol[:, iy_bg, :], axis=(1, 2))
        shadow_x_mask = np.zeros(grid.x_cm.size, dtype=bool)
        for c in clusters:
            shadow_x_mask |= np.abs(grid.x_cm - c.centroid_x_cm) <= 10.0
        clear_x_mask = ~shadow_x_mask
        if np.any(shadow_x_mask) and np.any(clear_x_mask):
            amp_clear = float(np.mean(wall_profile_x[clear_x_mask]))
            amp_shad = float(np.mean(wall_profile_x[shadow_x_mask]))
            occlusion = {
                "wall_y_cm": float(bg_wall.y_at_x0_zmid_cm),
                "clear_wall_amp": amp_clear,
                "shadow_wall_amp": amp_shad,
                "occlusion_drop_db": float(20.0 * np.log10(max(amp_shad, 1e-12) / max(amp_clear, 1e-18))),
            }
    except ValueError:
        bg_wall = None

    return MetalAnalysisResult(
        targets=clusters,
        background_wall=bg_wall,
        label_volume=full_labels,
        cfar_mask=full_cfar,
        occlusion_metrics=occlusion,
        fista_comparisons={},
    )


def sparse_fista_refine_roi(
    signals_or_specs: np.ndarray,
    x_positions_m: np.ndarray,
    center_xy_cm: tuple[float, float],
    tau0_sys_s: float = 0.0,
    channel_weights: np.ndarray | None = None,
    freq_taper: np.ndarray | None = None,
    roi_half_xy_cm: tuple[float, float] = (8.0, 10.0),
    y_pad_cm: tuple[float, float] = (8.0, 8.0),
    z_bounds_cm: tuple[float, float] = (20.0, 80.0),
    z_pad_cm: tuple[float, float] = (10.0, 16.0),
    step_cm: tuple[float, float, float] = (2.0, 2.0, 2.0),
    freq_stride: int = 20,
    station_window_cm: float = 45.0,
    lam_ratio: float = 0.08,
    n_iters: int = 180,
    gate_roi_delay: bool = True,
    device: str = "auto",
) -> dict[str, Any]:
    """L1-regularized sparse FISTA 3D inversion on a focused sub-ROI to compress z-spread.

    Solves `min_sigma 0.5 * ||A sigma - y||_2^2 + lambda * ||sigma||_1` in the 2nd-Nyquist
    matched-filter frequency domain (with smooth delay gating around the ROI to reject distant
    walls or other targets) over subsampled in-band frequencies and nearby survey stations.
    """
    arr = np.asarray(signals_or_specs)
    is_spec = arr.shape[-1] == (NP // 2 + 1) and np.iscomplexobj(arr)
    specs = arr if is_spec else np.fft.rfft(arr, n=NP, axis=-1)

    x_pos_m = np.asarray(x_positions_m, dtype=np.float64)
    cx_m = center_xy_cm[0] / 100.0
    st_mask = np.abs(x_pos_m - cx_m) <= (station_window_cm / 100.0)
    if np.count_nonzero(st_mask) < 3:
        st_mask = np.ones(x_pos_m.size, dtype=bool)
    x_sub_m = x_pos_m[st_mask]
    specs_sub = specs[st_mask]  # (J_sub, 63, N_freq)

    # V2-O5 / V3-C2: Expand internal inversion domain in BOTH y (`y_pad_cm`) and z (`z_pad_cm`)
    # to absorb out-of-grid scatterer & secondary echo energy (e.g., 2 m tall pillar above z=80 cm
    # and rear support / +29 cm internal echoes beyond y_hi), then crop cleanly back to inner ROI.
    dy_step = float(step_cm[1])
    ny_pad_lo = max(0, int(round(float(y_pad_cm[0]) / max(dy_step, 1e-6))))
    ny_pad_hi = max(0, int(round(float(y_pad_cm[1]) / max(dy_step, 1e-6))))
    y_inner_bounds = (
        float(center_xy_cm[1]) - float(roi_half_xy_cm[1]),
        float(center_xy_cm[1]) + float(roi_half_xy_cm[1]),
    )
    y_pad_bounds = (
        y_inner_bounds[0] - ny_pad_lo * dy_step,
        y_inner_bounds[1] + ny_pad_hi * dy_step,
    )
    dz_step = float(step_cm[2])
    n_pad_lo = max(0, int(round(float(z_pad_cm[0]) / max(dz_step, 1e-6))))
    n_pad_hi = max(0, int(round(float(z_pad_cm[1]) / max(dz_step, 1e-6))))
    z_pad_bounds = (
        float(z_bounds_cm[0]) - n_pad_lo * dz_step,
        float(z_bounds_cm[1]) + n_pad_hi * dz_step,
    )
    roi_grid_pad = make_voxel_grid(
        x_bounds_cm=(center_xy_cm[0] - roi_half_xy_cm[0], center_xy_cm[0] + roi_half_xy_cm[0]),
        y_bounds_cm=y_pad_bounds,
        z_bounds_cm=z_pad_bounds,
        step_cm=step_cm,
    )
    vox_m = roi_grid_pad.voxels_xyz_m()  # (N_vox, 3)

    freqs = get_pos_freqs()
    b_full_mask = band_mask(freqs, BAND_WORK)
    b_idx = np.flatnonzero(b_full_mask)[::freq_stride]
    freqs_b = freqs[b_idx]  # (Nf,)
    ref_full = get_lfm_reference_pos_spec()
    ref_b = ref_full[b_idx]

    tx_all, rx_all = assemble_array_positions(x_sub_m)  # (M_sub, 3)
    m_sub = tx_all.shape[0]
    w_ch = (
        np.ones(63, dtype=np.float64)
        if channel_weights is None
        else np.asarray(channel_weights, dtype=np.float64)
    )
    w_ch = w_ch / (float(np.mean(w_ch)) + 1e-18)
    w_tr = np.tile(w_ch, x_sub_m.size)

    specs_flat = specs_sub.reshape(m_sub, freqs.size)
    if gate_roi_delay:
        # Transform to 1x matched-filter time domain, smoothly gate around ROI delay shell,
        # and transform back to positive frequencies (exact forward scale = 2 * |S_D(f)|^2).
        d_tx_np = vox_m[None, :, :] - tx_all[:, None, :]
        d_rx_np = vox_m[None, :, :] - rx_all[:, None, :]
        tau_roi = tau0_sys_s + (np.linalg.norm(d_tx_np, axis=-1) + np.linalg.norm(d_rx_np, axis=-1)) / C_LIGHT
        tau_lo = float(np.min(tau_roi)) - 1.5e-9
        tau_hi = float(np.max(tau_roi)) + 1.5e-9
        t_axis = np.arange(NP, dtype=np.float64) / FS
        taper_w = 1.0e-9
        gate = np.zeros(NP, dtype=np.float64)
        in_flat = (t_axis >= tau_lo) & (t_axis <= tau_hi)
        gate[in_flat] = 1.0
        rise = (t_axis >= tau_lo - taper_w) & (t_axis < tau_lo)
        fall = (t_axis > tau_hi) & (t_axis <= tau_hi + taper_w)
        gate[rise] = 0.5 * (1.0 + np.cos(np.pi * (tau_lo - t_axis[rise]) / taper_w))
        gate[fall] = 0.5 * (1.0 + np.cos(np.pi * (t_axis[fall] - tau_hi) / taper_w))

        mf_spec = np.zeros((m_sub, NP), dtype=np.complex128)
        idx_full = np.flatnonzero(b_full_mask)
        mf_spec[:, idx_full] = specs_flat[:, idx_full] * np.conj(ref_full[idx_full])[None, :]
        mf_time = np.fft.ifft(mf_spec, n=NP, axis=-1) * 2.0
        mf_gated_spec = np.fft.fft(mf_time * gate[None, :], n=NP, axis=-1)
        y_mat = mf_gated_spec[:, b_idx] * w_tr[:, None]
        kernel_spec_b = 2.0 * (np.abs(ref_b) ** 2)
    else:
        y_mat = specs_flat[:, b_idx] * w_tr[:, None]
        kernel_spec_b = ref_b

    if freq_taper is not None:
        taper_arr = np.asarray(freq_taper, dtype=np.float64)
        if taper_arr.shape[0] == freqs.size:
            kernel_spec_b = kernel_spec_b * taper_arr[b_idx]

    y_vec = y_mat.reshape(-1).astype(np.complex64)

    dev = torch.device("cuda" if (device == "auto" and torch.cuda.is_available()) else "cpu")
    tx_t = torch.from_numpy(tx_all).to(device=dev, dtype=torch.float64)
    rx_t = torch.from_numpy(rx_all).to(device=dev, dtype=torch.float64)
    vox_t = torch.from_numpy(vox_m).to(device=dev, dtype=torch.float64)
    f_t = torch.from_numpy(freqs_b).to(device=dev, dtype=torch.float64)
    ker_t = torch.from_numpy(kernel_spec_b.astype(np.complex64)).to(device=dev)
    w_tr_t = torch.from_numpy(w_tr).to(device=dev, dtype=torch.float32)

    with torch.no_grad():
        d_tx = vox_t[None, :, :] - tx_t[:, None, :]  # (M_sub, N_vox, 3)
        d_rx = vox_t[None, :, :] - rx_t[:, None, :]
        r_tx = torch.linalg.norm(d_tx, dim=-1)
        r_rx = torch.linalg.norm(d_rx, dim=-1)
        tau = tau0_sys_s + (r_tx + r_rx) / C_LIGHT  # (M_sub, N_vox)
        cos_tx = torch.clamp(d_tx[:, :, 1] / torch.clamp(r_tx, min=1e-6), min=0.0)
        cos_rx = torch.clamp(d_rx[:, :, 1] / torch.clamp(r_rx, min=1e-6), min=0.0)
        w_ang = torch.pow(cos_tx * cos_rx, 0.25).to(torch.float32)
        spread = (1.0 / torch.clamp(r_tx * r_rx, min=1e-4)).to(torch.float32)
        amp_scale = w_tr_t[:, None] * w_ang * spread  # (M_sub, N_vox)

        # Build forward operator A of shape (M_sub * Nf, N_vox) in-place to minimize GPU VRAM
        n_f = freqs_b.size
        n_vox_pad = vox_m.shape[0]
        a_norm = torch.empty((m_sub * n_f, n_vox_pad), dtype=torch.complex64, device=dev)
        for f_idx in range(n_f):
            f_val = f_t[f_idx]
            cycles = (FS - f_val) * tau
            frac = cycles - torch.floor(cycles)
            ph = (2.0 * np.pi * frac).to(torch.float32)
            a_norm[f_idx::n_f] = torch.complex(torch.cos(ph), torch.sin(ph)) * ker_t[f_idx] * amp_scale

        # Normalize operator columns in-place via power iteration for stable step size
        y_t = torch.from_numpy(y_vec).to(device=dev)
        col_norms = torch.linalg.norm(a_norm, dim=0).clamp(min=1e-12)
        a_norm.div_(col_norms[None, :])
        ah_y = a_norm.conj().T @ y_t

        v_pow = torch.ones(n_vox_pad, dtype=torch.complex64, device=dev)
        v_pow = v_pow / torch.linalg.norm(v_pow)
        for _ in range(15):
            v_next = a_norm.conj().T @ (a_norm @ v_pow)
            lip = float(torch.linalg.norm(v_next).item())
            if lip > 0:
                v_pow = v_next / lip
        lip = max(lip, 1e-6)
        step = 1.0 / lip
        lam = lam_ratio * float(torch.max(torch.abs(ah_y)).item())

        x_cur = torch.zeros(n_vox_pad, dtype=torch.complex64, device=dev)
        z_cur = x_cur.clone()
        t_k = 1.0
        for _ in range(n_iters):
            grad = a_norm.conj().T @ (a_norm @ z_cur - y_t)
            u = z_cur - step * grad
            mag = torch.abs(u)
            scale = torch.clamp(mag - step * lam, min=0.0) / torch.clamp(mag, min=1e-12)
            x_next = u * scale
            t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t_k * t_k))
            z_cur = x_next + ((t_k - 1.0) / t_next) * (x_next - x_cur)
            x_cur = x_next
            t_k = t_next

        # Rescale back to physical reflectivity on padded grid, then crop back to z_bounds_cm
        sigma_pad = (torch.abs(x_cur) / col_norms).cpu().numpy().reshape(roi_grid_pad.shape)
        del a_norm, y_t, ah_y, x_cur, z_cur, tau, amp_scale
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    y_keep = (roi_grid_pad.y_cm >= y_inner_bounds[0] - 1e-4) & (roi_grid_pad.y_cm <= y_inner_bounds[1] + 1e-4)
    z_keep = (roi_grid_pad.z_cm >= z_bounds_cm[0] - 1e-4) & (roi_grid_pad.z_cm <= z_bounds_cm[1] + 1e-4)
    roi_grid = VoxelGrid3D(
        x_m=roi_grid_pad.x_m,
        y_m=roi_grid_pad.y_m[y_keep],
        z_m=roi_grid_pad.z_m[z_keep],
    )
    sigma_amp = sigma_pad[:, y_keep, :][:, :, z_keep]
    in_mask_3d = np.broadcast_to(y_keep[None, :, None] & z_keep[None, None, :], sigma_pad.shape)
    tot_pad_e = float(np.sum(sigma_pad**2)) + 1e-30
    out_of_grid_frac = float(np.sum(sigma_pad[~in_mask_3d] ** 2) / tot_pad_e)

    ix_p, iy_p, iz_p = np.unravel_index(int(np.argmax(sigma_amp)), sigma_amp.shape)
    y_pk_cm = float(roi_grid.y_cm[iy_p])
    # Extract vertical profile in main-lobe range slice |y - peak_y| <= 2 cm (V3-C2) so leaning-shovel
    # / protruding-brick range slant does not artificially broaden the 1D elevation projection.
    y_main_mask = np.abs(roi_grid.y_cm - y_pk_cm) <= (max(2.0, dy_step) + 1e-3)
    z_prof_fista = np.max(sigma_amp[:, y_main_mask, :], axis=(0, 1))
    z_prof_peak_slice = np.max(sigma_amp[:, iy_p : iy_p + 1, :], axis=(0, 1))
    z_fwhm_fista = _compute_z_extent_fwhm(roi_grid.z_cm, z_prof_fista, frac=0.50)
    z_fwhm_peak_slice = _compute_z_extent_fwhm(roi_grid.z_cm, z_prof_peak_slice, frac=0.50)
    return {
        "roi_grid": roi_grid,
        "fista_amp": sigma_amp,
        "z_profile_fista": z_prof_fista,
        "z_fwhm_fista_cm": z_fwhm_fista,
        "z_fwhm_peak_slice_cm": z_fwhm_peak_slice,
        "y_pad_bounds_cm": list(y_pad_bounds),
        "z_pad_bounds_cm": list(z_pad_bounds),
        "out_of_grid_energy_absorbed_frac": out_of_grid_frac,
        "peak_xyz_cm": (
            float(roi_grid.x_cm[ix_p]),
            y_pk_cm,
            float(roi_grid.z_cm[iz_p]),
        ),
    }


def plot_metal_3d_results(
    result_3d: ImagingResult3D,
    analysis: MetalAnalysisResult,
    output_dir: str | Path,
) -> list[Path]:
    """Generate multi-view, 3D segmentation/bounding-box, and z-profile/FISTA plots for Metal 3D."""
    configure_matplotlib_chinese()
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    grid = result_3d.grid
    vol = result_3d.v_cf
    vol_db = 20.0 * np.log10(np.maximum(vol, 1e-12) / (float(np.max(vol)) + 1e-18))
    x_cm, y_cm, z_cm = grid.x_cm, grid.y_cm, grid.z_cm

    # 1. Multi-view slices (xOy MIP + slices + yOz cuts through each target)
    fig, axes = plt.subplots(2, 3, figsize=(13.6, 8.2), dpi=300, constrained_layout=True)
    leg_kw = dict(facecolor="#1a1a1a", edgecolor="#cccccc", labelcolor="white", framealpha=0.82)
    ax = axes[0, 0]
    mip_xy = np.max(vol_db, axis=2)
    ax.imshow(
        mip_xy.T, origin="lower", aspect="auto",
        extent=[x_cm[0], x_cm[-1], y_cm[0], y_cm[-1]],
        cmap="inferno", vmin=-35, vmax=0,
    )
    for t in analysis.targets:
        short_lbl = "金属柱" if "柱" in t.semantic_label else ("金属铲" if "铲" in t.semantic_label else t.semantic_label)
        ax.plot(t.centroid_x_cm, t.centroid_y_cm, "c+", markersize=13, mew=2.3)
        ax.text(t.centroid_x_cm + 3, t.centroid_y_cm + 4, short_lbl, color="cyan", fontsize=11.0, fontweight="bold")
    if analysis.background_wall is not None:
        ax.axhline(analysis.background_wall.y_at_x0_zmid_cm, color="lime", ls="--", lw=1.6, label="背景后墙")
        ax.legend(loc="upper right", fontsize=10.0, **leg_kw)
    ax.set_title("xOy 最大值投影 (MIP over z)", fontsize=12.0)
    ax.set_xlabel("x (cm)", fontsize=11.4)
    ax.set_ylabel("y (cm)", fontsize=11.4)
    ax.tick_params(labelsize=10.4)

    for idx_col, z_t in enumerate([40.0, 62.0]):
        iz = int(np.argmin(np.abs(z_cm - z_t)))
        ax = axes[0, idx_col + 1]
        ax.imshow(
            vol_db[:, :, iz].T, origin="lower", aspect="auto",
            extent=[x_cm[0], x_cm[-1], y_cm[0], y_cm[-1]],
            cmap="inferno", vmin=-35, vmax=0,
        )
        ax.set_title(f"水平切片 xOy (z = {z_cm[iz]:.1f} cm)", fontsize=12.0)
        ax.set_xlabel("x (cm)", fontsize=11.4)
        ax.set_ylabel("y (cm)", fontsize=11.4)
        ax.tick_params(labelsize=10.4)

    # Bottom row: yOz slices at target x positions + xOz foreground MIP
    for idx_t in range(min(2, len(analysis.targets))):
        t = analysis.targets[idx_t]
        ix = int(np.argmin(np.abs(x_cm - t.centroid_x_cm)))
        ax = axes[1, idx_t]
        ax.imshow(
            vol_db[ix, :, :].T, origin="lower", aspect="auto",
            extent=[y_cm[0], y_cm[-1], z_cm[0], z_cm[-1]],
            cmap="inferno", vmin=-35, vmax=0,
        )
        ax.axvline(t.centroid_y_cm, color="cyan", ls="--", lw=1.6, label=f"质心 y={t.centroid_y_cm:.1f} cm")
        short_lbl = "金属柱" if "柱" in t.semantic_label else ("金属铲" if "铲" in t.semantic_label else t.semantic_label)
        ax.set_title(f"纵剖面 yOz: {short_lbl} (x={x_cm[ix]:.1f} cm)", fontsize=12.0)
        ax.set_xlabel("y (cm)", fontsize=11.4)
        ax.set_ylabel("z (cm)", fontsize=11.4)
        ax.tick_params(labelsize=10.4)
        ax.legend(loc="upper right", fontsize=9.8, **leg_kw)

    ax = axes[1, 2]
    iy_fg = (y_cm >= 20.0) & (y_cm <= 175.0)
    mip_xz_fg = np.max(vol_db[:, iy_fg, :], axis=1)
    im = ax.imshow(
        mip_xz_fg.T, origin="lower", aspect="auto",
        extent=[x_cm[0], x_cm[-1], z_cm[0], z_cm[-1]],
        cmap="inferno", vmin=-35, vmax=0,
    )
    ax.set_title("前景正视投影 xOz (y∈[20, 175] cm)", fontsize=12.0)
    ax.set_xlabel("x (cm)", fontsize=11.4)
    ax.set_ylabel("z (cm)", fontsize=11.4)
    ax.tick_params(labelsize=10.4)
    cb = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.88, pad=0.02)
    cb.set_label("归一化三维相干幅度 (dB)", fontsize=11.4)
    cb.ax.tick_params(labelsize=10.4)
    p1 = out_path / "metal_3d_multiview.png"
    fig.savefig(p1, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    saved.append(p1)

    # 2. 3D Scatter + Bounding Boxes + Background Wall (no duplicate top title; LaTeX caption carries title)
    fig = plt.figure(figsize=(8.4, 5.8), dpi=300)
    ax3d = fig.add_subplot(111, projection="3d")
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    for i, t in enumerate(analysis.targets):
        col = colors[i % len(colors)]
        pts = np.argwhere(analysis.label_volume == t.cluster_id)
        short_cn = "金属柱" if "柱" in t.semantic_label else ("金属铲" if "铲" in t.semantic_label else t.semantic_label)
        if pts.size > 0:
            ax3d.scatter(
                x_cm[pts[:, 0]], y_cm[pts[:, 1]], z_cm[pts[:, 2]],
                c=col, s=20, alpha=0.62,
                label=f"{short_cn} CFAR({t.cfar_min_rel_db:.1f} dB): ({t.centroid_x_cm:.1f}, {t.centroid_y_cm:.1f}, {t.centroid_z_cm:.1f}) cm",
            )
        b = t.bbox_6db_cm
        xs = [b["x_min_cm"], b["x_max_cm"]]
        ys = [b["y_min_cm"], b["y_max_cm"]]
        zs = [b["z_min_cm"], b["z_max_cm"]]
        for x0 in xs:
            for y0 in ys:
                ax3d.plot([x0, x0], [y0, y0], zs, color=col, lw=1.7)
        for z0 in zs:
            ax3d.plot([xs[0], xs[1], xs[1], xs[0], xs[0]], [ys[0], ys[0], ys[1], ys[1], ys[0]], [z0]*5, color=col, lw=1.7)
    ax3d.plot([], [], [], color="black", lw=1.7, label="实线框：-6 dB 核心包围盒（含铲下砖托）")

    if analysis.background_wall is not None:
        bw = analysis.background_wall
        xg = np.linspace(x_cm[0], x_cm[-1], 10)
        zg = np.linspace(z_cm[0], z_cm[-1], 6)
        xx, zz = np.meshgrid(xg, zg)
        yy = -(bw.a * (xx / 100.0) + bw.c * (zz / 100.0) + bw.d_m) / bw.b * 100.0
        ax3d.plot_surface(xx, yy, zz, color="gray", alpha=0.22, edgecolor="gray", linewidth=0.3)

    ax3d.plot([0, 130], [0, 0], [54.5, 54.5], "k--", lw=1.7, alpha=0.65, label="阵列扫描轨迹 (y=0)")
    ax3d.set_xlim(x_cm[0], x_cm[-1])
    ax3d.set_ylim(0, y_cm[-1])
    ax3d.set_zlim(z_cm[0], z_cm[-1])
    ax3d.set_xlabel("x (cm)", fontsize=11.4, labelpad=8)
    ax3d.set_ylabel("y (cm)", fontsize=11.4, labelpad=8)
    ax3d.set_zlabel("z (cm)", fontsize=11.4, labelpad=6)
    ax3d.tick_params(labelsize=10.2)
    ax3d.view_init(elev=28, azim=-55)
    ax3d.legend(loc="upper left", fontsize=9.8, framealpha=0.92)
    p2 = out_path / "metal_3d_segmentation.png"
    fig.savefig(p2, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    saved.append(p2)

    # 3. Range-invariant PSF-normalized z-profile comparison & expanded-grid FISTA profiles for BOTH targets
    fista_keys = list(analysis.fista_comparisons.keys())[:2]
    n_panels = 1 + len(fista_keys)
    fig, axes = plt.subplots(1, n_panels, figsize=(13.4 if n_panels == 3 else 9.6, 4.6), dpi=300, constrained_layout=True)
    if not isinstance(axes, np.ndarray):
        axes = np.array([axes])
    ax_z = axes[0]
    ax_z.axvspan(0.55, 1.35, color="#C8E6C9", alpha=0.35, label="上尾带 $\\tilde{z}\\in[+0.55,+1.35]$")
    ax_z.axvspan(-1.35, -0.55, color="#FFCCBC", alpha=0.35, label="下尾带 $\\tilde{z}\\in[-1.35,-0.55]$")
    pillar_z_cap: float | None = None
    for i, t in enumerate(analysis.targets):
        ix = int(np.argmin(np.abs(x_cm - t.centroid_x_cm)))
        iy = int(np.argmin(np.abs(y_cm - t.centroid_y_cm)))
        xm = np.abs(x_cm - x_cm[ix]) <= 6.0
        ym = np.abs(y_cm - y_cm[iy]) <= 6.0
        z_prof = np.max(vol[np.ix_(xm, ym, np.arange(z_cm.size))], axis=(0, 1))
        z_prof_norm = z_prof / (float(np.max(z_prof)) + 1e-18)
        z_pk_p = float(z_cm[int(np.argmax(z_prof))])
        z_tilde = (z_cm - z_pk_p) / max(t.z_psf_cm, 1e-6)
        z_cap_t = min(1.35, float(np.max(z_tilde)), float(-np.min(z_tilde)))
        if "柱" in t.semantic_label and z_cap_t < 1.34:
            pillar_z_cap = z_cap_t
        short_lbl = "金属柱" if "柱" in t.semantic_label else "金属铲"
        ax_z.plot(
            z_tilde,
            z_prof_norm,
            "-o",
            markersize=3.8,
            lw=2.3,
            label=(
                f"{short_lbl} (RCS={t.rcs_amp_proxy:.2e}, "
                f"$S_{{ul}}$={t.z_psf_upper_lower_ratio_cf:.2f}, 分={t.pillar_continuity_score:.2f})"
            ),
        )
    if pillar_z_cap is not None:
        ax_z.axvline(pillar_z_cap, color="#1f77b4", ls="--", lw=1.4, alpha=0.85, label=f"对称截断 $\\pm z_{{\\mathrm{{cap}}}}=\\pm{pillar_z_cap:.2f}$")
        ax_z.axvline(-pillar_z_cap, color="#1f77b4", ls="--", lw=1.4, alpha=0.85)
    ax_z.axvline(0.0, color="k", ls=":", lw=1.2)
    ax_z.axhline(0.50, color="gray", ls="--", lw=1.2, label="-6 dB 阈值 (0.50)")
    ax_z.set_title("归一化无量纲高度对称剖面", fontsize=12.0)
    ax_z.set_xlabel("无量纲高度 $\\tilde{z} = (z - z_{\\mathrm{pk}}) / \\Delta z_{\\mathrm{PSF}}(y)$", fontsize=11.4)
    ax_z.set_ylabel("归一化 3D CF-BP 幅度", fontsize=11.4)
    ax_z.set_xlim(-1.8, 1.8)
    ax_z.set_ylim(0, 1.12)
    ax_z.tick_params(labelsize=10.4)
    ax_z.grid(True, alpha=0.3)
    ax_z.legend(fontsize=9.2, loc="upper right", framealpha=0.92)

    for panel_idx, key in enumerate(fista_keys, start=1):
        ax_f = axes[panel_idx]
        f_res = analysis.fista_comparisons[key]
        r_grid: VoxelGrid3D = f_res["roi_grid"]
        z_f = f_res["z_profile_fista"] / (float(np.max(f_res["z_profile_fista"])) + 1e-18)
        t_match = next((t for t in analysis.targets if t.semantic_label == key), analysis.targets[0])
        xm = np.abs(x_cm - t_match.centroid_x_cm) <= 6.0
        ym = np.abs(y_cm - t_match.centroid_y_cm) <= 2.01
        if not np.any(ym):
            ym = np.abs(y_cm - t_match.centroid_y_cm) <= 6.0
        z_bp = np.max(result_3d.v_bp_abs[np.ix_(xm, ym, np.arange(z_cm.size))], axis=(0, 1))
        z_cf = np.max(vol[np.ix_(xm, ym, np.arange(z_cm.size))], axis=(0, 1))
        cf_fwhm_slice = _compute_z_extent_fwhm(z_cm, z_cf, frac=0.50)
        ax_f.plot(z_cm, z_bp / (np.max(z_bp) + 1e-18), "--", lw=2.0, label="常规 3D BP (|Δy|≤2cm)")
        ax_f.plot(z_cm, z_cf / (np.max(z_cf) + 1e-18), "-", lw=2.2, label=f"3D CF-BP (FWHM={cf_fwhm_slice:.1f} cm)")
        ax_f.plot(r_grid.z_cm, z_f, "-s", markersize=3.8, lw=2.4, label=f"L1-FISTA (FWHM={f_res['z_fwhm_fista_cm']:.1f} cm)")
        ax_f.axhline(0.5, color="gray", ls=":", lw=1.2)
        short_k = "金属柱" if "柱" in key else "金属铲"
        sub_note = "连续柱 L1 稀疏收缩对比" if "柱" in key else "铲面压缩 + 底部砖托辨识"
        ax_f.set_title(f"高度向对比：{short_k}\n({sub_note}, |Δy|≤2 cm)", fontsize=11.8)
        ax_f.set_xlabel("高度 z (cm)", fontsize=11.4)
        ax_f.set_ylabel("归一化幅度", fontsize=11.4)
        ax_f.set_ylim(0, 1.12)
        ax_f.tick_params(labelsize=10.4)
        ax_f.grid(True, alpha=0.3)
        ax_f.legend(fontsize=9.5, loc="upper right", framealpha=0.92)

    p3 = out_path / "metal_3d_z_profiles_and_fista.png"
    fig.savefig(p3, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    saved.append(p3)

    return saved


def evaluate_metal_sensitivity_and_generalization(
    result_3d: ImagingResult3D,
    analysis: MetalAnalysisResult,
    data: np.ndarray,
    x_pos_m: np.ndarray,
    tau0_sys_s: float,
    channel_weights: np.ndarray | None,
    freq_taper: np.ndarray | None,
    seed: int = 2027,
    n_synthetic_scenes: int = 12,
) -> dict[str, Any]:
    """Run zero-training classifier robustness, CFAR/FISTA hyperparameter sensitivity, and 12 synthetic scenes."""
    from .imaging_3d import BackProjectionConfig, GainConfig, reconstruct_3d, simulate_scatterer_echoes

    grid = result_3d.grid
    vol = result_3d.v_cf
    if result_3d.gain_config.enabled:
        g_y_full = result_3d.gain_config.evaluate_numpy(grid.y_m)[None, :, None]
        vol_bp_degain = result_3d.v_bp_abs / np.maximum(g_y_full, 1e-6)
    else:
        vol_bp_degain = result_3d.v_bp_abs

    # 1. Zero-training feature consistency scan on real Pillar & Shovel targets
    pillar_t = next(t for t in analysis.targets if "柱" in t.semantic_label)
    shovel_t = next(t for t in analysis.targets if "铲" in t.semantic_label)

    def _target_profiles(t: MetalTargetCluster) -> tuple[np.ndarray, np.ndarray, float]:
        dx_g = grid.x_cm[:, None] - t.peak_x_cm
        dy_g = grid.y_cm[None, :] - t.peak_y_cm
        xy_core = (dx_g**2 + dy_g**2) <= (10.0**2)
        z_prof_cf = np.max(vol[xy_core, :], axis=0)
        z_prof_bp = np.max(vol_bp_degain[xy_core, :], axis=0)
        z_prof_cf_n = z_prof_cf / max(float(np.max(z_prof_cf)), 1e-18)
        z_prof_bp_n = z_prof_bp / max(float(np.max(z_prof_bp)), 1e-18)
        z_pk_p = float(grid.z_cm[int(np.argmax(z_prof_cf))])
        z_tilde = (grid.z_cm - z_pk_p) / max(t.z_psf_cm, 1e-6)
        return z_prof_cf_n, z_prof_bp_n, z_tilde

    p_cf_n, p_bp_n, p_zt = _target_profiles(pillar_t)
    s_cf_n, s_bp_n, s_zt = _target_profiles(shovel_t)

    def _sym_at_z0(cf_n: np.ndarray, bp_n: np.ndarray, zt: np.ndarray, z0: float) -> float:
        z_cap = min(1.35, float(np.max(zt)), float(-np.min(zt)))
        if z_cap < z0 + 0.05:
            z_cap = 1.35
        u_band = (zt >= z0) & (zt <= z_cap)
        l_band = (zt <= -z0) & (zt >= -z_cap)
        up_cf = float(np.mean(cf_n[u_band])) if np.any(u_band) else 0.0
        lo_cf = float(np.mean(cf_n[l_band])) if np.any(l_band) else 0.0
        up_bp = float(np.mean(bp_n[u_band])) if np.any(u_band) else 0.0
        lo_bp = float(np.mean(bp_n[l_band])) if np.any(l_band) else 0.0
        r_cf = up_cf / max(lo_cf, 1e-4)
        r_bp = up_bp / max(lo_bp, 1e-4)
        return float(0.60 * min(r_cf / 1.2, 1.0) + 0.40 * min(r_bp / 1.2, 1.0))

    rcs_score_p = float(0.50 + 0.50 * np.tanh(pillar_t.rcs_rel_db / 6.0))
    rcs_score_s = float(0.50 + 0.50 * np.tanh(shovel_t.rcs_rel_db / 6.0))

    w_rcs_grid = (0.0, 0.25, 0.50, 0.75, 1.0)
    z0_grid = (0.45, 0.50, 0.55, 0.60, 0.65)
    grid_rows: list[dict[str, Any]] = []
    margins: list[float] = []
    n_correct = 0
    for w_rcs in w_rcs_grid:
        for z0 in z0_grid:
            sym_p = _sym_at_z0(p_cf_n, p_bp_n, p_zt, z0)
            sym_s = _sym_at_z0(s_cf_n, s_bp_n, s_zt, z0)
            tot_p = float(w_rcs * rcs_score_p + (1.0 - w_rcs) * sym_p)
            tot_s = float(w_rcs * rcs_score_s + (1.0 - w_rcs) * sym_s)
            margin = tot_p - tot_s
            ok = bool(tot_p > tot_s)
            margins.append(margin)
            if ok:
                n_correct += 1
            grid_rows.append(
                {
                    "w_rcs": float(w_rcs),
                    "z_tilde_0": float(z0),
                    "S_sym_pillar": sym_p,
                    "S_sym_shovel": sym_s,
                    "S_total_pillar": tot_p,
                    "S_total_shovel": tot_s,
                    "margin": float(margin),
                    "correct": ok,
                }
            )

    zero_training_scan = {
        "w_rcs_grid": list(w_rcs_grid),
        "z_tilde_0_grid": list(z0_grid),
        "n_combos": len(grid_rows),
        "n_correct": int(n_correct),
        "accuracy": float(n_correct / max(len(grid_rows), 1)),
        "min_margin": float(min(margins)),
        "max_margin": float(max(margins)),
        "rcs_only_margin": float(rcs_score_p - rcs_score_s),
        "sym_only_z0_0p55_margin": float(
            next(r["margin"] for r in grid_rows if r["w_rcs"] == 0.0 and r["z_tilde_0"] == 0.55)
        ),
        "sweep_rows": grid_rows,
    }

    # 2. 3D CA-CFAR alpha sensitivity & FISTA lam_ratio sensitivity on real data
    cfar_rows: list[dict[str, Any]] = []
    base_p_xyz = np.array([pillar_t.centroid_x_cm, pillar_t.centroid_y_cm, pillar_t.centroid_z_cm])
    base_s_xyz = np.array([shovel_t.centroid_x_cm, shovel_t.centroid_y_cm, shovel_t.centroid_z_cm])
    for alpha_v in (4.5, 5.5, 6.5):
        an_a = analyze_metal_targets_3d(result_3d, cfar_alpha=alpha_v)
        by_lbl_a = {t.semantic_label: t for t in an_a.targets}
        pa = by_lbl_a.get("Metal Pillar (金属柱)")
        sa = by_lbl_a.get("Metal Shovel (金属铲)")
        p_drift = float(np.linalg.norm(np.array([pa.centroid_x_cm, pa.centroid_y_cm, pa.centroid_z_cm]) - base_p_xyz)) if pa else 999.0
        s_drift = float(np.linalg.norm(np.array([sa.centroid_x_cm, sa.centroid_y_cm, sa.centroid_z_cm]) - base_s_xyz)) if sa else 999.0
        cfar_rows.append(
            {
                "cfar_alpha": float(alpha_v),
                "n_targets": len(an_a.targets),
                "classified_ok": bool(pa is not None and sa is not None),
                "pillar_centroid_xyz_cm": [pa.centroid_x_cm, pa.centroid_y_cm, pa.centroid_z_cm] if pa else [],
                "pillar_drift_cm": p_drift,
                "pillar_z_fwhm_cm": float(pa.z_fwhm_cm) if pa else 0.0,
                "shovel_centroid_xyz_cm": [sa.centroid_x_cm, sa.centroid_y_cm, sa.centroid_z_cm] if sa else [],
                "shovel_drift_cm": s_drift,
                "shovel_z_fwhm_cm": float(sa.z_fwhm_cm) if sa else 0.0,
            }
        )

    fista_rows: list[dict[str, Any]] = []
    base_fista_pk: dict[str, np.ndarray] = {}
    for lam_v in (0.05, 0.08, 0.12):
        entry_f: dict[str, Any] = {"lam_ratio": float(lam_v)}
        for key_lbl, tgt in (("pillar", pillar_t), ("shovel", shovel_t)):
            fr = sparse_fista_refine_roi(
                data,
                x_pos_m,
                center_xy_cm=(tgt.centroid_x_cm, tgt.centroid_y_cm),
                tau0_sys_s=tau0_sys_s,
                channel_weights=channel_weights,
                freq_taper=freq_taper,
                roi_half_xy_cm=(6.0, 8.0),
                z_bounds_cm=(20.5, 80.5),
                step_cm=(2.0, 2.0, 2.0),
                lam_ratio=lam_v,
            )
            pk = np.array(fr["peak_xyz_cm"], dtype=np.float64)
            if lam_v == 0.08:
                base_fista_pk[key_lbl] = pk
            entry_f[f"{key_lbl}_peak_xyz_cm"] = pk.tolist()
            entry_f[f"{key_lbl}_z_fwhm_fista_cm"] = float(fr["z_fwhm_fista_cm"])
            entry_f[f"{key_lbl}_y_err_to_centroid_cm"] = float(abs(pk[1] - tgt.centroid_y_cm))
        fista_rows.append(entry_f)

    for entry_f in fista_rows:
        for key_lbl in ("pillar", "shovel"):
            pk = np.array(entry_f[f"{key_lbl}_peak_xyz_cm"], dtype=np.float64)
            entry_f[f"{key_lbl}_peak_drift_from_0p08_cm"] = float(np.linalg.norm(pk - base_fista_pk[key_lbl]))

    # 2b. Free-space gain (gamma, r_max_m) perturbation sensitivity on real 3D metal data
    gain_sens_rows: list[dict[str, Any]] = []
    bp_real_cfg = BackProjectionConfig(upsample=8, interp="cubic", phase_mode="2nd_nyq", cf_eta=0.8, device="auto")
    for gamma_v, rmax_v in ((1.00, 2.45), (1.50, 2.20), (1.50, 2.45), (1.50, 2.80), (2.00, 2.45)):
        if abs(gamma_v - 1.50) < 1e-9 and abs(rmax_v - 2.45) < 1e-9:
            an_g = analysis
        else:
            g_cfg = GainConfig(r0_m=0.50, gamma=gamma_v, beta=0.0, r_cut_m=0.80, r_max_m=rmax_v, p=6.0)
            res_g = reconstruct_3d(
                data,
                x_pos_m,
                grid=result_3d.grid,
                tau0_sys_s=tau0_sys_s,
                channel_weights=channel_weights,
                gain_config=g_cfg,
                bp_config=bp_real_cfg,
            )
            an_g = analyze_metal_targets_3d(res_g)
        by_lbl_g = {t.semantic_label: t for t in an_g.targets}
        pg = by_lbl_g.get("Metal Pillar (金属柱)")
        sg = by_lbl_g.get("Metal Shovel (金属铲)")
        p_drift_g = float(np.linalg.norm(np.array([pg.centroid_x_cm, pg.centroid_y_cm, pg.centroid_z_cm]) - base_p_xyz)) if pg else 999.0
        s_drift_g = float(np.linalg.norm(np.array([sg.centroid_x_cm, sg.centroid_y_cm, sg.centroid_z_cm]) - base_s_xyz)) if sg else 999.0
        gain_sens_rows.append(
            {
                "gamma": float(gamma_v),
                "r_max_m": float(rmax_v),
                "classified_ok": bool(pg is not None and sg is not None and pg.pillar_continuity_score > sg.pillar_continuity_score),
                "pillar_centroid_xyz_cm": [pg.centroid_x_cm, pg.centroid_y_cm, pg.centroid_z_cm] if pg else [],
                "pillar_drift_cm": p_drift_g,
                "shovel_centroid_xyz_cm": [sg.centroid_x_cm, sg.centroid_y_cm, sg.centroid_z_cm] if sg else [],
                "shovel_drift_cm": s_drift_g,
                "rcs_ratio": float(pg.rcs_amp_proxy / max(sg.rcs_amp_proxy, 1e-30)) if (pg and sg) else 0.0,
                "score_margin": float(pg.pillar_continuity_score - sg.pillar_continuity_score) if (pg and sg) else -999.0,
                "bg_wall_tilt_deg": float(an_g.background_wall.tilt_from_vertical_deg) if an_g.background_wall else 999.0,
            }
        )

    # 3. 12-scene randomized synthetic generalization test (near-pillar/far-shovel, far-pillar/near-shovel, close pairs)
    rng = np.random.default_rng(seed)
    x_pos_syn = np.linspace(0.0, 1.30, 14)
    tau0_syn = 3.0e-9
    grid_syn = make_voxel_grid((0.0, 130.0), (0.0, 250.0), (20.5, 80.5), step_cm=(2.0, 2.0, 2.5))
    gain_syn = GainConfig(r0_m=0.50, gamma=1.50, beta=0.0, r_cut_m=0.80, r_max_m=2.45, p=6.0)
    bp_syn = BackProjectionConfig(upsample=8, interp="cubic", phase_mode="2nd_nyq", cf_eta=0.8, device="auto")

    xw = np.linspace(0.0, 1.30, 15)
    zw = np.linspace(0.25, 0.75, 6)
    pts_wall = np.array([[x, 2.05, z] for x in xw for z in zw], dtype=np.float64)
    amps_wall = np.full(pts_wall.shape[0], 0.25, dtype=np.complex128)
    zs_p = np.linspace(0.22, 0.78, 13)
    zs_s = np.linspace(0.42, 0.56, 4)

    syn_cases: list[dict[str, Any]] = []
    n_cls_ok = 0
    err_pillar_xy: list[float] = []
    err_shovel_xyz: list[float] = []
    err_all_xy: list[float] = []

    for s_idx in range(n_synthetic_scenes):
        regime = s_idx % 3  # 0: far-pillar/near-shovel, 1: near-pillar/far-shovel, 2: close-range
        if regime == 0:
            yp_cm = float(rng.uniform(120.0, 153.0))
            ys_cm = float(rng.uniform(72.0, 102.0))
            regime_name = "far_pillar_near_shovel"
        elif regime == 1:
            yp_cm = float(rng.uniform(72.0, 102.0))
            ys_cm = float(rng.uniform(120.0, 153.0))
            regime_name = "near_pillar_far_shovel"
        else:
            y_mid = float(rng.uniform(85.0, 138.0))
            delta_y = float(rng.uniform(7.0, 16.0)) * (1.0 if (s_idx % 2 == 0) else -1.0)
            yp_cm = float(np.clip(y_mid + 0.5 * delta_y, 70.0, 155.0))
            ys_cm = float(np.clip(y_mid - 0.5 * delta_y, 70.0, 155.0))
            regime_name = "close_range"

        xp_cm = float(rng.uniform(22.0, 52.0)) if (s_idx % 2 == 0) else float(rng.uniform(78.0, 108.0))
        xs_cm = float(rng.uniform(78.0, 108.0)) if (s_idx % 2 == 0) else float(rng.uniform(22.0, 52.0))
        zc_s_cm = float(rng.uniform(44.0, 54.0))
        zs_s_cur = np.linspace((zc_s_cm - 7.0) / 100.0, (zc_s_cm + 7.0) / 100.0, 4)

        pts_p = np.array([[xp_cm / 100.0, yp_cm / 100.0, z] for z in zs_p], dtype=np.float64)
        pts_s = np.array([[xs_cm / 100.0, ys_cm / 100.0, z] for z in zs_s_cur], dtype=np.float64)
        amps_p = np.full(pts_p.shape[0], 1.2, dtype=np.complex128)
        amps_s = np.full(pts_s.shape[0], 0.9, dtype=np.complex128)

        pts_all = np.vstack([pts_p, pts_s, pts_wall])
        amps_all = np.concatenate([amps_p, amps_s, amps_wall])
        specs = simulate_scatterer_echoes(pts_all, amps_all, x_pos_syn, tau0_sys_s=tau0_syn, atten_mode="point")
        sig_rms = float(np.sqrt(np.mean(np.abs(specs) ** 2)))
        noise_std = 0.04 * sig_rms
        noise = (rng.normal(0.0, noise_std / np.sqrt(2.0), size=specs.shape)
                 + 1j * rng.normal(0.0, noise_std / np.sqrt(2.0), size=specs.shape))
        specs_noisy = specs + noise

        res_syn = reconstruct_3d(specs_noisy, x_pos_syn, grid_syn, tau0_sys_s=tau0_syn, gain_config=gain_syn, bp_config=bp_syn)
        an_syn = analyze_metal_targets_3d(res_syn, fg_y_bounds_cm=(20.0, 175.0))

        by_lbl_syn = {t.semantic_label: t for t in an_syn.targets}
        p_est = by_lbl_syn.get("Metal Pillar (金属柱)")
        s_est = by_lbl_syn.get("Metal Shovel (金属铲)")
        cls_ok = False
        ep_xy = 999.0
        es_xyz = 999.0
        es_xy = 999.0
        if p_est is not None and s_est is not None:
            ep_xy = float(np.hypot(p_est.centroid_x_cm - xp_cm, p_est.centroid_y_cm - yp_cm))
            es_xy = float(np.hypot(s_est.centroid_x_cm - xs_cm, s_est.centroid_y_cm - ys_cm))
            es_xyz = float(
                np.linalg.norm(
                    [s_est.centroid_x_cm - xs_cm, s_est.centroid_y_cm - ys_cm, s_est.centroid_z_cm - zc_s_cm]
                )
            )
            cls_ok = (ep_xy < 8.0) and (es_xy < 8.0)
            if cls_ok:
                n_cls_ok += 1
            err_pillar_xy.append(ep_xy)
            err_shovel_xyz.append(es_xyz)
            err_all_xy.extend([ep_xy, es_xy])

        syn_cases.append(
            {
                "scene_idx": s_idx,
                "regime": regime_name,
                "true_pillar_xy_cm": [xp_cm, yp_cm],
                "true_shovel_xyz_cm": [xs_cm, ys_cm, zc_s_cm],
                "est_pillar_xy_cm": [p_est.centroid_x_cm, p_est.centroid_y_cm] if p_est else [],
                "est_shovel_xyz_cm": [s_est.centroid_x_cm, s_est.centroid_y_cm, s_est.centroid_z_cm] if s_est else [],
                "pillar_xy_err_cm": ep_xy,
                "shovel_xyz_err_cm": es_xyz,
                "classified_ok": cls_ok,
            }
        )

    return {
        "zero_training_feature_consistency": zero_training_scan,
        "cfar_alpha_sensitivity": {
            "rows": cfar_rows,
            "max_pillar_drift_cm": float(max(r["pillar_drift_cm"] for r in cfar_rows)),
            "max_shovel_drift_cm": float(max(r["shovel_drift_cm"] for r in cfar_rows)),
            "pillar_z_fwhm_range_cm": [
                float(min(r["pillar_z_fwhm_cm"] for r in cfar_rows)),
                float(max(r["pillar_z_fwhm_cm"] for r in cfar_rows)),
            ],
            "shovel_z_fwhm_range_cm": [
                float(min(r["shovel_z_fwhm_cm"] for r in cfar_rows)),
                float(max(r["shovel_z_fwhm_cm"] for r in cfar_rows)),
            ],
        },
        "fista_lambda_sensitivity": {
            "rows": fista_rows,
            "max_pillar_peak_drift_cm": float(max(r["pillar_peak_drift_from_0p08_cm"] for r in fista_rows)),
            "max_shovel_peak_drift_cm": float(max(r["shovel_peak_drift_from_0p08_cm"] for r in fista_rows)),
            "pillar_z_fwhm_range_cm": [
                float(min(r["pillar_z_fwhm_fista_cm"] for r in fista_rows)),
                float(max(r["pillar_z_fwhm_fista_cm"] for r in fista_rows)),
            ],
            "shovel_z_fwhm_range_cm": [
                float(min(r["shovel_z_fwhm_fista_cm"] for r in fista_rows)),
                float(max(r["shovel_z_fwhm_fista_cm"] for r in fista_rows)),
            ],
        },
        "metal_gain_sensitivity": {
            "rows": gain_sens_rows,
            "all_classified_ok": bool(all(r["classified_ok"] for r in gain_sens_rows)),
            "max_pillar_drift_cm": float(max(r["pillar_drift_cm"] for r in gain_sens_rows)),
            "max_shovel_drift_cm": float(max(r["shovel_drift_cm"] for r in gain_sens_rows)),
            "min_score_margin": float(min(r["score_margin"] for r in gain_sens_rows)),
            "max_bg_wall_tilt_deg": float(max(r["bg_wall_tilt_deg"] for r in gain_sens_rows)),
        },
        "synthetic_12scene_generalization": {
            "n_scenes": int(n_synthetic_scenes),
            "n_classified_correct": int(n_cls_ok),
            "classification_accuracy": float(n_cls_ok / max(n_synthetic_scenes, 1)),
            "pillar_xy_rmse_cm": float(np.sqrt(np.mean(np.square(err_pillar_xy)))) if err_pillar_xy else 999.0,
            "shovel_xyz_rmse_cm": float(np.sqrt(np.mean(np.square(err_shovel_xyz)))) if err_shovel_xyz else 999.0,
            "overall_xy_rmse_cm": float(np.sqrt(np.mean(np.square(err_all_xy)))) if err_all_xy else 999.0,
            "scenes": syn_cases,
        },
    }
