"""GPU-accelerated 3D 2nd-Nyquist coherent back-projection and coherence factor engine."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import matplotlib
import numpy as np
import torch

from common import (
    BAND_WORK,
    BW,
    C_LIGHT,
    FS,
    NP,
    N_RX_CHANNELS,
    band_mask,
    delay_2nd_nyquist,
    get_lfm_reference_pos_spec,
    get_pos_freqs,
    get_row_rx_indices,
    get_tx_rx_positions_m,
    matched_filter_analytic,
    rfft_pos_freq,
)


def configure_matplotlib_chinese() -> None:
    """Configure clean Chinese font rendering with minus-sign fix on Windows/Linux."""
    matplotlib.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans SC",
        "DejaVu Sans",
    ]
    matplotlib.rcParams["axes.unicode_minus"] = False
    matplotlib.rcParams["savefig.dpi"] = 300


@dataclass(frozen=True)
class TheoreticalResolution:
    """Theoretical 3D spatial resolution bounds for SIMO 2nd-Nyquist GPR imaging."""

    fc_rf_hz: float
    lambda_c_m: float
    bandwidth_hz: float
    y_ref_m: float
    aperture_x_m: float
    aperture_z_m: float
    delta_y_m: float
    delta_y_hamming_m: float
    delta_x_m: float
    delta_z_m: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def compute_theoretical_resolution(
    y_ref_m: float = 1.50,
    aperture_x_m: float = 1.60,
    aperture_z_m: float = 0.49,
    bandwidth_hz: float = BW,
    fc_rf_hz: float = 3.0e9,
) -> TheoreticalResolution:
    """Compute theoretical range (y), azimuth (x), and elevation (z) resolution bounds.

    - Range (y): `Delta_y = c / (2 * B)` (~10.71 cm for B=1.4 GHz; ~14.3 cm with Hamming taper).
    - Azimuth (x): two-way synthetic aperture `Delta_x = lambda_c * y / (2 * L_x)`.
    - Elevation (z): one-way physical vertical Rx diversity (fixed Tx height) `Delta_z = lambda_c * y / L_z`.
    """
    lambda_c = C_LIGHT / fc_rf_hz
    delta_y = C_LIGHT / (2.0 * bandwidth_hz)
    delta_y_hamming = 1.33 * delta_y
    delta_x = (lambda_c * y_ref_m) / (2.0 * aperture_x_m)
    delta_z = (lambda_c * y_ref_m) / aperture_z_m
    return TheoreticalResolution(
        fc_rf_hz=fc_rf_hz,
        lambda_c_m=lambda_c,
        bandwidth_hz=bandwidth_hz,
        y_ref_m=y_ref_m,
        aperture_x_m=aperture_x_m,
        aperture_z_m=aperture_z_m,
        delta_y_m=delta_y,
        delta_y_hamming_m=delta_y_hamming,
        delta_x_m=delta_x,
        delta_z_m=delta_z,
    )


@dataclass(frozen=True)
class VoxelGrid3D:
    """Regular 3D Cartesian voxel grid with coordinates stored in meters."""

    x_m: np.ndarray  # (Nx,)
    y_m: np.ndarray  # (Ny,)
    z_m: np.ndarray  # (Nz,)

    @property
    def shape(self) -> tuple[int, int, int]:
        return (int(self.x_m.size), int(self.y_m.size), int(self.z_m.size))

    @property
    def n_voxels(self) -> int:
        nx, ny, nz = self.shape
        return nx * ny * nz

    @property
    def dx_m(self) -> float:
        return float(self.x_m[1] - self.x_m[0]) if self.x_m.size > 1 else 0.0

    @property
    def dy_m(self) -> float:
        return float(self.y_m[1] - self.y_m[0]) if self.y_m.size > 1 else 0.0

    @property
    def dz_m(self) -> float:
        return float(self.z_m[1] - self.z_m[0]) if self.z_m.size > 1 else 0.0

    @property
    def x_cm(self) -> np.ndarray:
        return self.x_m * 100.0

    @property
    def y_cm(self) -> np.ndarray:
        return self.y_m * 100.0

    @property
    def z_cm(self) -> np.ndarray:
        return self.z_m * 100.0

    def voxels_xyz_m(self) -> np.ndarray:
        """Return flattened `(N_vox, 3)` float64 voxel coordinates in meters (x, y, z order)."""
        xx, yy, zz = np.meshgrid(self.x_m, self.y_m, self.z_m, indexing="ij")
        return np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()]).astype(np.float64)


def make_voxel_grid(
    x_bounds_cm: tuple[float, float],
    y_bounds_cm: tuple[float, float],
    z_bounds_cm: tuple[float, float],
    step_cm: tuple[float, float, float] = (2.0, 2.0, 2.0),
) -> VoxelGrid3D:
    """Create a 3D Cartesian `VoxelGrid3D` given `[min, max]` bounds and step sizes in cm."""
    def _axis_m(bounds: tuple[float, float], step: float) -> np.ndarray:
        lo, hi = float(bounds[0]), float(bounds[1])
        if step <= 0:
            return np.array([lo / 100.0], dtype=np.float64)
        n_steps = int(round((hi - lo) / step))
        vals_cm = np.linspace(lo, lo + n_steps * step, n_steps + 1, dtype=np.float64)
        return vals_cm / 100.0

    return VoxelGrid3D(
        x_m=_axis_m(x_bounds_cm, step_cm[0]),
        y_m=_axis_m(y_bounds_cm, step_cm[1]),
        z_m=_axis_m(z_bounds_cm, step_cm[2]),
    )


@dataclass(frozen=True)
class GainConfig:
    """Three-component physics-driven range/attenuation gain function `G(r)`."""

    r0_m: float = 0.50
    gamma: float = 1.30
    beta: float = 1.50
    r_cut_m: float = 0.75
    r_max_m: float = 2.45
    p: float = 6.0
    enabled: bool = True

    def evaluate_numpy(self, r_m: np.ndarray | float) -> np.ndarray:
        """Evaluate `G(r) = (r/r0)^gamma * exp(beta*max(0, r-r_cut)) / (1 + (r/r_max)^p)`."""
        r = np.maximum(np.asarray(r_m, dtype=np.float64), 1e-3)
        if not self.enabled:
            return np.ones_like(r, dtype=np.float64)
        geom = (r / max(self.r0_m, 1e-3)) ** self.gamma
        atten = np.exp(self.beta * np.maximum(0.0, r - self.r_cut_m))
        taper = 1.0 / (1.0 + (r / max(self.r_max_m, 1e-3)) ** self.p)
        return geom * atten * taper

    def evaluate_torch(self, r_m: torch.Tensor) -> torch.Tensor:
        """Evaluate `G(r)` directly on a PyTorch tensor."""
        if not self.enabled:
            return torch.ones_like(r_m)
        r = torch.clamp(r_m, min=1e-3)
        geom = torch.pow(r / max(self.r0_m, 1e-3), self.gamma)
        atten = torch.exp(self.beta * torch.clamp(r - self.r_cut_m, min=0.0))
        taper = 1.0 / (1.0 + torch.pow(r / max(self.r_max_m, 1e-3), self.p))
        return geom * atten * taper

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GainConfig:
        """Parse gain parameters from dict or JSON exported by Problem 2."""
        # Support nested {"recommended": {...}} or flat dict with _m or cm variants
        src = data.get("recommended", data.get("params", data))

        def _get_m(keys_m: Sequence[str], keys_cm: Sequence[str], default: float) -> float:
            for k in keys_m:
                if k in src and src[k] is not None:
                    return float(src[k])
            for k in keys_cm:
                if k in src and src[k] is not None:
                    return float(src[k]) / 100.0
            return default

        beta_val = src.get("beta", src.get("beta_per_m", None))
        if beta_val is None and "beta_per_cm" in src:
            beta_val = float(src["beta_per_cm"]) * 100.0

        return cls(
            r0_m=_get_m(("r0_m", "r0"), ("r0_cm",), 0.50),
            gamma=float(src.get("gamma", 1.30)),
            beta=float(1.50 if beta_val is None else beta_val),
            r_cut_m=_get_m(("r_cut_m", "r_cut"), ("r_cut_cm",), 0.75),
            r_max_m=_get_m(("r_max_m", "r_max"), ("r_max_cm",), 2.45),
            p=float(src.get("p", 6.0)),
            enabled=bool(src.get("enabled", True)),
        )

    @classmethod
    def from_json(cls, json_path: str | Path) -> GainConfig:
        """Load `GainConfig` from a JSON file (e.g., `problem2/outputs/gain_params.json`)."""
        with open(json_path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BackProjectionConfig:
    """Configuration for 3D 2nd-Nyquist coherent back-projection and weighted Cauchy-Schwarz CF."""

    upsample: int = 8
    interp: str = "cubic"  # "cubic" or "linear"
    phase_mode: str = "2nd_nyq"  # "2nd_nyq" or "1st_nyq" (ablation)
    cf_eta: float = 0.75
    theta_taper_deg: float = 50.0
    theta_max_deg: float = 65.0
    beam_cos_power: float = 0.5
    min_active_frac: float = 0.05
    band: tuple[float, float] = BAND_WORK
    voxel_chunk: int = 16384
    trace_chunk: int = 512
    device: str = "auto"


@dataclass
class ImagingResult3D:
    """Output volume and diagnostics from 3D back-projection imaging."""

    grid: VoxelGrid3D
    v_bp_complex: np.ndarray  # (Nx, Ny, Nz) complex64
    v_bp_abs: np.ndarray  # (Nx, Ny, Nz) float32
    cf: np.ndarray  # (Nx, Ny, Nz) float32
    v_cf: np.ndarray  # (Nx, Ny, Nz) float32
    active_count: np.ndarray  # (Nx, Ny, Nz) int32
    elapsed_s: float
    device_used: str
    n_traces: int
    config: BackProjectionConfig
    gain_config: GainConfig
    meta: dict[str, Any] = field(default_factory=dict)


def _resolve_device(device_pref: str) -> torch.device:
    pref = device_pref.strip().lower()
    if pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if pref == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(pref)


def compute_matched_filter_batch(
    signals_or_specs: np.ndarray,
    upsample: int = 8,
    band: tuple[float, float] = BAND_WORK,
    is_spectrum: bool | None = None,
) -> np.ndarray:
    """Compute analytic matched-filter outputs for `(..., NP)` time or `(..., NP//2+1)` spectra.

    Returns complex64 array of shape `(..., NP * upsample)` matching `common.matched_filter_analytic`.
    """
    arr = np.asarray(signals_or_specs)
    if is_spectrum is None:
        is_spectrum = arr.shape[-1] == (NP // 2 + 1) and np.iscomplexobj(arr)

    freqs = get_pos_freqs()
    if is_spectrum:
        spec_pos = arr
    else:
        if arr.shape[-1] != NP:
            raise ValueError(f"Expected time length {NP} or spec length {NP//2+1}, got {arr.shape[-1]}")
        spec_pos = rfft_pos_freq(arr, axis=-1)

    mf = matched_filter_analytic(spec_pos, freqs=freqs, band=band, upsample=upsample)
    return mf.astype(np.complex64, copy=False)


def assemble_array_positions(
    x_positions_m: np.ndarray,
    channel_indices: Sequence[int] | np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Assemble flattened Tx `(J*C, 3)` and Rx `(J*C, 3)` coordinates for `J` survey stations."""
    x_pos = np.asarray(x_positions_m, dtype=np.float64)
    if channel_indices is None:
        ch_idx = np.arange(N_RX_CHANNELS, dtype=np.int64)
    else:
        ch_idx = np.asarray(channel_indices, dtype=np.int64)

    tx_list = []
    rx_list = []
    for x_j in x_pos:
        tx_j, rx_j, _ = get_tx_rx_positions_m(float(x_j))
        rx_sel = rx_j[ch_idx]
        tx_rep = np.broadcast_to(tx_j[None, :], (rx_sel.shape[0], 3)).copy()
        tx_list.append(tx_rep)
        rx_list.append(rx_sel)

    return np.concatenate(tx_list, axis=0), np.concatenate(rx_list, axis=0)


def _eval_interp_torch(
    mf_chunk: torch.Tensor,
    idx: torch.Tensor,
    method: str,
) -> torch.Tensor:
    """Evaluate periodic linear or 4-tap cubic Lagrange interpolation on `mf_chunk (Tc, N_up)`."""
    tc, n_up = mf_chunk.shape
    i0 = torch.floor(idx).to(torch.int64)
    f = (idx - i0.to(idx.dtype)).to(torch.float32)
    row_idx = torch.arange(tc, device=mf_chunk.device, dtype=torch.int64)[:, None]

    if method == "linear":
        i1 = (i0 + 1) % n_up
        v0 = mf_chunk[row_idx, i0 % n_up]
        v1 = mf_chunk[row_idx, i1]
        return (1.0 - f) * v0 + f * v1

    if method == "cubic":
        vm1 = mf_chunk[row_idx, (i0 - 1) % n_up]
        v0 = mf_chunk[row_idx, i0 % n_up]
        v1 = mf_chunk[row_idx, (i0 + 1) % n_up]
        v2 = mf_chunk[row_idx, (i0 + 2) % n_up]
        wm1 = -f * (f - 1.0) * (f - 2.0) / 6.0
        w0 = (f + 1.0) * (f - 1.0) * (f - 2.0) / 2.0
        w1 = -(f + 1.0) * f * (f - 2.0) / 2.0
        w2 = (f + 1.0) * f * (f - 1.0) / 6.0
        return wm1 * vm1 + w0 * v0 + w1 * v1 + w2 * v2

    raise ValueError(f"Unsupported interp={method!r}; expected 'cubic' or 'linear'")


def _compute_beam_weight_torch(
    dy: torch.Tensor,
    r_tx: torch.Tensor,
    r_rx: torch.Tensor,
    cos_max: float,
    cos_taper: float,
    cos_power: float,
) -> torch.Tensor:
    """Compute smooth Vivaldi angular beam weighting `w_ang` in [0, 1] for `y > 0`."""
    cos_tx = dy / torch.clamp(r_tx, min=1e-6)
    cos_rx = dy / torch.clamp(r_rx, min=1e-6)
    cos_eff = torch.minimum(cos_tx, cos_rx)

    valid = (dy > 1e-3) & (cos_eff >= cos_max)
    if cos_taper > cos_max + 1e-6:
        t = torch.clamp((cos_eff - cos_max) / (cos_taper - cos_max), min=0.0, max=1.0)
        taper = 0.5 * (1.0 - torch.cos(np.pi * t))
    else:
        taper = valid.to(torch.float32)

    if cos_power > 0.0:
        dir_gain = torch.pow(torch.clamp(cos_tx * cos_rx, min=0.0), 0.5 * cos_power)
    else:
        dir_gain = 1.0

    return torch.where(valid, taper * dir_gain, torch.zeros_like(taper))


def reconstruct_3d(
    signals_or_specs: np.ndarray,
    x_positions_m: np.ndarray,
    grid: VoxelGrid3D,
    tau0_sys_s: float = 0.0,
    channel_weights: np.ndarray | None = None,
    channel_indices: Sequence[int] | np.ndarray | None = None,
    gain_config: GainConfig | None = None,
    bp_config: BackProjectionConfig | None = None,
    is_spectrum: bool | None = None,
) -> ImagingResult3D:
    """Reconstruct a 3D volume using GPU-accelerated 2nd-Nyquist coherent BP + 3D CF.

    Parameters
    ----------
    signals_or_specs : array of shape `(J, C, NP)` or `(J, C, NP//2+1)` or `(J*C, ...)`
        Calibrated, direct-wave-suppressed radar traces (default `C=63`).
    x_positions_m : array of shape `(J,)`
        World x-coordinates of the Tx element at each survey station (m).
    grid : VoxelGrid3D
        3D voxel grid specification.
    tau0_sys_s : float
        Calibrated system absolute zero time offset (seconds).
    channel_weights : optional `(C,)` array
        Per-channel SNR/quality weights (normalized internally to unit mean if provided).
    channel_indices : optional sequence of canonical `ch_id` (`0..62`)
        Subset of channels corresponding to axis 1 of `signals_or_specs` (default: all 63).
    gain_config : optional GainConfig
        Range/attenuation compensation parameters (default `GainConfig(enabled=False)` if None).
    bp_config : optional BackProjectionConfig
        Back-projection, interpolation, beam weighting, and chunking settings.
    """
    t_start = time.perf_counter()
    if gain_config is None:
        gain_config = GainConfig(enabled=False)
    if bp_config is None:
        bp_config = BackProjectionConfig()

    x_pos = np.asarray(x_positions_m, dtype=np.float64)
    n_stations = x_pos.shape[0]
    arr = np.asarray(signals_or_specs)
    if arr.ndim == 2:
        # Already flattened (M, L)
        n_total = arr.shape[0]
        if n_total % n_stations != 0:
            raise ValueError(f"Flattened traces {n_total} not divisible by J={n_stations}")
        n_ch = n_total // n_stations
        arr = arr.reshape(n_stations, n_ch, arr.shape[1])
    elif arr.ndim == 3:
        if arr.shape[0] != n_stations:
            raise ValueError(f"Expected J={n_stations} stations, got {arr.shape[0]}")
        n_ch = arr.shape[1]
    else:
        raise ValueError(f"Expected 2D or 3D array, got shape {arr.shape}")

    if channel_indices is None:
        if n_ch != N_RX_CHANNELS:
            raise ValueError(
                f"Expected {N_RX_CHANNELS} channels when channel_indices is None, got {n_ch}"
            )
        ch_idx = np.arange(N_RX_CHANNELS, dtype=np.int64)
    else:
        ch_idx = np.asarray(channel_indices, dtype=np.int64)
        if ch_idx.shape[0] != n_ch:
            raise ValueError(f"len(channel_indices)={ch_idx.shape[0]} != n_ch={n_ch}")

    if channel_weights is None:
        w_ch = np.ones(n_ch, dtype=np.float32)
    else:
        w_ch = np.asarray(channel_weights, dtype=np.float32)
        if w_ch.shape[0] == N_RX_CHANNELS and n_ch != N_RX_CHANNELS:
            w_ch = w_ch[ch_idx]
        mean_w = float(np.mean(w_ch))
        if mean_w > 0:
            w_ch = w_ch / mean_w

    w_traces_np = np.tile(w_ch, n_stations).astype(np.float32)  # (M,)
    tx_all_np, rx_all_np = assemble_array_positions(x_pos, channel_indices=ch_idx)  # (M, 3)
    m_traces = tx_all_np.shape[0]

    mf_flat = compute_matched_filter_batch(
        arr.reshape(m_traces, arr.shape[-1]),
        upsample=bp_config.upsample,
        band=bp_config.band,
        is_spectrum=is_spectrum,
    )  # (M, N_up) complex64
    n_up = mf_flat.shape[1]

    device = _resolve_device(bp_config.device)
    vox_np = grid.voxels_xyz_m()  # (N_vox, 3) float64
    n_vox = vox_np.shape[0]

    # Allocate accumulators on device (float64 eliminates catastrophic cancellation & keeps exact GPU/CPU parity)
    sum_real = torch.zeros(n_vox, dtype=torch.float64, device=device)
    sum_imag = torch.zeros(n_vox, dtype=torch.float64, device=device)
    sum_w = torch.zeros(n_vox, dtype=torch.float64, device=device)
    sum_w_abs2 = torch.zeros(n_vox, dtype=torch.float64, device=device)
    active_cnt = torch.zeros(n_vox, dtype=torch.float32, device=device)

    vox_t = torch.from_numpy(vox_np).to(device=device, dtype=torch.float64)
    tx_t = torch.from_numpy(tx_all_np).to(device=device, dtype=torch.float64)
    rx_t = torch.from_numpy(rx_all_np).to(device=device, dtype=torch.float64)
    w_tr_t = torch.from_numpy(w_traces_np).to(device=device, dtype=torch.float32)

    # Check if full mf_flat fits comfortably in memory (< 1.5 GB), otherwise keep on CPU and move trace chunks
    mf_bytes = mf_flat.nbytes
    mf_on_device = device.type == "cpu" or mf_bytes <= 1_500_000_000
    mf_tensor = torch.from_numpy(mf_flat).to(device=device) if mf_on_device else torch.from_numpy(mf_flat)

    cos_max = float(np.cos(np.deg2rad(bp_config.theta_max_deg)))
    cos_taper = float(np.cos(np.deg2rad(bp_config.theta_taper_deg)))
    fs_up = float(FS * bp_config.upsample)
    use_2nd_nyq = bp_config.phase_mode.strip().lower() == "2nd_nyq"
    if bp_config.phase_mode.strip().lower() not in ("2nd_nyq", "1st_nyq"):
        raise ValueError(f"Invalid phase_mode={bp_config.phase_mode!r}")

    vc = max(256, int(bp_config.voxel_chunk))
    tc = max(32, int(bp_config.trace_chunk))

    with torch.no_grad():
        for t0 in range(0, m_traces, tc):
            t1 = min(m_traces, t0 + tc)
            tx_c = tx_t[t0:t1]  # (Tc, 3)
            rx_c = rx_t[t0:t1]  # (Tc, 3)
            w_c = w_tr_t[t0:t1][:, None]  # (Tc, 1)
            mf_c = mf_tensor[t0:t1] if mf_on_device else mf_tensor[t0:t1].to(device)

            for v0 in range(0, n_vox, vc):
                v1 = min(n_vox, v0 + vc)
                v_c = vox_t[v0:v1]  # (Vc, 3)

                d_tx = v_c[None, :, :] - tx_c[:, None, :]  # (Tc, Vc, 3)
                d_rx = v_c[None, :, :] - rx_c[:, None, :]  # (Tc, Vc, 3)
                r_tx = torch.linalg.norm(d_tx, dim=-1)  # (Tc, Vc) float64
                r_rx = torch.linalg.norm(d_rx, dim=-1)  # (Tc, Vc) float64
                r_tot = r_tx + r_rx  # (Tc, Vc) float64

                tau = tau0_sys_s + r_tot / C_LIGHT  # (Tc, Vc) float64
                idx = torch.remainder(tau * fs_up, float(n_up))
                mf_val = _eval_interp_torch(mf_c, idx, bp_config.interp)  # (Tc, Vc) complex64

                if use_2nd_nyq:
                    # Compute fractional RF cycles in float64 to avoid precision loss at large tau
                    frac_cycles = tau * FS - torch.floor(tau * FS)
                    phase = (-2.0 * np.pi * frac_cycles).to(torch.float32)
                    demod = torch.complex(torch.cos(phase), torch.sin(phase))
                    mf_val = mf_val * demod

                dy = d_tx[:, :, 1].to(torch.float32)  # Both Tx & Rx lie at y=0
                w_ang = _compute_beam_weight_torch(
                    dy=dy,
                    r_tx=r_tx.to(torch.float32),
                    r_rx=r_rx.to(torch.float32),
                    cos_max=cos_max,
                    cos_taper=cos_taper,
                    cos_power=bp_config.beam_cos_power,
                )
                g_val = gain_config.evaluate_torch((0.5 * r_tot).to(torch.float32))
                w_ap = w_ang * w_c  # aperture + channel weight (excluding range gain g_val)
                z_sig = mf_val * g_val  # range-compensated analytic sample
                u = z_sig * w_ap  # weighted coherent contribution

                w_ap_64 = w_ap.to(torch.float64)
                z_abs2_64 = (z_sig.real * z_sig.real + z_sig.imag * z_sig.imag).to(torch.float64)
                sum_real[v0:v1] += u.real.to(torch.float64).sum(dim=0)
                sum_imag[v0:v1] += u.imag.to(torch.float64).sum(dim=0)
                sum_w[v0:v1] += w_ap_64.sum(dim=0)
                sum_w_abs2[v0:v1] += (w_ap_64 * z_abs2_64).sum(dim=0)
                active_cnt[v0:v1] += (w_ang > 1e-6).to(torch.float32).sum(dim=0)

    if device.type == "cuda":
        torch.cuda.synchronize()

    coh_sum_np = sum_real.cpu().numpy() + 1j * sum_imag.cpu().numpy()
    sum_w_np = sum_w.cpu().numpy()
    sum_w_abs2_np = sum_w_abs2.cpu().numpy()
    active_np = active_cnt.cpu().numpy().astype(np.float32)

    # Aperture-weight normalization removes finite-cone y-growth and vertical z-edge tilt bias
    valid_vox = (active_np >= 3.0) & (sum_w_np > 1e-12)
    v_bp_np = np.where(valid_vox, coh_sum_np / np.maximum(sum_w_np, 1e-12), 0.0 + 0.0j).astype(np.complex64)
    v_bp_abs = np.abs(v_bp_np).astype(np.float32)

    # Exact weighted Cauchy-Schwarz Coherence Factor: |sum(w*z)|^2 / (sum(w) * sum(w*|z|^2)) in [0, 1]
    min_active = max(1.0, float(bp_config.min_active_frac) * float(m_traces))
    denom = np.maximum(sum_w_np, 1e-18) * sum_w_abs2_np + 1e-30
    cf_raw = np.where(valid_vox, (np.abs(coh_sum_np) ** 2) / denom, 0.0)
    cf_np = np.clip(cf_raw, 0.0, 1.0).astype(np.float32)
    # Suppress degenerate boundary voxels with insufficient aperture coverage (applied ONCE to V_CF,
    # keeping CF strictly as the pure weighted Cauchy-Schwarz coherence factor matching the report formula)
    coverage_mask = np.clip(active_np / min_active, 0.0, 1.0).astype(np.float32)
    v_cf_np = ((cf_np ** bp_config.cf_eta) * v_bp_abs * coverage_mask).astype(np.float32)

    shape = grid.shape
    elapsed = time.perf_counter() - t_start
    return ImagingResult3D(
        grid=grid,
        v_bp_complex=v_bp_np.reshape(shape),
        v_bp_abs=v_bp_abs.reshape(shape),
        cf=cf_np.reshape(shape),
        v_cf=v_cf_np.reshape(shape),
        active_count=np.round(active_np).astype(np.int32).reshape(shape),
        elapsed_s=elapsed,
        device_used=str(device),
        n_traces=m_traces,
        config=bp_config,
        gain_config=gain_config,
        meta={"tau0_sys_s": float(tau0_sys_s), "n_stations": n_stations, "n_channels": n_ch},
    )


def reconstruct_2d_row_slice(
    signals_or_specs: np.ndarray,
    x_positions_m: np.ndarray,
    x_bounds_cm: tuple[float, float],
    y_bounds_cm: tuple[float, float],
    step_cm: tuple[float, float] = (2.0, 2.0),
    row: int = 4,
    tau0_sys_s: float = 0.0,
    channel_weights: np.ndarray | None = None,
    gain_config: GainConfig | None = None,
    bp_config: BackProjectionConfig | None = None,
    is_spectrum: bool | None = None,
) -> ImagingResult3D:
    """Reconstruct a single-row 2D horizontal slice `(Nx, Ny, 1)` at row height `z_row`."""
    row_ch = get_row_rx_indices(row)
    _, rx_pos, _ = get_tx_rx_positions_m(0.0)
    z_row_cm = float(rx_pos[row_ch[0], 2] * 100.0)
    grid_2d = make_voxel_grid(
        x_bounds_cm=x_bounds_cm,
        y_bounds_cm=y_bounds_cm,
        z_bounds_cm=(z_row_cm, z_row_cm),
        step_cm=(step_cm[0], step_cm[1], 0.0),
    )
    arr = np.asarray(signals_or_specs)
    sub = arr[:, row_ch, :]
    w_sub = None if channel_weights is None else np.asarray(channel_weights)[row_ch]
    return reconstruct_3d(
        signals_or_specs=sub,
        x_positions_m=x_positions_m,
        grid=grid_2d,
        tau0_sys_s=tau0_sys_s,
        channel_weights=w_sub,
        channel_indices=row_ch,
        gain_config=gain_config,
        bp_config=bp_config,
        is_spectrum=is_spectrum,
    )


def simulate_scatterer_echoes(
    scatterers_xyz_m: np.ndarray,
    amplitudes: np.ndarray,
    x_positions_m: np.ndarray,
    tau0_sys_s: float = 0.0,
    channel_indices: Sequence[int] | np.ndarray | None = None,
    noise_std: float = 0.0,
    rng: np.random.Generator | None = None,
    atten_mode: str = "point",
    beam_cos_power: float = 0.0,
) -> np.ndarray:
    """Synthesize continuous 2nd-Nyquist baseband spectra `(J, C, NP//2+1)` from 3D scatterers.

    Parameters
    ----------
    scatterers_xyz_m : array `(K, 3)`
        3D coordinates (m) of point or surface-discretized scatterers.
    amplitudes : array `(K,)`
        Complex or real reflectivity weights.
    atten_mode : {"point", "wall", "none"}
        - `"point"`: `1 / (R_tx * R_rx)` spherical spreading
        - `"wall"`: `1 / (R_tx + R_rx)` mirror-like planar spreading
        - `"none"`: unit spreading
    """
    pts = np.asarray(scatterers_xyz_m, dtype=np.float64)
    amps = np.asarray(amplitudes, dtype=np.complex128)
    x_pos = np.asarray(x_positions_m, dtype=np.float64)
    n_stations = x_pos.shape[0]
    if channel_indices is None:
        ch_idx = np.arange(N_RX_CHANNELS, dtype=np.int64)
    else:
        ch_idx = np.asarray(channel_indices, dtype=np.int64)
    n_ch = ch_idx.shape[0]

    freqs = get_pos_freqs()
    ref_spec = get_lfm_reference_pos_spec()
    b_mask = band_mask(freqs, BAND_WORK)
    freqs_b = freqs[b_mask]
    ref_b = ref_spec[b_mask]

    tx_all, rx_all = assemble_array_positions(x_pos, channel_indices=ch_idx)  # (M, 3)
    m_traces = tx_all.shape[0]

    d_tx = pts[None, :, :] - tx_all[:, None, :]  # (M, K, 3)
    d_rx = pts[None, :, :] - rx_all[:, None, :]  # (M, K, 3)
    r_tx = np.linalg.norm(d_tx, axis=-1)  # (M, K)
    r_rx = np.linalg.norm(d_rx, axis=-1)  # (M, K)
    r_tot = r_tx + r_rx
    tau = tau0_sys_s + r_tot / C_LIGHT  # (M, K)

    if atten_mode == "point":
        spread = 1.0 / np.maximum(r_tx * r_rx, 1e-4)
    elif atten_mode == "wall":
        spread = 1.0 / np.maximum(r_tot, 1e-3)
    elif atten_mode == "none":
        spread = np.ones_like(r_tot)
    else:
        raise ValueError(f"Unknown atten_mode={atten_mode!r}")

    if beam_cos_power > 0.0:
        cos_tx = np.clip(d_tx[:, :, 1] / np.maximum(r_tx, 1e-6), 0.0, 1.0)
        cos_rx = np.clip(d_rx[:, :, 1] / np.maximum(r_rx, 1e-6), 0.0, 1.0)
        spread = spread * ((cos_tx * cos_rx) ** (0.5 * beam_cos_power))

    weights = spread * amps[None, :]  # (M, K)

    # Accumulate in band frequencies using PyTorch GPU if available (double-chunked for low VRAM)
    spec_out = np.zeros((m_traces, freqs.shape[0]), dtype=np.complex128)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with torch.no_grad():
        f_t = torch.from_numpy(freqs_b).to(device=dev, dtype=torch.float64)
        ref_t = torch.from_numpy(ref_b.astype(np.complex128)).to(device=dev, dtype=torch.complex128)
        n_pts = pts.shape[0]
        m_chunk = 32
        k_chunk = 256
        for s in range(0, m_traces, m_chunk):
            e = min(m_traces, s + m_chunk)
            acc = torch.zeros((e - s, freqs_b.size), dtype=torch.complex128, device=dev)
            for k0 in range(0, n_pts, k_chunk):
                k1 = min(n_pts, k0 + k_chunk)
                tau_c = torch.from_numpy(tau[s:e, k0:k1]).to(device=dev, dtype=torch.float64)
                w_c = torch.from_numpy(weights[s:e, k0:k1].astype(np.complex128)).to(
                    device=dev, dtype=torch.complex128
                )
                cycles = (FS - f_t[None, None, :]) * tau_c[:, :, None]
                frac = cycles - torch.floor(cycles)
                phase = 2.0 * np.pi * frac
                exp_ph = torch.complex(torch.cos(phase), torch.sin(phase))
                acc += torch.sum(w_c[:, :, None] * exp_ph, dim=1)
            spec_out[s:e, b_mask] = (acc * ref_t[None, :]).cpu().numpy()

    if noise_std > 0.0:
        if rng is None:
            rng = np.random.default_rng(0)
        # Add real time-domain Gaussian noise transformed to RFFT
        time_sig = np.fft.irfft(spec_out, n=NP, axis=-1)
        time_sig += rng.normal(0.0, noise_std, size=time_sig.shape)
        spec_out = rfft_pos_freq(time_sig, axis=-1)

    return spec_out.reshape(n_stations, n_ch, freqs.shape[0])
