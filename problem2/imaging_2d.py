"""2D 2nd-Nyquist Coherent Back-Projection (BP) and Coherence Factor (CF-BP) imaging."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from common.config import BAND_FULL, C_LIGHT, FS, NP, Z_ROWS_CM
from common.geometry import (
    get_imaging_positions_m,
    get_row_rx_indices,
    get_tx_rx_positions_m,
)
from common.signal_model import (
    get_lfm_reference_pos_spec,
    get_pos_freqs,
    matched_filter_analytic,
    rfft_pos_freq,
)
from .gain_compensation import GainParams, compute_gain_curve

try:
    import torch

    _TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    _TORCH_AVAILABLE = False


@dataclass
class Imaging2DResult:
    """Container for 2D coherent back-projection and coherence-factor sharpened images."""

    x_cm: np.ndarray
    y_cm: np.ndarray
    z_cm: float
    row: int
    I_bp_complex: np.ndarray
    I_bp_abs: np.ndarray
    cf: np.ndarray
    I_cf_bp: np.ndarray
    n_eff: np.ndarray
    gain_mode: str
    nyquist_mode: str
    backend: str


def make_grid_2d(
    x_min_cm: float = -20.0,
    x_max_cm: float = 140.0,
    y_min_cm: float = 0.0,
    y_max_cm: float = 250.0,
    dx_cm: float = 0.5,
    dy_cm: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build 2D Cartesian imaging grid `(x_cm, y_cm, xx_m, yy_m)` with shape `(Ny, Nx)`."""
    nx = int(round((x_max_cm - x_min_cm) / dx_cm)) + 1
    ny = int(round((y_max_cm - y_min_cm) / dy_cm)) + 1
    x_cm = np.linspace(x_min_cm, x_max_cm, nx, dtype=np.float64)
    y_cm = np.linspace(y_min_cm, y_max_cm, ny, dtype=np.float64)
    xx_m, yy_m = np.meshgrid(x_cm / 100.0, y_cm / 100.0)
    return x_cm, y_cm, xx_m, yy_m


def prepare_row_mf_bank(
    traces_63: np.ndarray,
    row: int = 4,
    is_freq: bool = False,
    band: tuple[float, float] = BAND_FULL,
    upsample: int = 8,
    channel_weights_63: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract row Rx channels from `(J, 63, ...)` traces and compute analytic matched filter.

    Returns `(mf_row, row_rx_ids, row_weights)` with `mf_row` of shape `(J, K_row, NP * upsample)`.
    """
    arr = np.asarray(traces_63)
    if arr.ndim != 3 or arr.shape[1] != 63:
        raise ValueError(f"Expected traces_63 shape (J, 63, L), got {arr.shape}")

    row_rx_ids = get_row_rx_indices(row)
    row_data = arr[:, row_rx_ids, :]
    if not is_freq:
        row_spec = rfft_pos_freq(row_data, axis=-1)
    else:
        row_spec = row_data

    freqs = get_pos_freqs()
    ref_spec = get_lfm_reference_pos_spec()
    mf_row = matched_filter_analytic(
        row_spec,
        freqs=freqs,
        band=band,
        upsample=upsample,
        ref_spec_pos=ref_spec,
    )

    if channel_weights_63 is None:
        row_weights = np.ones(len(row_rx_ids), dtype=np.float64)
    else:
        row_weights = np.asarray(channel_weights_63[row_rx_ids], dtype=np.float64)
    return mf_row, row_rx_ids, row_weights


def assemble_row_geometry_m(
    n_groups: int,
    row: int = 4,
    scene_type: str = "wall",
    x_positions_m: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return `(tx_xyz_m (J, 3), rx_xyz_m (J, K_row, 3), z_row_m)` in world meters."""
    row_rx_ids = get_row_rx_indices(row)
    if x_positions_m is None:
        x_positions_m = get_imaging_positions_m(n_groups, scene_type=scene_type)
    else:
        x_positions_m = np.asarray(x_positions_m, dtype=np.float64)

    tx_list = []
    rx_list = []
    for x_j in x_positions_m:
        tx_pos, rx_pos_63, _ = get_tx_rx_positions_m(float(x_j))
        tx_list.append(tx_pos)
        rx_list.append(rx_pos_63[row_rx_ids])

    tx_xyz = np.stack(tx_list, axis=0)  # (J, 3)
    rx_xyz = np.stack(rx_list, axis=0)  # (J, K_row, 3)
    z_row_m = Z_ROWS_CM[row - 1] / 100.0
    return tx_xyz, rx_xyz, z_row_m


def compute_beam_weights(
    dy_t: np.ndarray,
    d_t: np.ndarray,
    dy_r: np.ndarray,
    d_r: np.ndarray,
    theta_max_deg: float = 60.0,
    beam_power: float = 1.0,
) -> np.ndarray:
    """Compute smooth cosine beam-angle taper suppressing grazing-angle arc artifacts."""
    theta_max_rad = np.deg2rad(theta_max_deg)
    cos_t = np.clip(dy_t / np.maximum(d_t, 1e-9), -1.0, 1.0)
    cos_r = np.clip(dy_r / np.maximum(d_r, 1e-9), -1.0, 1.0)
    theta_t = np.arccos(cos_t)
    theta_r = np.arccos(cos_r)
    theta_mid = 0.5 * (theta_t + theta_r)
    valid = (dy_t > 0.02) & (dy_r > 0.02) & (theta_t <= theta_max_rad) & (theta_r <= theta_max_rad)
    ratio = np.clip(theta_mid / max(theta_max_rad, 1e-6), 0.0, 1.0)
    w = np.where(valid, np.cos(0.5 * np.pi * ratio) ** beam_power, 0.0)
    return w


def _eval_periodic_cubic_numpy(
    mf_flat: np.ndarray,
    upsample: int,
    tau_s: np.ndarray,
) -> np.ndarray:
    """Evaluate periodic 4-tap cubic Lagrange interpolation for `mf_flat` (M, N_up) at `tau_s` (M, P)."""
    n_up = mf_flat.shape[1]
    idx = (tau_s * (FS * upsample)) % n_up
    i0 = np.floor(idx).astype(np.int64)
    f = idx - i0
    rows = np.arange(mf_flat.shape[0], dtype=np.int64)[:, None]

    vm1 = mf_flat[rows, (i0 - 1) % n_up]
    v0 = mf_flat[rows, i0 % n_up]
    v1 = mf_flat[rows, (i0 + 1) % n_up]
    v2 = mf_flat[rows, (i0 + 2) % n_up]

    wm1 = -f * (f - 1.0) * (f - 2.0) / 6.0
    w0 = (f + 1.0) * (f - 1.0) * (f - 2.0) / 2.0
    w1 = -(f + 1.0) * f * (f - 2.0) / 2.0
    w2 = (f + 1.0) * f * (f - 1.0) / 6.0
    return wm1 * vm1 + w0 * v0 + w1 * v1 + w2 * v2


def _eval_periodic_cubic_torch(
    mf_flat: "torch.Tensor",
    upsample: int,
    tau_s: "torch.Tensor",
) -> "torch.Tensor":
    """Torch GPU/CPU periodic 4-tap cubic Lagrange interpolation for `(M, N_up)` at `(M, P)`."""
    n_up = mf_flat.shape[1]
    idx = torch.remainder(tau_s * (FS * upsample), float(n_up))
    i0 = torch.floor(idx).to(torch.int64)
    f = idx - i0.to(torch.float64)
    rows = torch.arange(mf_flat.shape[0], device=mf_flat.device, dtype=torch.int64).unsqueeze(1)

    vm1 = mf_flat[rows, (i0 - 1) % n_up]
    v0 = mf_flat[rows, i0 % n_up]
    v1 = mf_flat[rows, (i0 + 1) % n_up]
    v2 = mf_flat[rows, (i0 + 2) % n_up]

    wm1 = (-f * (f - 1.0) * (f - 2.0) / 6.0).to(mf_flat.dtype)
    w0 = ((f + 1.0) * (f - 1.0) * (f - 2.0) / 2.0).to(mf_flat.dtype)
    w1 = (-(f + 1.0) * f * (f - 2.0) / 2.0).to(mf_flat.dtype)
    w2 = ((f + 1.0) * f * (f - 1.0) / 6.0).to(mf_flat.dtype)
    return wm1 * vm1 + w0 * v0 + w1 * v1 + w2 * v2


def _gain_torch(
    r_m: "torch.Tensor",
    gain_mode: str,
    params: GainParams,
    agc_table: tuple[np.ndarray, np.ndarray] | None,
) -> "torch.Tensor":
    """Compute gain weights on PyTorch tensor `r_m` matching NumPy gain definitions."""
    key = gain_mode.strip().lower()
    if key == "none":
        return torch.ones_like(r_m)
    r_eff = torch.clamp(r_m, min=params.r_min_m)
    if key == "sec":
        return (r_eff / params.r0_m) ** params.gamma
    if key == "physics":
        spherical = (r_eff / params.r0_m) ** params.gamma
        through_wall = torch.exp(params.beta_per_m * torch.clamp(r_eff - params.r_cut_m, min=0.0))
        rolloff = 1.0 / (1.0 + (r_eff / params.r_max_m) ** params.p)
        return spherical * through_wall * rolloff
    if key == "agc":
        if agc_table is None:
            raise ValueError("agc_table required for gain_mode='agc'")
        r_np = r_m.detach().cpu().numpy()
        g_np = compute_gain_curve(r_np, mode="agc", params=params, agc_table=agc_table)
        return torch.as_tensor(g_np, device=r_m.device, dtype=torch.float64)
    raise ValueError(f"Unknown gain_mode {gain_mode!r}")


def backproject_2d(
    mf_row: np.ndarray,
    tau0_sys_s: float,
    upsample: int = 8,
    row: int = 4,
    x_cm: np.ndarray | None = None,
    y_cm: np.ndarray | None = None,
    z_plane_m: float | None = None,
    x_positions_m: np.ndarray | None = None,
    scene_type: str = "wall",
    gain_mode: str = "physics",
    gain_params: GainParams | None = None,
    agc_table: tuple[np.ndarray, np.ndarray] | None = None,
    nyquist_mode: str = "2nd_nyq",
    theta_max_deg: float = 48.0,
    beam_power: float = 1.0,
    channel_weights: np.ndarray | None = None,
    cf_power: float = 0.75,
    use_gpu: bool = True,
    chunk_pixels: int = 8192,
    extra_delay_fn: Any | None = None,
) -> Imaging2DResult:
    """Perform 2D 2nd-Nyquist Coherent Back-Projection (BP) and Coherence Factor (CF-BP).

    Parameters
    ----------
    mf_row : ndarray of shape (J, K_row, NP * upsample)
        Analytic matched-filter signals for a single array row across `J` survey points.
    tau0_sys_s : float
        System absolute zero-time offset (seconds).
    row : int
        1-based array row index (4 is primary coplanar row; 3 and 5 for cross-row checks).
    gain_mode : {"none", "sec", "agc", "physics"}
        Range-dependent gain compensation strategy.
    nyquist_mode : {"2nd_nyq", "1st_nyq"}
        `"2nd_nyq"` applies exact `exp(-1j * 2*pi * FS * tau)` RF carrier demodulation;
        `"1st_nyq"` omits carrier demodulation for ablation testing.
    extra_delay_fn : callable, optional
        Optional callable `(q_xyz, tx_xyz_rep, rx_xyz_flat) -> delta_tau_s` for
        through-wall dielectric delay compensation experiments.
    """
    if x_cm is None or y_cm is None:
        x_cm, y_cm, xx_m, yy_m = make_grid_2d()
    else:
        x_cm = np.asarray(x_cm, dtype=np.float64)
        y_cm = np.asarray(y_cm, dtype=np.float64)
        xx_m, yy_m = np.meshgrid(x_cm / 100.0, y_cm / 100.0)

    ny, nx = xx_m.shape
    n_pix = ny * nx

    j_cnt, k_cnt, n_up = mf_row.shape
    if n_up != NP * upsample:
        raise ValueError(f"Expected mf_row last dim {NP * upsample}, got {n_up}")

    tx_xyz, rx_xyz, z_row_m = assemble_row_geometry_m(
        j_cnt, row=row, scene_type=scene_type, x_positions_m=x_positions_m
    )
    if rx_xyz.shape[1] != k_cnt:
        raise ValueError(f"Row {row} has {rx_xyz.shape[1]} Rx channels, got mf_row shape {mf_row.shape}")

    z_eval_m = z_row_m if z_plane_m is None else float(z_plane_m)
    q_xyz = np.stack(
        [xx_m.ravel(), yy_m.ravel(), np.full(n_pix, z_eval_m, dtype=np.float64)],
        axis=1,
    )  # (P, 3)

    # Flatten (J, K_row) into M = J * K_row traces
    tx_rep = np.repeat(tx_xyz, k_cnt, axis=0)  # (M, 3)
    rx_flat = rx_xyz.reshape(-1, 3)  # (M, 3)
    mf_flat = mf_row.reshape(-1, n_up)  # (M, N_up)
    m_cnt = mf_flat.shape[0]

    if channel_weights is None:
        ch_w = np.ones(m_cnt, dtype=np.float64)
    else:
        w_arr = np.asarray(channel_weights, dtype=np.float64)
        if w_arr.shape == (k_cnt,):
            ch_w = np.tile(w_arr, j_cnt)
        elif w_arr.shape == (j_cnt, k_cnt):
            ch_w = w_arr.ravel()
        else:
            raise ValueError(f"Incompatible channel_weights shape {w_arr.shape}")

    params = gain_params if gain_params is not None else GainParams()
    nyq_key = nyquist_mode.strip().lower()
    if nyq_key not in ("2nd_nyq", "1st_nyq"):
        raise ValueError(f"Unknown nyquist_mode {nyquist_mode!r}; expected '2nd_nyq' or '1st_nyq'")

    use_torch_gpu = bool(use_gpu and _TORCH_AVAILABLE and torch.cuda.is_available())
    if use_torch_gpu:
        device = torch.device("cuda")
        backend = f"torch-cuda ({torch.cuda.get_device_name(0)})"
        mf_t = torch.as_tensor(mf_flat, device=device, dtype=torch.complex128)
        q_t = torch.as_tensor(q_xyz, device=device, dtype=torch.float64)
        tx_t = torch.as_tensor(tx_rep, device=device, dtype=torch.float64)
        rx_t = torch.as_tensor(rx_flat, device=device, dtype=torch.float64)
        ch_w_t = torch.as_tensor(ch_w[:, None], device=device, dtype=torch.float64)
        theta_max_rad = float(np.deg2rad(theta_max_deg))

        coh_sum = torch.zeros(n_pix, device=device, dtype=torch.complex128)
        incoh_sum = torch.zeros(n_pix, device=device, dtype=torch.float64)
        w_sum_arr = torch.zeros(n_pix, device=device, dtype=torch.float64)
        n_eff_arr = torch.zeros(n_pix, device=device, dtype=torch.float64)

        for p0 in range(0, n_pix, chunk_pixels):
            p1 = min(n_pix, p0 + chunk_pixels)
            qc = q_t[p0:p1]  # (Pc, 3)

            d_tx_vec = qc.unsqueeze(0) - tx_t.unsqueeze(1)  # (M, Pc, 3)
            d_rx_vec = qc.unsqueeze(0) - rx_t.unsqueeze(1)
            d_tx = torch.linalg.vector_norm(d_tx_vec, dim=-1)
            d_rx = torch.linalg.vector_norm(d_rx_vec, dim=-1)

            dy_t = d_tx_vec[:, :, 1]
            dy_r = d_rx_vec[:, :, 1]
            theta_t = torch.arccos(torch.clamp(dy_t / torch.clamp(d_tx, min=1e-9), -1.0, 1.0))
            theta_r = torch.arccos(torch.clamp(dy_r / torch.clamp(d_rx, min=1e-9), -1.0, 1.0))
            theta_mid = 0.5 * (theta_t + theta_r)
            valid = (dy_t > 0.02) & (dy_r > 0.02) & (theta_t <= theta_max_rad) & (theta_r <= theta_max_rad)
            ratio = torch.clamp(theta_mid / max(theta_max_rad, 1e-6), 0.0, 1.0)
            w_beam = torch.where(
                valid,
                torch.cos(0.5 * np.pi * ratio) ** beam_power,
                torch.zeros_like(ratio),
            )
            w_tot = w_beam * ch_w_t

            r_two_way = d_tx + d_rx
            tau_s = tau0_sys_s + r_two_way / C_LIGHT
            if extra_delay_fn is not None:
                dt_np = extra_delay_fn(qc.detach().cpu().numpy(), tx_rep, rx_flat)
                tau_s = tau_s + torch.as_tensor(dt_np, device=device, dtype=torch.float64)

            val = _eval_periodic_cubic_torch(mf_t, upsample=upsample, tau_s=tau_s)
            if nyq_key == "2nd_nyq":
                # Wrap cycles modulo 1 before 2*pi for maximal trigonometric precision
                frac_cycles = torch.remainder(FS * tau_s, 1.0)
                demod = torch.exp((-1j * 2.0 * np.pi) * frac_cycles).to(torch.complex128)
                val = val * demod

            g_val = _gain_torch(0.5 * r_two_way, gain_mode=gain_mode, params=params, agc_table=agc_table)
            z_sig = g_val.to(torch.complex128) * val
            u = w_tot.to(torch.complex128) * z_sig

            coh_sum[p0:p1] = torch.sum(u, dim=0)
            incoh_sum[p0:p1] = torch.sum(w_tot * (z_sig.real**2 + z_sig.imag**2), dim=0)
            w_sum_arr[p0:p1] = torch.sum(w_tot, dim=0)
            n_eff_arr[p0:p1] = torch.sum((w_tot > 0.0).to(torch.float64), dim=0)

        coh_np = coh_sum.detach().cpu().numpy().reshape(ny, nx)
        incoh_np = incoh_sum.detach().cpu().numpy().reshape(ny, nx)
        w_sum_np = w_sum_arr.detach().cpu().numpy().reshape(ny, nx)
        n_eff_np = n_eff_arr.detach().cpu().numpy().reshape(ny, nx)
    else:
        backend = "numpy-cpu"
        coh_np = np.zeros(n_pix, dtype=np.complex128)
        incoh_np = np.zeros(n_pix, dtype=np.float64)
        w_sum_np = np.zeros(n_pix, dtype=np.float64)
        n_eff_np = np.zeros(n_pix, dtype=np.float64)

        for p0 in range(0, n_pix, chunk_pixels):
            p1 = min(n_pix, p0 + chunk_pixels)
            qc = q_xyz[p0:p1]  # (Pc, 3)

            d_tx_vec = qc[None, :, :] - tx_rep[:, None, :]
            d_rx_vec = qc[None, :, :] - rx_flat[:, None, :]
            d_tx = np.linalg.norm(d_tx_vec, axis=-1)
            d_rx = np.linalg.norm(d_rx_vec, axis=-1)

            w_beam = compute_beam_weights(
                d_tx_vec[:, :, 1],
                d_tx,
                d_rx_vec[:, :, 1],
                d_rx,
                theta_max_deg=theta_max_deg,
                beam_power=beam_power,
            )
            w_tot = w_beam * ch_w[:, None]

            r_two_way = d_tx + d_rx
            tau_s = tau0_sys_s + r_two_way / C_LIGHT
            if extra_delay_fn is not None:
                tau_s = tau_s + extra_delay_fn(qc, tx_rep, rx_flat)

            val = _eval_periodic_cubic_numpy(mf_flat, upsample=upsample, tau_s=tau_s)
            if nyq_key == "2nd_nyq":
                frac_cycles = np.mod(FS * tau_s, 1.0)
                val = val * np.exp(-1j * 2.0 * np.pi * frac_cycles)

            g_val = compute_gain_curve(
                0.5 * r_two_way, mode=gain_mode, params=params, agc_table=agc_table
            )
            z_sig = g_val * val
            u = w_tot * z_sig

            coh_np[p0:p1] = np.sum(u, axis=0)
            incoh_np[p0:p1] = np.sum(w_tot * (np.abs(z_sig) ** 2), axis=0)
            w_sum_np[p0:p1] = np.sum(w_tot, axis=0)
            n_eff_np[p0:p1] = np.sum(w_tot > 0.0, axis=0)

        coh_np = coh_np.reshape(ny, nx)
        incoh_np = incoh_np.reshape(ny, nx)
        w_sum_np = w_sum_np.reshape(ny, nx)
        n_eff_np = n_eff_np.reshape(ny, nx)

    # Normalize by sum of active beam/channel weights per pixel so finite aperture cone growth
    # with depth y does not bias shallow Wall A peaks deeper or distort B/A amplitude ratios.
    valid_pix = (n_eff_np >= 3.0) & (w_sum_np > 1e-12)
    coh_norm = np.where(valid_pix, coh_np / np.maximum(w_sum_np, 1e-12), 0.0 + 0.0j)
    i_bp_abs = np.abs(coh_norm)
    # Weighted Cauchy-Schwarz Coherence Factor: |sum(w*z)|^2 / (sum(w) * sum(w*|z|^2)) in [0, 1]
    denom = np.maximum(w_sum_np, 1e-18) * incoh_np + 1e-30
    cf = np.where(valid_pix, np.clip((np.abs(coh_np) ** 2) / denom, 0.0, 1.0), 0.0)
    i_cf_bp = (cf**cf_power) * i_bp_abs

    return Imaging2DResult(
        x_cm=x_cm,
        y_cm=y_cm,
        z_cm=z_eval_m * 100.0,
        row=row,
        I_bp_complex=coh_norm,
        I_bp_abs=i_bp_abs,
        cf=cf,
        I_cf_bp=i_cf_bp,
        n_eff=n_eff_np,
        gain_mode=gain_mode,
        nyquist_mode=nyquist_mode,
        backend=backend,
    )
