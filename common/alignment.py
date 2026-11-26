"""Two-stage 2nd-Nyquist record alignment (with 1st-Nyquist ablation counterparts)."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from .config import BAND_WORK, FS, NP, TP, TS
from .geometry import get_direct_wave_channel_ids
from .radar_io import load_empty_field_dataset
from .signal_model import (
    band_mask,
    get_pos_freqs,
    irfft_from_pos_freq,
    rfft_pos_freq,
    shift_1st_nyquist,
    shift_2nd_nyquist,
)


def _compute_coarse_delay(
    cross_spec: np.ndarray,
    mask: np.ndarray,
    coarse_upsample: int,
) -> float:
    """Estimate coarse group delay `delta_t_0 in [0, TP)` via zero-padded IFFT of cross-spectrum."""
    n_up = NP * coarse_upsample
    spec_pad = np.zeros(n_up, dtype=np.complex128)
    idx_bins = np.flatnonzero(mask)
    spec_pad[idx_bins] = cross_spec[idx_bins]
    env = np.abs(np.fft.ifft(spec_pad, n=n_up))
    k_peak = int(np.argmax(env))
    return k_peak * (TS / coarse_upsample)


def _maximize_real_objective(
    weights: np.ndarray,
    freq_coeff: np.ndarray,
    dt_center: float,
    half_width_s: float,
    n_grid: int,
) -> float:
    """Two-level search maximizing `Re(sum(weights * exp(1j * 2*pi * freq_coeff * dt)))`."""
    grid = dt_center + np.linspace(-half_width_s, half_width_s, n_grid)
    phases = 2.0 * np.pi * freq_coeff[:, np.newaxis] * grid[np.newaxis, :]
    scores = np.real(np.sum(weights[:, np.newaxis] * np.exp(1j * phases), axis=0))
    idx_best = int(np.argmax(scores))
    dt_best = float(grid[idx_best])

    # Local zoom refinement to sub-femtosecond precision
    step = (2.0 * half_width_s) / max(1, n_grid - 1)
    zoom = dt_best + np.linspace(-2.0 * step, 2.0 * step, 201)
    phases_z = 2.0 * np.pi * freq_coeff[:, np.newaxis] * zoom[np.newaxis, :]
    scores_z = np.real(np.sum(weights[:, np.newaxis] * np.exp(1j * phases_z), axis=0))
    return float(zoom[int(np.argmax(scores_z))])


def estimate_record_delay_2nd_nyq(
    spec_pos: np.ndarray,
    ref_spec_pos: np.ndarray,
    freqs: np.ndarray | None = None,
    dw_channels: Sequence[int] | np.ndarray | None = None,
    band: tuple[float, float] = BAND_WORK,
    coarse_upsample: int = 16,
    fine_grid_points: int = 3001,
    fine_half_width_samples: float = 1.5,
) -> tuple[float, dict[str, float]]:
    """Estimate cyclic launch offset `delta_t` (seconds in `[0, TP)`) via 2nd-Nyquist RF alignment.

    Stage 1 (Coarse): zero-padded IFFT peak of cross-spectrum `P_m(f_D) = sum_{i in I_dw} Y_i^m * conj(Y_i^0)`.
    Stage 2 (Fine): maximizes `Re(sum_{f_D in B} P_m(f_D) * exp(-1j * 2*pi * (FS - f_D) * dt))`
    over `dt_0 +/- fine_half_width_samples * TS` with sub-step zoom refinement.
    """
    if freqs is None:
        freqs = get_pos_freqs()
    if dw_channels is None:
        dw_channels = get_direct_wave_channel_ids()
    dw_idx = np.asarray(dw_channels, dtype=np.int64)
    mask = band_mask(freqs, band)

    cross_spec = np.sum(spec_pos[dw_idx] * np.conj(ref_spec_pos[dw_idx]), axis=0)
    dt0 = _compute_coarse_delay(cross_spec, mask, coarse_upsample)

    # Objective uses exp(-1j * 2*pi * (FS - f_D) * dt) -> freq_coeff = -(FS - f_D)
    dt_hat = _maximize_real_objective(
        weights=cross_spec[mask],
        freq_coeff=-(FS - freqs[mask]),
        dt_center=dt0,
        half_width_s=fine_half_width_samples * TS,
        n_grid=fine_grid_points,
    )
    dt_hat_wrapped = float(dt_hat % TP)
    return dt_hat_wrapped, {"dt_coarse_s": float(dt0), "dt_fine_s": dt_hat_wrapped}


def estimate_record_delay_1st_nyq(
    spec_pos: np.ndarray,
    ref_spec_pos: np.ndarray,
    freqs: np.ndarray | None = None,
    dw_channels: Sequence[int] | np.ndarray | None = None,
    band: tuple[float, float] = BAND_WORK,
    coarse_upsample: int = 16,
    fine_grid_points: int = 3001,
    fine_half_width_samples: float = 1.5,
) -> tuple[float, dict[str, float]]:
    """1st-Nyquist alignment counterpart (for ablation comparison).

    Stage 1 (Coarse): same envelope delay `dt_0` via zero-padded IFFT of cross-spectrum.
    Stage 2 (Fine): maximizes `Re(sum_{f_D in B} P_m(f_D) * exp(+1j * 2*pi * f_D * dt))`
    assuming conventional 1st-Nyquist phase progression.
    """
    if freqs is None:
        freqs = get_pos_freqs()
    if dw_channels is None:
        dw_channels = get_direct_wave_channel_ids()
    dw_idx = np.asarray(dw_channels, dtype=np.int64)
    mask = band_mask(freqs, band)

    cross_spec = np.sum(spec_pos[dw_idx] * np.conj(ref_spec_pos[dw_idx]), axis=0)
    dt0 = _compute_coarse_delay(cross_spec, mask, coarse_upsample)

    dt_hat = _maximize_real_objective(
        weights=cross_spec[mask],
        freq_coeff=freqs[mask],
        dt_center=dt0,
        half_width_s=fine_half_width_samples * TS,
        n_grid=fine_grid_points,
    )
    dt_hat_wrapped = float(dt_hat % TP)
    return dt_hat_wrapped, {"dt_coarse_s": float(dt0), "dt_fine_s": dt_hat_wrapped}


def compute_alignment_residual_db(
    aligned_spec: np.ndarray,
    ref_spec: np.ndarray,
    freqs: np.ndarray | None = None,
    band: tuple[float, float] = BAND_WORK,
    channels: Sequence[int] | np.ndarray | None = None,
) -> float:
    """Compute in-band relative alignment error in dB: `10 * log10(||Y_al - Y_ref||^2 / ||Y_ref||^2)`."""
    if freqs is None:
        freqs = get_pos_freqs()
    mask = band_mask(freqs, band)
    if channels is None:
        a = aligned_spec[:, mask]
        r = ref_spec[:, mask]
    else:
        ch_idx = np.asarray(channels, dtype=np.int64)
        a = aligned_spec[ch_idx][:, mask]
        r = ref_spec[ch_idx][:, mask]
    num = float(np.sum(np.abs(a - r) ** 2))
    den = float(np.sum(np.abs(r) ** 2)) + 1e-30
    return float(10.0 * np.log10(max(num / den, 1e-18)))


def align_spec_to_ref(
    spec_pos: np.ndarray,
    ref_spec_pos: np.ndarray,
    mode: str = "2nd_nyq",
    freqs: np.ndarray | None = None,
    dw_channels: Sequence[int] | np.ndarray | None = None,
    band: tuple[float, float] = BAND_WORK,
) -> tuple[np.ndarray, float, dict[str, float]]:
    """Estimate delay and shift a `(63, 2001)` positive-frequency spectrum to `ref_spec_pos`.

    `mode`:
      - `"2nd_nyq"`: 2nd-Nyquist RF-coherent delay estimation + `shift_2nd_nyquist`
      - `"1st_nyq"`: 1st-Nyquist fine delay estimation + `shift_1st_nyquist`
      - `"1st_nyq_env"`: group-delay estimate (`dt_coarse_s` or 2nd-Nyq group delay) + `shift_1st_nyquist`
    """
    if freqs is None:
        freqs = get_pos_freqs()
    if dw_channels is None:
        dw_channels = get_direct_wave_channel_ids()

    mode_key = mode.strip().lower()
    if mode_key == "2nd_nyq":
        dt_hat, info = estimate_record_delay_2nd_nyq(
            spec_pos, ref_spec_pos, freqs=freqs, dw_channels=dw_channels, band=band
        )
        aligned_spec = shift_2nd_nyquist(spec_pos, freqs, dt_hat)
    elif mode_key == "1st_nyq":
        dt_hat, info = estimate_record_delay_1st_nyq(
            spec_pos, ref_spec_pos, freqs=freqs, dw_channels=dw_channels, band=band
        )
        aligned_spec = shift_1st_nyquist(spec_pos, freqs, dt_hat)
    elif mode_key == "1st_nyq_env":
        # Ablation: true group delay with 1st-Nyquist shift (omits RF carrier phase exp(-j 2pi fs dt))
        dt_hat, info = estimate_record_delay_2nd_nyq(
            spec_pos, ref_spec_pos, freqs=freqs, dw_channels=dw_channels, band=band
        )
        aligned_spec = shift_1st_nyquist(spec_pos, freqs, dt_hat)
    else:
        raise ValueError(f"Unknown alignment mode {mode!r}; expected '2nd_nyq', '1st_nyq', or '1st_nyq_env'")

    info = {
        **info,
        "residual_dw_db": compute_alignment_residual_db(
            aligned_spec, ref_spec_pos, freqs=freqs, band=band, channels=dw_channels
        ),
        "residual_all_db": compute_alignment_residual_db(
            aligned_spec, ref_spec_pos, freqs=freqs, band=band, channels=None
        ),
    }
    return aligned_spec, dt_hat, info


def align_record_to_ref(
    record_63: np.ndarray,
    ref_record_63: np.ndarray,
    mode: str = "2nd_nyq",
    dw_channels: Sequence[int] | np.ndarray | None = None,
    band: tuple[float, float] = BAND_WORK,
) -> tuple[np.ndarray, float, dict[str, float]]:
    """Align a time-domain `(63, 4000)` record to `ref_record_63` `(63, 4000)`."""
    freqs = get_pos_freqs()
    spec_pos = rfft_pos_freq(record_63)
    ref_spec_pos = rfft_pos_freq(ref_record_63)
    aligned_spec, dt_hat, info = align_spec_to_ref(
        spec_pos,
        ref_spec_pos,
        mode=mode,
        freqs=freqs,
        dw_channels=dw_channels,
        band=band,
    )
    aligned_time = irfft_from_pos_freq(aligned_spec, n=NP)
    return aligned_time, dt_hat, info


def align_empty_field_group(
    empty_records: np.ndarray | None = None,
    ref_idx: int = 0,
    mode: str = "2nd_nyq",
    dw_channels: Sequence[int] | np.ndarray | None = None,
    band: tuple[float, float] = BAND_WORK,
    q_mode: str = "auto",
) -> dict[str, Any]:
    """Align all empty-field records `(M, 63, 4000)` to `empty_records[ref_idx]` and average template.

    If `empty_records` is `None`, loads all 10 `空场数据` groups automatically.
    """
    if empty_records is None:
        empty_records, group_meta = load_empty_field_dataset(q_mode=q_mode)
    else:
        group_meta = None

    m_cnt = empty_records.shape[0]
    if not (-m_cnt <= ref_idx < m_cnt):
        raise IndexError(f"ref_idx={ref_idx} out of range for M={m_cnt}")
    ref_idx_norm = ref_idx % m_cnt

    freqs = get_pos_freqs()
    specs = rfft_pos_freq(empty_records, axis=-1)
    ref_spec = specs[ref_idx_norm]

    aligned_specs = np.empty_like(specs)
    delays_s = np.zeros(m_cnt, dtype=np.float64)
    residual_dw_db = np.zeros(m_cnt, dtype=np.float64)
    residual_all_db = np.zeros(m_cnt, dtype=np.float64)

    for m in range(m_cnt):
        if m == ref_idx_norm:
            aligned_specs[m] = ref_spec
            delays_s[m] = 0.0
            residual_dw_db[m] = -180.0
            residual_all_db[m] = -180.0
            continue
        al_spec, dt_hat, info = align_spec_to_ref(
            specs[m],
            ref_spec,
            mode=mode,
            freqs=freqs,
            dw_channels=dw_channels,
            band=band,
        )
        aligned_specs[m] = al_spec
        delays_s[m] = dt_hat
        residual_dw_db[m] = info["residual_dw_db"]
        residual_all_db[m] = info["residual_all_db"]

    aligned_time = irfft_from_pos_freq(aligned_specs, n=NP, axis=-1)
    template_spec = aligned_specs.mean(axis=0)
    template_time = aligned_time.mean(axis=0)

    non_ref = np.arange(m_cnt) != ref_idx_norm
    return {
        "aligned_time": aligned_time,
        "aligned_spec": aligned_specs,
        "template_time": template_time,
        "template_spec": template_spec,
        "delays_s": delays_s,
        "residual_dw_db": residual_dw_db,
        "residual_all_db": residual_all_db,
        "mean_nonref_dw_db": float(residual_dw_db[non_ref].mean()) if np.any(non_ref) else -180.0,
        "mean_nonref_all_db": float(residual_all_db[non_ref].mean()) if np.any(non_ref) else -180.0,
        "ref_idx": ref_idx_norm,
        "mode": mode,
        "group_meta": group_meta,
    }
