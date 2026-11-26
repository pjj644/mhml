"""LFM reference waveform, positive-frequency RFFT helpers, and 2nd-Nyquist spectral/analytic operators."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from .config import AMP_REF, BAND_FULL, CHIRP_SLOPE, FS, F_START, NP, TS


@lru_cache(maxsize=1)
def generate_lfm_reference() -> np.ndarray:
    """Generate exact single-period Hamming-windowed real LFM reference `s[n]` (`NP=4000`).

    Matches MATLAB reference:
      `s_t = 30000 * cos(2*pi*(f_start*t + 0.5*K*t.^2)) .* hamming(4000).'`
    """
    n = np.arange(NP, dtype=np.float64)
    t_tx = n * TS
    win = np.hamming(NP)
    phase = 2.0 * np.pi * (F_START * t_tx + 0.5 * CHIRP_SLOPE * t_tx**2)
    s_ref = AMP_REF * win * np.cos(phase)
    s_ref.setflags(write=False)
    return s_ref


@lru_cache(maxsize=4)
def get_pos_freqs(n: int = NP, ts: float = TS) -> np.ndarray:
    """Return non-negative RFFT frequency axis (Hz) of length `n // 2 + 1` (`df = 1e6` Hz)."""
    freqs = np.fft.rfftfreq(n, d=ts)
    freqs.setflags(write=False)
    return freqs


@lru_cache(maxsize=1)
def get_lfm_reference_pos_spec() -> np.ndarray:
    """Return positive-frequency RFFT spectrum `S_D(f_D)` of `generate_lfm_reference()`."""
    spec = np.fft.rfft(generate_lfm_reference(), axis=-1)
    spec.setflags(write=False)
    return spec


def band_mask(freqs: np.ndarray, band: tuple[float, float] = BAND_FULL) -> np.ndarray:
    """Return boolean mask selecting `band[0] <= freqs <= band[1]`."""
    return (freqs >= band[0]) & (freqs <= band[1])


def rfft_pos_freq(signals: np.ndarray, axis: int = -1) -> np.ndarray:
    """Compute real-input RFFT along `axis` returning positive-frequency bins `[0..NP/2]`."""
    return np.fft.rfft(signals, n=NP, axis=axis)


def irfft_from_pos_freq(spec_pos: np.ndarray, n: int = NP, axis: int = -1) -> np.ndarray:
    """Invert positive-frequency spectrum back to real time-domain signal of length `n`."""
    return np.fft.irfft(spec_pos, n=n, axis=axis)


def delay_2nd_nyquist(
    spec_pos: np.ndarray,
    freqs: np.ndarray,
    tau_s: float | np.ndarray,
    fs: float = FS,
) -> np.ndarray:
    """Apply physical 2nd-Nyquist propagation delay `tau_s` in the positive frequency domain.

    Since RF energy propagates at `f_R = fs - f_D`, a physical delay `+tau_s` multiplies
    the positive-frequency baseband spectrum by `exp(+1j * 2*pi * (fs - f_D) * tau_s)`.
    """
    tau_arr = np.asarray(tau_s, dtype=np.float64)
    if tau_arr.ndim > 0:
        tau_arr = tau_arr[..., np.newaxis]
    phase_factor = np.exp(1j * 2.0 * np.pi * (fs - freqs) * tau_arr)
    # Preserve real-valued DC (f=0) and Nyquist (f=fs/2) bins under irfft
    if freqs.size > 0 and freqs[0] == 0.0:
        phase_factor[..., 0] = 1.0 + 0.0j
    if freqs.size > 1 and np.isclose(freqs[-1], 0.5 * fs):
        phase_factor[..., -1] = 1.0 + 0.0j
    return spec_pos * phase_factor


def shift_2nd_nyquist(
    spec_pos: np.ndarray,
    freqs: np.ndarray,
    delta_t_s: float | np.ndarray,
    fs: float = FS,
) -> np.ndarray:
    """Compensate a 2nd-Nyquist time delay `delta_t_s` (`y(t) -> y(t + delta_t_s)`).

    Multiplies positive-frequency spectrum by `exp(-1j * 2*pi * (fs - f_D) * delta_t_s)`.
    """
    dt_arr = np.asarray(delta_t_s, dtype=np.float64)
    if dt_arr.ndim > 0:
        dt_arr = dt_arr[..., np.newaxis]
    phase_factor = np.exp(-1j * 2.0 * np.pi * (fs - freqs) * dt_arr)
    if freqs.size > 0 and freqs[0] == 0.0:
        phase_factor[..., 0] = 1.0 + 0.0j
    if freqs.size > 1 and np.isclose(freqs[-1], 0.5 * fs):
        phase_factor[..., -1] = 1.0 + 0.0j
    return spec_pos * phase_factor


def delay_1st_nyquist(
    spec_pos: np.ndarray,
    freqs: np.ndarray,
    tau_s: float | np.ndarray,
) -> np.ndarray:
    """Apply conventional 1st-Nyquist delay `exp(-1j * 2*pi * f_D * tau_s)` (for ablation)."""
    tau_arr = np.asarray(tau_s, dtype=np.float64)
    if tau_arr.ndim > 0:
        tau_arr = tau_arr[..., np.newaxis]
    return spec_pos * np.exp(-1j * 2.0 * np.pi * freqs * tau_arr)


def shift_1st_nyquist(
    spec_pos: np.ndarray,
    freqs: np.ndarray,
    delta_t_s: float | np.ndarray,
) -> np.ndarray:
    """Compensate conventional 1st-Nyquist delay `exp(+1j * 2*pi * f_D * delta_t_s)` (for ablation)."""
    dt_arr = np.asarray(delta_t_s, dtype=np.float64)
    if dt_arr.ndim > 0:
        dt_arr = dt_arr[..., np.newaxis]
    return spec_pos * np.exp(1j * 2.0 * np.pi * freqs * dt_arr)


def matched_filter_analytic(
    spec_pos: np.ndarray,
    freqs: np.ndarray | None = None,
    band: tuple[float, float] = BAND_FULL,
    upsample: int = 1,
    ref_spec_pos: np.ndarray | None = None,
) -> np.ndarray:
    """Compute positive-band analytic matched filter output via zero-padded IFFT.

    Places `spec_pos * conj(S_D)` within `band` into the positive-frequency bins of an
    `NP * upsample`-point IFFT and scales by `2.0 * upsample` so peak amplitude is
    invariant to `upsample`.
    """
    if upsample < 1 or int(upsample) != upsample:
        raise ValueError(f"upsample must be a positive integer, got {upsample}")
    upsample = int(upsample)

    if freqs is None:
        freqs = get_pos_freqs()
    if ref_spec_pos is None:
        ref_spec_pos = get_lfm_reference_pos_spec()

    mask = band_mask(freqs, band)
    n_pos = freqs.shape[0]
    n_up = NP * upsample

    mf_spec = np.zeros((*spec_pos.shape[:-1], n_up), dtype=np.complex128)
    prod = spec_pos[..., mask] * np.conj(ref_spec_pos[mask])
    idx_bins = np.flatnonzero(mask)
    if idx_bins.size > 0 and idx_bins[-1] >= n_pos:
        raise ValueError("Frequency bin index exceeds spectrum size")
    mf_spec[..., idx_bins] = prod

    return np.fft.ifft(mf_spec, n=n_up, axis=-1) * (2.0 * upsample)


def eval_analytic_at_tau(
    mf_upsampled: np.ndarray,
    upsample: int,
    tau_s: float | np.ndarray,
    method: str = "cubic",
) -> np.ndarray | complex:
    """Evaluate periodic analytic matched-filter output at continuous delay `tau_s` (seconds).

    Supports:
    - `mf_upsampled` shape `(N_up,)` with scalar or arbitrary `tau_s` array
    - `mf_upsampled` shape `(C, N_up)` with scalar, `(M,)`, `(C,)`, or `(C, M)` `tau_s`
    """
    n_up = mf_upsampled.shape[-1]
    if n_up != NP * upsample:
        raise ValueError(
            f"Expected last dimension {NP * upsample} for upsample={upsample}, got {n_up}"
        )

    tau_arr = np.asarray(tau_s, dtype=np.float64)
    scalar_out = mf_upsampled.ndim == 1 and tau_arr.ndim == 0

    # Continuous periodic sample index on upsampled grid
    idx = (tau_arr * (FS * upsample)) % n_up
    i0 = np.floor(idx).astype(np.int64)
    frac = idx - i0

    def _gather(sample_idx: np.ndarray) -> np.ndarray:
        idx_mod = sample_idx % n_up
        if mf_upsampled.ndim == 1:
            return mf_upsampled[idx_mod]
        if mf_upsampled.ndim == 2:
            c_dim = mf_upsampled.shape[0]
            if idx_mod.ndim == 0:
                return mf_upsampled[:, int(idx_mod)]
            if idx_mod.ndim == 1:
                if idx_mod.shape[0] == c_dim:
                    return mf_upsampled[np.arange(c_dim), idx_mod]
                return mf_upsampled[:, idx_mod]
            if idx_mod.ndim == 2 and idx_mod.shape[0] == c_dim:
                return mf_upsampled[np.arange(c_dim)[:, None], idx_mod]
        return np.take_along_axis(mf_upsampled, idx_mod, axis=-1)

    def _align_frac(f: np.ndarray) -> np.ndarray:
        if mf_upsampled.ndim == 2 and f.ndim == 1 and f.shape[0] != mf_upsampled.shape[0]:
            return f[np.newaxis, :]
        return f

    f = _align_frac(frac)
    if method == "linear":
        v0 = _gather(i0)
        v1 = _gather(i0 + 1)
        out = (1.0 - f) * v0 + f * v1
    elif method == "cubic":
        # 4-tap periodic cubic Lagrange interpolation
        vm1 = _gather(i0 - 1)
        v0 = _gather(i0)
        v1 = _gather(i0 + 1)
        v2 = _gather(i0 + 2)
        wm1 = -f * (f - 1.0) * (f - 2.0) / 6.0
        w0 = (f + 1.0) * (f - 1.0) * (f - 2.0) / 2.0
        w1 = -(f + 1.0) * f * (f - 2.0) / 2.0
        w2 = (f + 1.0) * f * (f - 1.0) / 6.0
        out = wm1 * vm1 + w0 * v0 + w1 * v1 + w2 * v2
    else:
        raise ValueError(f"Unsupported interpolation method {method!r}; expected 'cubic' or 'linear'")

    if scalar_out:
        return complex(out.item())
    return out


def eval_coherent_2nd_nyquist(
    mf_upsampled: np.ndarray,
    upsample: int,
    tau_s: float | np.ndarray,
    fs: float = FS,
    method: str = "cubic",
) -> np.ndarray | complex:
    """Evaluate 2nd-Nyquist RF-demodulated coherent matched-filter amplitude at `tau_s`.

    Computes `y^MF(tau) * exp(-1j * 2*pi * fs * tau)` so the carrier aliasing phase
    `exp(+1j * 2*pi * fs * tau)` is cancelled before cross-channel coherent summation.
    """
    val = eval_analytic_at_tau(mf_upsampled, upsample=upsample, tau_s=tau_s, method=method)
    demod = np.exp(-1j * 2.0 * np.pi * fs * np.asarray(tau_s, dtype=np.float64))
    out = val * demod
    if np.isscalar(val):
        return complex(out)
    return out
