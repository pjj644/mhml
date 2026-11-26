"""Staggered planar array geometry, canonical 63-channel ordering, and imaging file grouping."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .config import (
    DX_GRID_CM,
    N_COLS_PER_ROW,
    N_ROWS,
    TX_K,
    TX_ROW,
    Z_ROWS_CM,
)

if TYPE_CHECKING:
    import pandas as pd


@dataclass(frozen=True)
class ChannelMeta:
    """Metadata for a single receiving antenna channel in canonical row-major order."""

    ch_id: int  # 0..62
    row: int  # 1..8
    k: int  # 1..8 (in-row left-to-right index)
    row_idx: int  # 0..7
    k_idx: int  # 0..7
    grid_col: int  # 1..16
    x_local_cm: float
    z_cm: float
    x_local_m: float
    z_m: float
    rho_m: float


@dataclass(frozen=True)
class ImagingGroup:
    """A complete 8-row imaging measurement group ordered by collection timestamp."""

    index: int  # 0-based group index
    timestamp: str  # YYYY-MM-DD-HH-MM-SS
    row_files: tuple[Path, ...]  # Length 8, ordered row_idx 0..7


def compute_element_coords_cm(row: int, k: int) -> tuple[int, float, float]:
    """Compute `(grid_col, x_local_cm, z_cm)` for 1-based `(row, k)`.

    Staggering rule:
      c(r, k) = 2*k - 1 if r is odd else 2*k
      x_local_cm = (8 - c) * 3.5
      z_cm = 75.5 - 7 * (r - 1)
    """
    if not (1 <= row <= N_ROWS and 1 <= k <= N_COLS_PER_ROW):
        raise ValueError(f"Expected 1 <= row, k <= 8, got row={row}, k={k}")
    grid_col = (2 * k - 1) if (row % 2 == 1) else (2 * k)
    x_local_cm = (8 - grid_col) * DX_GRID_CM
    z_cm = Z_ROWS_CM[row - 1]
    return grid_col, x_local_cm, z_cm


def _build_rx_channels() -> tuple[ChannelMeta, ...]:
    _, tx_x_cm, tx_z_cm = compute_element_coords_cm(TX_ROW, TX_K)
    tx_x_m = tx_x_cm / 100.0
    tx_z_m = tx_z_cm / 100.0

    channels: list[ChannelMeta] = []
    ch_id = 0
    for row in range(1, N_ROWS + 1):
        for k in range(1, N_COLS_PER_ROW + 1):
            if row == TX_ROW and k == TX_K:
                continue
            grid_col, x_local_cm, z_cm = compute_element_coords_cm(row, k)
            x_local_m = x_local_cm / 100.0
            z_m = z_cm / 100.0
            rho_m = float(np.hypot(x_local_m - tx_x_m, z_m - tx_z_m))
            channels.append(
                ChannelMeta(
                    ch_id=ch_id,
                    row=row,
                    k=k,
                    row_idx=row - 1,
                    k_idx=k - 1,
                    grid_col=grid_col,
                    x_local_cm=x_local_cm,
                    z_cm=z_cm,
                    x_local_m=x_local_m,
                    z_m=z_m,
                    rho_m=rho_m,
                )
            )
            ch_id += 1
    return tuple(channels)


RX_CHANNELS: tuple[ChannelMeta, ...] = _build_rx_channels()

_RK_TO_CH_ID: dict[tuple[int, int], int] = {
    (ch.row, ch.k): ch.ch_id for ch in RX_CHANNELS
}

_TX_X_LOCAL_M: float = 0.0
_TX_Z_M: float = Z_ROWS_CM[TX_ROW - 1] / 100.0
_RX_LOCAL_XYZ_M: np.ndarray = np.array(
    [[ch.x_local_m, 0.0, ch.z_m] for ch in RX_CHANNELS], dtype=np.float64
)
_RHO_M: np.ndarray = np.array([ch.rho_m for ch in RX_CHANNELS], dtype=np.float64)


def channel_id_from_rk(row: int, k: int) -> int:
    """Return canonical channel id (0..62) for 1-based `(row, k)`."""
    if (row, k) not in _RK_TO_CH_ID:
        raise KeyError(f"No receiving channel at (row={row}, k={k})")
    return _RK_TO_CH_ID[(row, k)]


def rk_from_channel_id(ch_id: int) -> tuple[int, int]:
    """Return 1-based `(row, k)` for canonical `ch_id` (0..62)."""
    ch = RX_CHANNELS[ch_id]
    return ch.row, ch.k


def get_row_rx_indices(row: int) -> np.ndarray:
    """Return array of canonical `ch_id` indices (0..62) belonging to 1-based `row` (1..8)."""
    if not (1 <= row <= N_ROWS):
        raise ValueError(f"Expected 1 <= row <= 8, got {row}")
    return np.array([ch.ch_id for ch in RX_CHANNELS if ch.row == row], dtype=np.int64)


def get_direct_wave_channel_ids(max_rho_m: float = 0.085) -> np.ndarray:
    """Return `ch_id` array for nearest-neighbor Rx channels around Tx (4, 4).

    With default `max_rho_m=0.085`, returns the 6 direct neighbors on Rows 3, 4, 5:
    (3, 4), (3, 5), (4, 3), (4, 5), (5, 4), (5, 5) with rho in {7.0, 7.83} cm.
    """
    return np.array(
        [ch.ch_id for ch in RX_CHANNELS if ch.rho_m <= max_rho_m], dtype=np.int64
    )


def get_channel_table(as_dataframe: bool = False) -> list[ChannelMeta] | pd.DataFrame:
    """Return canonical 63-channel metadata table as list or pandas DataFrame."""
    if not as_dataframe:
        return list(RX_CHANNELS)
    import pandas as pd

    return pd.DataFrame([vars(ch) for ch in RX_CHANNELS])


def get_tx_rx_positions_m(
    x_j_m: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(tx_pos, rx_pos, rho_m)` in world meters for Tx x-projection `x_j_m`.

    - `tx_pos`: shape `(3,)` -> `[x_j_m, 0.0, 0.545]`
    - `rx_pos`: shape `(63, 3)` -> `[x_j_m + x_local_m, 0.0, z_m]`
    - `rho_m`: shape `(63,)` -> baseline Tx-Rx distances in meters (independent of `x_j_m`)
    """
    tx_pos = np.array([x_j_m + _TX_X_LOCAL_M, 0.0, _TX_Z_M], dtype=np.float64)
    rx_pos = _RX_LOCAL_XYZ_M.copy()
    rx_pos[:, 0] += float(x_j_m)
    return tx_pos, rx_pos, _RHO_M.copy()


_IMAGING_FILE_RE = re.compile(
    r"^(\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2})_16000_([0-7])\.dat$"
)


def list_imaging_groups(scene_dir: str | Path) -> list[ImagingGroup]:
    """Group `YYYY-MM-DD-HH-MM-SS_16000_{0..7}.dat` files in `scene_dir` by timestamp ascending.

    Verifies that all 8 row files exist and are non-empty (`st_size > 0`).
    Incomplete timestamps or timestamps containing 0-byte files are skipped.
    """
    scene_path = Path(scene_dir)
    if not scene_path.is_dir():
        raise FileNotFoundError(f"Scene directory not found: {scene_path}")

    grouped: dict[str, dict[int, Path]] = {}
    for entry in scene_path.iterdir():
        if not entry.is_file():
            continue
        match = _IMAGING_FILE_RE.match(entry.name)
        if match is None:
            continue
        if entry.stat().st_size <= 0:
            continue
        ts = match.group(1)
        row_idx = int(match.group(2))
        grouped.setdefault(ts, {})[row_idx] = entry

    complete_groups: list[ImagingGroup] = []
    for ts in sorted(grouped.keys()):
        row_map = grouped[ts]
        if len(row_map) != N_ROWS or any(r not in row_map for r in range(N_ROWS)):
            continue
        row_files = tuple(row_map[r] for r in range(N_ROWS))
        complete_groups.append(
            ImagingGroup(
                index=len(complete_groups),
                timestamp=ts,
                row_files=row_files,
            )
        )
    return complete_groups


def get_imaging_positions_m(n_groups: int, scene_type: str = "wall") -> np.ndarray:
    """Return Tx world x-coordinates (m) for imaging survey lines.

    - `"wall"`: `x_j = (-20 + 5*(j - 1)) cm` -> `-0.20 .. +1.40 m` for `j=1..33`
    - `"metal"`: `x_j = 5*(j - 1) cm` -> `0.00 .. +1.30 m` for `j=1..27`
    """
    key = scene_type.strip().lower()
    if key in ("wall", "墙体"):
        x0_cm = -20.0
    elif key in ("metal", "金属", "金属柱和金属铲"):
        x0_cm = 0.0
    else:
        raise ValueError(f"Unknown scene_type: {scene_type!r}")
    idx = np.arange(n_groups, dtype=np.float64)
    return (x0_cm + 5.0 * idx) / 100.0
