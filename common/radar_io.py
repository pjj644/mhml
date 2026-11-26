"""Binary `.dat` reader matching `get_data_iq.m`, multi-row sync folding, and ranging folder helpers."""

from __future__ import annotations

import re
import struct
import warnings
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .config import (
    NP,
    N_COLS_PER_ROW,
    N_ROWS,
    SAMPLES_PER_PACKET,
    TX_COL_IN_ROW_IDX,
    TX_ROW_IDX,
    get_ranging_dir,
)

PACKET_MAGIC: int = 963072
PACKET_TYPE_IQ: int = 102
_STD_HEADER_BYTES: int = 28
_STD_TOTAL_LEN: int = 256020
_STD_NUM: int = SAMPLES_PER_PACKET
_STD_LEN_FIELD: int = 16
_STD_PAYLOAD_BYTES: int = _STD_NUM * _STD_LEN_FIELD
_STD_PACKET_BYTES: int = _STD_HEADER_BYTES + _STD_PAYLOAD_BYTES  # 256,028 bytes

_PACKED_PACKET_DTYPE = np.dtype(
    [
        ("magic", "<u4"),
        ("total_len", "<u4"),
        ("pkt_type", "<u4"),
        ("freq", "<f4"),
        ("sync_packet_cnt", "<u4"),
        ("num", "<u4"),
        ("len_field", "<u4"),
        ("payload", "<i2", (SAMPLES_PER_PACKET, N_COLS_PER_ROW)),
    ]
)

_HEADER_STRUCT = struct.Struct("<IIIfIII")
_U32_STRUCT = struct.Struct("<I")


def _read_dat_packets_general(buf: bytes, file_path: Path) -> tuple[list[np.ndarray], np.ndarray]:
    """Sequential fallback scanner strictly mirroring `get_data_iq.m`."""
    packets: list[np.ndarray] = []
    sync_cnts: list[int] = []
    pos = 0
    buf_len = len(buf)

    while pos + 4 <= buf_len:
        # Search word-by-word (4 bytes) for magic == 963072
        magic = _U32_STRUCT.unpack_from(buf, pos)[0]
        pos += 4
        if magic != PACKET_MAGIC:
            continue

        if pos + 8 > buf_len:
            break
        total_len = _U32_STRUCT.unpack_from(buf, pos)[0]
        pkt_type = _U32_STRUCT.unpack_from(buf, pos + 4)[0]
        pos += 8

        if pkt_type != PACKET_TYPE_IQ:
            skip_bytes = max(0, total_len - 4)
            pos = min(buf_len, pos + skip_bytes)
            continue

        if pos + 16 > buf_len:
            break
        freq, sync_cnt, num, len_field = struct.unpack_from("<fIII", buf, pos)
        _ = freq
        pos += 16

        n_int16 = (num * len_field) // 2
        payload_bytes = n_int16 * 2
        if pos + payload_bytes > buf_len:
            raise ValueError(
                f"Truncated IQ payload in {file_path}: expected {payload_bytes} bytes at offset {pos}"
            )

        raw_i16 = np.frombuffer(buf, dtype="<i2", count=n_int16, offset=pos)
        pos += payload_bytes
        # MATLAB `reshape(data, 8, [])` fills column-major: row=channel(0..7), col=sample
        iq = raw_i16.reshape(-1, N_COLS_PER_ROW).T.astype(np.float64, copy=True)
        packets.append(iq)
        sync_cnts.append(int(sync_cnt))

    return packets, np.asarray(sync_cnts, dtype=np.int64)


def read_dat_packets(file_path: str | Path) -> tuple[list[np.ndarray], np.ndarray]:
    """Read all `type == 102` IQ sampling packets from a radar `.dat` file.

    Returns `(packets, sync_packet_cnts)`:
      - `packets`: list of `(8, N)` float64 arrays matching `get_data_iq.m`
      - `sync_packet_cnts`: 1D int64 array of hardware `sync_packet_cnt` headers
    """
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Radar .dat file not found: {path}")
    file_size = path.stat().st_size
    if file_size == 0:
        raise ValueError(f"Empty (0-byte) radar .dat file: {path}")

    buf = path.read_bytes()

    # Fast path for packed standard 256,028-byte packets
    if file_size % _STD_PACKET_BYTES == 0:
        records = np.frombuffer(buf, dtype=_PACKED_PACKET_DTYPE)
        if (
            np.all(records["magic"] == PACKET_MAGIC)
            and np.all(records["total_len"] == _STD_TOTAL_LEN)
            and np.all(records["pkt_type"] == PACKET_TYPE_IQ)
            and np.all(records["num"] == _STD_NUM)
            and np.all(records["len_field"] == _STD_LEN_FIELD)
        ):
            # Transpose each packet from (16000, 8) to (8, 16000) float64
            arr = np.transpose(records["payload"], (0, 2, 1)).astype(np.float64, copy=True)
            packets = [arr[i] for i in range(arr.shape[0])]
            sync_cnts = records["sync_packet_cnt"].astype(np.int64, copy=True)
            return packets, sync_cnts

    return _read_dat_packets_general(buf, path)


def _compute_period_metrics(segments: np.ndarray) -> tuple[float, float]:
    """Return `(rel_diff, unbiased_std_rel)` across periodic segments of shape `(..., Q, NP)`."""
    q_cnt = segments.shape[-2]
    mean_seg = segments.mean(axis=-2, keepdims=True)
    denom = float(np.linalg.norm(mean_seg)) + 1e-18
    diff_norm = float(np.linalg.norm(segments - mean_seg))
    rel_diff = diff_norm / denom
    # Unbiased per-segment RMS relative noise (removes sqrt((Q-1)/Q * Q) factor)
    unbiased_std_rel = float(
        np.sqrt(np.sum((segments - mean_seg) ** 2) / max(1, (q_cnt - 1) * mean_seg.size))
        / (np.sqrt(np.mean(mean_seg**2)) + 1e-18)
    )
    return rel_diff, unbiased_std_rel


def load_group_aligned_cycles(
    row_files: Sequence[str | Path],
    q_mode: str = "auto",
    reject_outlier_packets: bool = False,
    outlier_rel_thresh: float = 0.20,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Load 8 row `.dat` files, intersect `sync_packet_cnt`, fold periods, and drop Tx channel.

    Parameters
    ----------
    row_files : sequence of 8 paths
        Row files ordered `row_idx = 0..7` (corresponding to `_0.dat` .. `_7.dat`).
    q_mode : {"auto", "Q4", "Q3"}
        - `"Q4"`: folds all 4 full-period slices `0:4000, 4000:8000, 8000:12000, 12000:16000`
        - `"Q3"`: folds the 3 interior slices `2000:6000, 6000:10000, 10000:14000`
          and rolls by `+2000` samples so `t=0` matches the packet boundary modulo `NP`.
        - `"auto"`: evaluates both `Q=4` and `Q=3` consistency; selects `Q=4` unless `Q=4`
          exhibits significant boundary degradation relative to `Q=3`.

    Returns
    -------
    folded_63 : np.ndarray, shape (63, 4000), float64
    diagnostics : dict with `common_sync_cnts`, `period_rel_diff`, `q_used`,
        `q4_rel_diff`, `q3_rel_diff`, `q4_std_rel`, `q3_std_rel`, `packet_rel_diff`,
        `n_packets`, `per_row_sync_cnts`.
    """
    if len(row_files) != N_ROWS:
        raise ValueError(f"Expected {N_ROWS} row files, got {len(row_files)}")

    per_row_packets: list[list[np.ndarray]] = []
    per_row_cnts: list[np.ndarray] = []
    for fpath in row_files:
        pkts, cnts = read_dat_packets(fpath)
        per_row_packets.append(pkts)
        per_row_cnts.append(cnts)

    common_set = set(int(c) for c in per_row_cnts[0])
    for cnts in per_row_cnts[1:]:
        common_set &= set(int(c) for c in cnts)
    common_sync_cnts = sorted(common_set)
    if not common_sync_cnts:
        raise ValueError(
            "No common sync_packet_cnt across 8 row files: "
            + str([cnts.tolist() for cnts in per_row_cnts])
        )

    # Assemble (63, P, 16000) array aligned by common sync_packet_cnt
    chan_blocks: list[np.ndarray] = []
    for r_idx in range(N_ROWS):
        pkts = per_row_packets[r_idx]
        cnts = per_row_cnts[r_idx]
        cnt_to_pos = {int(c): idx for idx, c in enumerate(cnts)}
        aligned_row = np.stack([pkts[cnt_to_pos[c]] for c in common_sync_cnts], axis=0)
        for k_idx in range(N_COLS_PER_ROW):
            if r_idx == TX_ROW_IDX and k_idx == TX_COL_IN_ROW_IDX:
                continue
            chan_blocks.append(aligned_row[:, k_idx, :])

    raw_63 = np.stack(chan_blocks, axis=0)  # (63, P, 16000)
    if raw_63.shape[-1] < SAMPLES_PER_PACKET:
        raise ValueError(
            f"Expected {SAMPLES_PER_PACKET} samples per packet, got {raw_63.shape[-1]}"
        )

    # Extract Q=4 and Q=3 periodic views
    segs_q4 = np.stack(
        [raw_63[:, :, q * NP : (q + 1) * NP] for q in range(4)], axis=2
    )  # (63, P, 4, 4000)
    segs_q3 = np.stack(
        [raw_63[:, :, 2000 + q * NP : 2000 + (q + 1) * NP] for q in range(3)], axis=2
    )  # (63, P, 3, 4000)

    q4_rel_diff, q4_std_rel = _compute_period_metrics(segs_q4)
    q3_rel_diff, q3_std_rel = _compute_period_metrics(segs_q3)

    mode_norm = q_mode.strip().upper()
    if mode_norm == "Q4":
        q_used = 4
    elif mode_norm == "Q3":
        q_used = 3
    elif mode_norm == "AUTO":
        # Prefer Q=4 (+1.25 dB integration gain) unless boundary segments degrade substantially
        q_used = 3 if (q4_std_rel > 1.25 * q3_std_rel + 0.02 or q4_std_rel > 0.15) else 4
    else:
        raise ValueError(f"Invalid q_mode={q_mode!r}; expected 'auto', 'Q4', or 'Q3'")

    if q_used == 4:
        per_pkt_folded = segs_q4.mean(axis=2)  # (63, P, 4000)
        period_rel_diff = q4_rel_diff
    else:
        # Roll by +2000 so index 0 aligns with packet start (mod NP)
        per_pkt_folded = np.roll(segs_q3.mean(axis=2), 2000, axis=-1)
        period_rel_diff = q3_rel_diff

    n_pkts = len(common_sync_cnts)
    per_pkt_rel_devs: list[float] = [0.0] * n_pkts
    outlier_packet_indices: list[int] = []
    if n_pkts > 1:
        pkt_mean = per_pkt_folded.mean(axis=1, keepdims=True)
        packet_rel_diff = float(
            np.linalg.norm(per_pkt_folded - pkt_mean) / (np.linalg.norm(pkt_mean) + 1e-18)
        )
        pkt_ref = np.median(per_pkt_folded, axis=1, keepdims=True)
        ref_norm = float(np.linalg.norm(pkt_ref)) + 1e-18
        per_pkt_rel_devs = [
            float(np.linalg.norm(per_pkt_folded[:, p : p + 1, :] - pkt_ref) / ref_norm)
            for p in range(n_pkts)
        ]
        outlier_packet_indices = [
            p for p, dev in enumerate(per_pkt_rel_devs) if dev > outlier_rel_thresh
        ]
        if packet_rel_diff > 0.15:
            warnings.warn(
                f"High inter-packet discrepancy ({packet_rel_diff * 100:.2f}%) detected for "
                f"{Path(row_files[0]).parent.name}; outlier_packets={outlier_packet_indices}",
                RuntimeWarning,
                stacklevel=2,
            )
    else:
        packet_rel_diff = 0.0

    if reject_outlier_packets and n_pkts >= 3 and outlier_packet_indices:
        keep_idx = [p for p in range(n_pkts) if p not in outlier_packet_indices]
        if keep_idx:
            folded_63 = per_pkt_folded[:, keep_idx, :].mean(axis=1)
        else:
            folded_63 = per_pkt_folded.mean(axis=1)
    else:
        folded_63 = per_pkt_folded.mean(axis=1)  # (63, 4000)

    diagnostics: dict[str, Any] = {
        "common_sync_cnts": common_sync_cnts,
        "n_packets": n_pkts,
        "q_used": q_used,
        "period_rel_diff": period_rel_diff,
        "q4_rel_diff": q4_rel_diff,
        "q3_rel_diff": q3_rel_diff,
        "q4_std_rel": q4_std_rel,
        "q3_std_rel": q3_std_rel,
        "packet_rel_diff": packet_rel_diff,
        "per_pkt_rel_devs": per_pkt_rel_devs,
        "outlier_packet_indices": outlier_packet_indices,
        "per_row_sync_cnts": [cnts.tolist() for cnts in per_row_cnts],
    }
    return folded_63, diagnostics


_DATA_IDX_RE = re.compile(r"^data(\d+)(?:-(\d+(?:\.\d+)?)cm)?$", re.IGNORECASE)


def parse_distance_m(folder_name: str) -> float | None:
    """Parse distance label such as `'data1-42cm'` -> `0.42` m, or `None` if absent."""
    match = _DATA_IDX_RE.match(folder_name.strip())
    if match is None or match.group(2) is None:
        return None
    return float(match.group(2)) / 100.0


def _parse_data_index(folder_name: str) -> int:
    match = _DATA_IDX_RE.match(folder_name.strip())
    return int(match.group(1)) if match is not None else 0


def list_ranging_groups(category: str) -> list[dict[str, Any]]:
    """List ranging folders for `'空场数据'`, `'金属板数据'`, or `'墙体数据'` sorted by data index.

    Each returned item contains:
      - `name`: folder name (e.g., `'data1-42cm'`)
      - `data_index`: integer index (`1..20` or `1..10`)
      - `distance_m`: float distance in meters (or `None` for `'空场数据'`)
      - `dir_path`: `Path` to the folder
      - `row_files`: `tuple[Path, ...]` of 8 `.dat` files ordered `_0.dat` .. `_7.dat`
    """
    cat_dir = get_ranging_dir(category)
    if not cat_dir.is_dir():
        raise FileNotFoundError(f"Ranging category directory not found: {cat_dir}")

    items: list[dict[str, Any]] = []
    for sub in cat_dir.iterdir():
        if not sub.is_dir():
            continue
        row_files: list[Path] = []
        for r in range(N_ROWS):
            matches = sorted(sub.glob(f"*_16000_{r}.dat"))
            if len(matches) != 1 or matches[0].stat().st_size <= 0:
                raise FileNotFoundError(
                    f"Expected exactly 1 non-empty *_16000_{r}.dat in {sub}, found {matches}"
                )
            row_files.append(matches[0])

        items.append(
            {
                "name": sub.name,
                "data_index": _parse_data_index(sub.name),
                "distance_m": parse_distance_m(sub.name),
                "dir_path": sub,
                "row_files": tuple(row_files),
            }
        )

    items.sort(key=lambda item: (item["data_index"], item["name"]))
    return items


def load_empty_field_dataset(
    q_mode: str = "auto",
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Load all 10 `空场数据` groups into `(10, 63, 4000)` plus metadata list."""
    groups = list_ranging_groups("空场数据")
    signals = []
    diags = []
    for grp in groups:
        arr, diag = load_group_aligned_cycles(grp["row_files"], q_mode=q_mode)
        signals.append(arr)
        diags.append({**grp, **diag})
    return np.stack(signals, axis=0), diags
