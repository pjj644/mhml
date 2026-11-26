"""Physical constants, radar waveform parameters, array parameters, and path resolvers."""

from __future__ import annotations

import subprocess
from pathlib import Path

# Hardcoded fallback path to the repository and data directory on Windows host
_HARDCODED_REPO_ROOT = Path(
    r"C:\Users\28399\Desktop\MhMl\2027年电子科大美赛模拟赛竞赛题目\竞赛题目\A 题：单发多收下的雷达信号处理及成像问题"
)

# Physical and radar waveform constants
C_LIGHT: float = 299792458.0  # Speed of light in vacuum (m/s)
FS: float = 4e9  # Sampling rate (Hz)
TS: float = 1.0 / FS  # Sampling interval (s) = 0.25 ns
NP: int = 4000  # Samples per LFM period
TP: float = NP * TS  # Period duration (s) = 1 us
DF: float = FS / NP  # Frequency bin spacing (Hz) = 1 MHz
F_START: float = 0.3e9  # Digital LFM start frequency (Hz)
F_STOP: float = 1.7e9  # Digital LFM stop frequency (Hz)
BW: float = 1.4e9  # Sweep bandwidth (Hz)
CHIRP_SLOPE: float = BW / TP  # Chirp slope K (Hz/s)
AMP_REF: float = 30000.0  # Digital reference amplitude
BAND_WORK: tuple[float, float] = (0.35e9, 1.65e9)  # Working calibration band (Hz)
BAND_FULL: tuple[float, float] = (0.3e9, 1.7e9)  # Full sweep band (Hz)
SAMPLES_PER_PACKET: int = 16000  # Samples per channel per .dat packet (4 * NP)

# Staggered 8x16 planar array constants (1 Tx + 63 Rx)
N_ROWS: int = 8
N_COLS_PER_ROW: int = 8
N_GRID_COLS: int = 16
N_RX_CHANNELS: int = 63
TX_ROW_IDX: int = 3  # 0-based row index (Row 4)
TX_COL_IN_ROW_IDX: int = 3  # 0-based in-row index (k=4 -> grid col 8)
TX_ROW: int = 4  # 1-based row index
TX_K: int = 4  # 1-based in-row antenna index
TX_GRID_COL: int = 8  # 1-based 16-col grid index
Z_ROWS_CM: list[float] = [75.5, 68.5, 61.5, 54.5, 47.5, 40.5, 33.5, 26.5]
DX_GRID_CM: float = 3.5
DY_ROW_CM: float = 7.0
DX_SAME_ROW_CM: float = 7.0
DZ_SAME_COL_CM: float = 14.0


def _run_git_rev_parse(flag: str, cwd: Path) -> Path | None:
    """Resolve a path from `git rev-parse` relative to `cwd`, returning None on failure."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", flag],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        raw = res.stdout.strip()
        if not raw:
            return None
        p = Path(raw)
        if not p.is_absolute():
            p = cwd / p
        return p.resolve()
    except (OSError, subprocess.SubprocessError):
        return None


def get_repo_root() -> Path:
    """Return the active repository/worktree root directory containing `common/`.

    Works both from the main repository and from git worktrees.
    """
    module_dir = Path(__file__).resolve().parent
    toplevel = _run_git_rev_parse("--show-toplevel", module_dir)
    if toplevel is not None and toplevel.is_dir():
        return toplevel
    local_root = module_dir.parent
    if local_root.is_dir():
        return local_root
    return _HARDCODED_REPO_ROOT


def get_common_repo_root() -> Path:
    """Return the main repository root (resolving through git worktrees if applicable)."""
    module_dir = Path(__file__).resolve().parent
    common_git_dir = _run_git_rev_parse("--git-common-dir", module_dir)
    if common_git_dir is not None and common_git_dir.parent.is_dir():
        return common_git_dir.parent
    return get_repo_root()


def get_data_root() -> Path:
    """Resolve the `附件/` dataset root robustly from main repo or git worktrees.

    Resolution order:
    1. `git rev-parse --git-common-dir` -> parent / `附件`
    2. `Path(__file__).resolve().parent.parent / "附件"`
    3. Hardcoded host fallback path / `附件`
    """
    candidates: list[Path] = []
    module_dir = Path(__file__).resolve().parent

    common_git_dir = _run_git_rev_parse("--git-common-dir", module_dir)
    if common_git_dir is not None:
        candidates.append(common_git_dir.parent / "附件")

    candidates.append(module_dir.parent / "附件")
    candidates.append(_HARDCODED_REPO_ROOT / "附件")

    for candidate in candidates:
        if candidate.is_dir():
            return candidate.resolve()

    raise FileNotFoundError(
        "Unable to locate dataset directory '附件/'. Checked: "
        + ", ".join(str(c) for c in candidates)
    )


def get_ranging_dir(category: str | None = None) -> Path:
    """Return `附件/附件2-测距数据` or one of its category subfolders."""
    base = get_data_root() / "附件2-测距数据"
    return base / category if category is not None else base


def get_imaging_dir(scene: str | None = None) -> Path:
    """Return `附件/附件3-成像数据` or one of its scene subfolders."""
    base = get_data_root() / "附件3-成像数据"
    return base / scene if scene is not None else base
