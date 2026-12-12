"""Generate publication-grade schematic of the 64-element staggered array and imaging scenes.

Output:
    paper/figures/fig0_array_scene_geometry.png (300 DPI, figsize=(12.8, 4.5))
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.config import TX_K, TX_ROW, Z_ROWS_CM  # noqa: E402
from common.geometry import compute_element_coords_cm, get_channel_table  # noqa: E402


def _configure_matplotlib() -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 150
    plt.rcParams["savefig.dpi"] = 300


def plot_array_and_scene_schematic(out_path: Path | None = None) -> Path:
    _configure_matplotlib()
    if out_path is None:
        out_path = REPO_ROOT / "paper" / "figures" / "fig0_array_scene_geometry.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.5), constrained_layout=True)

    # ------------------------------------------------------------------
    # (a) 64-element staggered planar array (8 rows x 16 grid cols)
    # ------------------------------------------------------------------
    ax = axes[0]
    table = get_channel_table()
    _, tx_x, tx_z = compute_element_coords_cm(TX_ROW, TX_K)

    # Draw faint staggered lattice lines
    for z_val in Z_ROWS_CM:
        ax.axhline(z_val, color="#CFD8DC", lw=0.7, ls=":", zorder=1)
    for col_c in range(1, 17):
        x_c = (8 - col_c) * 3.5
        ax.axvline(x_c, color="#ECEFF1", lw=0.6, ls=":", zorder=1)

    rx_x = [ch.x_local_cm for ch in table]
    rx_z = [ch.z_cm for ch in table]
    ax.scatter(
        rx_x,
        rx_z,
        s=42,
        color="#1E88E5",
        edgecolors="#0D47A1",
        linewidths=0.6,
        zorder=3,
        label="接收阵元 Rx (63 路)",
    )
    ax.scatter(
        [tx_x],
        [tx_z],
        s=190,
        marker="*",
        color="#E53935",
        edgecolors="#7F0000",
        linewidths=0.7,
        zorder=5,
        label="发射阵元 Tx (4,4), c=8, z=54.5 cm",
    )

    # Representative channel annotations
    ann_specs = [
        (0, "ch0 (1,1)", (0, 8), "center"),
        (26, "ch26 (4,3) 参照", (4, 10), "left"),
        (62, "ch62 (8,8)", (6, 10), "left"),
    ]
    for cid, text, offset, ha in ann_specs:
        ch = table[cid]
        ax.scatter([ch.x_local_cm], [ch.z_cm], s=64, facecolors="none", edgecolors="#FF8F00", lw=1.7, zorder=4)
        ax.annotate(
            text,
            xy=(ch.x_local_cm, ch.z_cm),
            xytext=offset,
            textcoords="offset points",
            ha=ha,
            fontsize=9.8,
            fontweight="bold",
            color="#E65100" if cid == 26 else "#263238",
            arrowprops=dict(arrowstyle="-", color="#78909C", lw=0.9),
            zorder=6,
        )

    # Annotate Tx and +x scanning translation rule
    ax.annotate(
        "Tx (4,4)\n(0, 54.5)",
        xy=(tx_x, tx_z),
        xytext=(-14, -24),
        textcoords="offset points",
        ha="right",
        fontsize=9.8,
        fontweight="bold",
        color="#B71C1C",
        arrowprops=dict(arrowstyle="->", color="#B71C1C", lw=1.1),
        zorder=6,
    )
    ax.annotate(
        "",
        xy=(26.0, 80.5),
        xytext=(-2.0, 80.5),
        arrowprops=dict(arrowstyle="->", color="#00695C", lw=2.0),
    )
    ax.text(
        12.0,
        81.6,
        "+x 扫描前沿: $x_{r,k}^{(j)} = x_j + (8-c)\\times 3.5$ cm",
        ha="center",
        va="bottom",
        fontsize=9.6,
        color="#00695C",
        fontweight="bold",
    )
    ax.text(-31.5, 81.6, "$z_r \\in [26.5, 75.5]$ cm ($\\Delta z=7$ cm)", ha="left", va="bottom", fontsize=9.6, color="#37474F")

    ax.set_xlim(-33.0, 31.0)
    ax.set_ylim(20.5, 87.0)
    ax.set_xlabel("阵元局部水平坐标 $x_{\\mathrm{local}}$ (cm，第1列在+x前端)", fontsize=11.5)
    ax.set_ylabel("阵元垂直高度 $z$ (cm)", fontsize=11.5)
    ax.set_title("(a) 64 阵元交错平面阵列排布与右手坐标系", fontsize=12.2)
    ax.tick_params(labelsize=10.4)
    ax.legend(loc="lower right", fontsize=9.6, framealpha=0.92)

    # ------------------------------------------------------------------
    # (b) Top-down xOy geometry of dual-wall & metal targets scenes
    # ------------------------------------------------------------------
    ax2 = axes[1]

    # Array scanning track at y = 0
    ax2.plot([-20.0, 140.0], [0.0, 0.0], color="#263238", lw=3.0, label="阵列扫描轨 $y=0$ (墙体 $[-20,140]$, 金属 $[0,130]$ cm)")
    ax2.scatter([0.0, 60.0, 130.0], [0.0, 0.0, 0.0], s=32, color="#263238", zorder=4)
    ax2.annotate("", xy=(138.0, 6.0), xytext=(105.0, 6.0), arrowprops=dict(arrowstyle="->", color="#263238", lw=1.6))
    ax2.text(121.0, 9.0, "+x 扫描", ha="center", fontsize=9.6, color="#263238")

    # Front Wall A polygon: (25, 37) -> (106, 56) cm, thickness 10.5 cm along outward normal
    p1 = np.array([25.0, 37.0])
    p2 = np.array([106.0, 56.0])
    t_vec = p2 - p1
    t_len = float(np.linalg.norm(t_vec))
    n_out = np.array([-t_vec[1] / t_len, t_vec[0] / t_len])
    wall_poly = np.array([p1, p2, p2 + 10.5 * n_out, p1 + 10.5 * n_out])
    ax2.add_patch(
        patches.Polygon(
            wall_poly,
            closed=True,
            facecolor="#FFAB91",
            edgecolor="#BF360C",
            lw=1.6,
            hatch="///",
            alpha=0.85,
            label="前墙 A (干砌红砖, 13.2°, 厚10.5 cm)",
        )
    )

    # Through-wall shadow region & edge diffraction rays
    shadow_poly = np.array([p1 + 10.5 * n_out, p2 + 10.5 * n_out, [106.0, 200.0], [25.0, 200.0]])
    ax2.add_patch(
        patches.Polygon(
            shadow_poly,
            closed=True,
            facecolor="#FFE082",
            edgecolor="none",
            alpha=0.28,
            label="穿墙透射衰减阴影区",
        )
    )
    # Left core ray & right edge diffraction ray
    ax2.plot([48.0, 48.0], [0.0, 200.0], color="#00897B", ls="-.", lw=1.4, alpha=0.85)
    ax2.text(46.0, 120.0, "直穿左核心\n(延时聚焦)", fontsize=9.4, color="#00695C", ha="right")
    ax2.plot([106.0, 85.0], [56.0, 200.0], color="#EF6C00", ls=":", lw=1.6, alpha=0.9)
    ax2.text(88.0, 118.0, "右端边缘\n绕射干扰", fontsize=9.4, color="#E65100", ha="left")

    # Back Wall B: y = 200..235 cm
    ax2.add_patch(
        patches.Rectangle(
            (-20.0, 200.0),
            160.0,
            35.0,
            facecolor="#B0BEC5",
            edgecolor="#455A64",
            lw=1.3,
            alpha=0.65,
            label="后墙 B (混凝土, y=200 cm)",
        )
    )

    # Problem 3.2 Metal targets (dashed overlay)
    ax2.add_patch(
        patches.Rectangle(
            (89.0, 77.0),
            14.0,
            10.0,
            facecolor="none",
            edgecolor="#7B1FA2",
            lw=1.8,
            ls="--",
        )
    )
    ax2.scatter([96.4], [81.9], s=100, marker="s", color="#8E24AA", zorder=5, label="问题3.2 金属铲+砖托 ~(96, 82) cm")
    ax2.scatter([29.3], [146.9], s=115, marker="o", color="#1565C0", zorder=5, label="问题3.2 竖直金属柱 ~(29, 147) cm")
    ax2.text(96.4, 92.0, "金属铲\n(含砖托)", ha="center", va="bottom", fontsize=9.6, color="#6A1B9A", fontweight="bold")
    ax2.text(29.3, 156.0, "竖直金属柱", ha="center", va="bottom", fontsize=9.6, color="#0D47A1", fontweight="bold")

    ax2.set_xlim(-22.0, 142.0)
    ax2.set_ylim(-10.0, 282.0)
    ax2.set_xlabel("水平扫描坐标 $x$ (cm)", fontsize=11.5)
    ax2.set_ylabel("垂直探测距离 $y$ (cm)", fontsize=11.5)
    ax2.set_title("(b) 双墙穿墙成像与金属多目标场景俯视几何 (xOy)", fontsize=12.2)
    ax2.tick_params(labelsize=10.4)
    ax2.grid(True, linestyle="--", alpha=0.30)
    ax2.legend(loc="upper right", fontsize=8.8, framealpha=0.92)

    fig.savefig(out_path)
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    p = plot_array_and_scene_schematic()
    print(f"Saved schematic figure: {p}")
