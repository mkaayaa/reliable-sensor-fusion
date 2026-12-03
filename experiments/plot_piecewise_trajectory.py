from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from rsf.motion_model import generate_piecewise_trajectory

# Senaryo: 10 s düz → 5 s'de 90° sola dönüş → 10 s düz
SPEED = 2.0                                   # m/s
SEGMENTS = [(10, 0.0), (5, np.pi / 10), (10, 0.0)]
DT = 0.01                                     # s


def main():
    t, pos, vel = generate_piecewise_trajectory([0, 0], SPEED, 0.0, SEGMENTS, DT)

    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    # 1) Düzlemdeki yörünge
    axes[0].plot(pos[:, 0], pos[:, 1])
    axes[0].plot(pos[0, 0], pos[0, 1], "go", label="başlangıç")
    axes[0].plot(pos[-1, 0], pos[-1, 1], "rs", label="bitiş")
    axes[0].set_xlabel("x [m]")
    axes[0].set_ylabel("y [m]")
    axes[0].set_title("Referans yörünge")
    axes[0].axis("equal")
    axes[0].legend()
    axes[0].grid(True)

    # 2) Konum bileşenleri
    axes[1].plot(t, pos[:, 0], label="px")
    axes[1].plot(t, pos[:, 1], label="py")
    axes[1].set_xlabel("t [s]")
    axes[1].set_ylabel("konum [m]")
    axes[1].set_title("Konum – zaman")
    axes[1].legend()
    axes[1].grid(True)

    # 3) Hız bileşenleri
    axes[2].plot(t, vel[:, 0], label="vx")
    axes[2].plot(t, vel[:, 1], label="vy")
    axes[2].set_xlabel("t [s]")
    axes[2].set_ylabel("hız [m/s]")
    axes[2].set_title("Hız – zaman")
    axes[2].legend()
    axes[2].grid(True)

    fig.tight_layout()
    fig.savefig(out_dir / "f1_piecewise_trajectory.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
