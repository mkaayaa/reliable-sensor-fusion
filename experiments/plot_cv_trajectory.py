from pathlib import Path

import matplotlib.pyplot as plt

from src.motion_model import generate_constant_velocity


def main():
    t, pos, vel = generate_constant_velocity([0, 0], [2, 1], 60, 0.01)

    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    # Sol: düzlemdeki yörünge (y'ye karşı x)
    axes[0].plot(pos[:, 0], pos[:, 1])
    axes[0].set_xlabel("x [m]")
    axes[0].set_ylabel("y [m]")
    axes[0].set_title("Referans yörünge (sabit hız)")
    axes[0].axis("equal")
    axes[0].grid(True)

    # Sağ: konum bileşenlerinin zamanla değişimi
    axes[1].plot(t, pos[:, 0], label="px")
    axes[1].plot(t, pos[:, 1], label="py")
    axes[1].set_xlabel("t [s]")
    axes[1].set_ylabel("konum [m]")
    axes[1].set_title("Konum – zaman")
    axes[1].legend()
    axes[1].grid(True)

    fig.tight_layout()
    fig.savefig(out_dir / "f1_cv_trajectory.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()