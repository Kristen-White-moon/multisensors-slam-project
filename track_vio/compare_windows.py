"""固定数据、门限和求解器，分别切换路标初值及像素代价。"""
import csv
from itertools import groupby
from pathlib import Path
import sys

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "platform"))

from slam_platform import evaluate, read_tum, write_tum
from slam_platform.metrics import interpolate_poses
from .experiment_output import save_figure, save_windows
from .tight_coupled import run_legacy_vio
from .vio_factors import huber_block


def _old_weight(residual, delta):
    """仅供对照，复现旧版随残差改变权重、线性化时固定权重的做法。"""
    n = np.linalg.norm(residual)
    scale = 1.0 if n <= delta else np.sqrt(delta / n)
    return scale * residual, scale * np.eye(2)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = PROJECT / "data/loop_seed0"
    out = PROJECT / "track_vio/comparison"
    out.mkdir(exist_ok=True)
    truth = read_tum(data / "gt.tum")
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(9, 5.8), constrained_layout=True)
    rows = []
    for name, reuse, loss in [
        ("original", True, _old_weight),
        ("huber_only", True, huber_block),
        ("local_only", False, _old_weight),
        ("local_huber", False, huber_block),
    ]:
        result, _ = run_legacy_vio(data, reuse_landmarks=reuse, pixel_loss=loss)
        path = out / f"{name}.tum"
        write_tum(path, result.times, result.poses)
        save_windows(out / f"{name}_windows.csv", result)
        metrics = evaluate(path, data / "gt.tum")
        times, poses = read_tum(path)
        errors = np.linalg.norm(poses[:, :2] - interpolate_poses(*truth, times)[:, :2], axis=1)
        counts = np.array([w.visual_factors for w in result.reports])
        gap = max((len(list(g)) for missing, g in groupby(counts == 0) if missing), default=0)
        row = dict(variant=name, windows=len(counts), visual=np.count_nonzero(counts),
                   longest_gap_windows=gap, converged=sum(w.solve.converged for w in result.reports),
                   ate_m=metrics.ate, rpe_m=metrics.rpe, end_error_m=errors[-1])
        rows.append(row)
        print(row, flush=True)
        if name in ("original", "local_huber"):
            label, color = ("Original", "#a04d21") if reuse else ("Local + Huber", "#107863")
            axes[0].plot(times, errors, label=label, color=color, lw=1.6)
            axes[1].plot([times[w.begin] for w in result.reports], counts, color=color, lw=1.4)
    with (out / "summary.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    axes[0].set_ylabel("Position error (m)")
    axes[0].legend(frameon=False)
    axes[1].set(xlabel="Time (s)", ylabel="Visual factors per window")
    for ax in axes:
        ax.grid(alpha=0.2)
        ax.margins(x=0)
    save_figure(fig, out, "windows.png", PROJECT / "report/figures", "c_window_comparison.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
