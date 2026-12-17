"""配对滑窗消融。在同一局部坐标系冻结视觉初值和观测，再分别关闭和开启 IMU。"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .tight_coupled import (
    DEFAULT_ITERATIONS, _imu_sample_windows, _initial_states, _observations_at_keyframes,
    _preintegrate_windows, _select_visual, _window_problem,
)
from .repeat_seeds import SEEDS, dataset, summarize, write_rows
from slam_platform import evaluate, load_sequence, write_tum
from track_visual.planar_geometry import compose, relative, rotation
from track_visual.visual_odometry import run_odometry

OUTPUT = Path(__file__).parent / "ablation"
ARMS = ("imu_off", "imu_on")


def solve_pair(camera, odometry, measurements, *, window=20, advance=10):
    times = odometry.times
    vo = odometry.poses
    tracks = _observations_at_keyframes(odometry.tracks, times)
    poses = {name: vo.copy() for name in ARMS}
    velocity = np.array([1., 0.])  # 开启 IMU 时，首帧机体系的给定速度
    diagnostics = []
    for begin in range(0, len(times) - 1, advance):
        end = min(begin + window, len(times))
        # 以本窗首帧为原点，避免任一组的历史漂移影响另一组的像素筛选。
        local_vo = np.array([relative(vo[begin], pose) for pose in vo[begin:end]])
        initial = _initial_states(times[begin:end], local_vo, 1.)
        records = {k: [(i - begin, uv) for i, uv in obs if begin <= i < end]
                   for k, obs in tracks.items()}
        points, pixels = _select_visual(camera, initial, records, {}, 8.)
        counts = np.bincount([i for i, _, _ in pixels], minlength=len(initial))
        row = dict(start_s=times[begin], end_s=times[end - 1], landmarks=len(points),
                   pixels=len(pixels), empty_frames=int((counts == 0).sum()),
                   one_point_frames=int((counts == 1).sum()))
        for name in ARMS:
            states = initial.copy()
            imu = []
            if name == "imu_on":
                states[0, 3:] = velocity
                imu = measurements[begin:end - 1]
            fitted, _, _, _, report = _window_problem(
                camera, states, imu, records, {}, selected_visual=(points, pixels),
                visual_gate_px=8., huber_px=3., iterations=DEFAULT_ITERATIONS,
            )
            # 各自拼接窗口。最后一窗保留至序列末尾，其余只提交前 advance 帧。
            anchor = poses[name][begin].copy()
            stop = end if end == len(times) else begin + advance + 1
            poses[name][begin:stop] = [compose(anchor, p[:3]) for p in fitted[:stop - begin]]
            if name == "imu_on" and end < len(times):
                nxt = fitted[advance]
                velocity = rotation(nxt[2]).T @ nxt[3:]
            row[name + "_converged"] = int(report.converged)
        diagnostics.append(row)
        if end == len(times):
            break
    return poses, diagnostics


def run_pair(seed):
    with TemporaryDirectory(dir=OUTPUT) as tmp:
        work = Path(tmp)
        data = dataset(seed, work)
        camera, odometry = run_odometry(data)
        seq = load_sequence(data)
        times = odometry.times
        imu = _preintegrate_windows(seq, times, _imu_sample_windows(seq, times))
        poses, windows = solve_pair(camera, odometry, imu)
        rows = []
        for name in ARMS:
            path = (OUTPUT if seed == 0 else work) / f"{name}.tum"
            write_tum(path, times, poses[name])
            metrics = evaluate(path, data / "gt.tum")
            rows.append(dict(seed=seed, name=name, ate=metrics.ate, rpe=metrics.rpe,
                             windows=len(windows), pixels=sum(w["pixels"] for w in windows),
                             converged=sum(w[name + "_converged"] for w in windows)))
        np.savez_compressed(OUTPUT / f"seed{seed}.npz", times=times, **poses)
        print(f"seed={seed} ATE off/on={rows[0]['ate']:.4f}/{rows[1]['ate']:.4f}", flush=True)
        return rows, [dict(seed=seed, **w) for w in windows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    OUTPUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        results = list(pool.map(run_pair, SEEDS))
    rows = [row for pair, _ in results for row in pair]
    write_rows(OUTPUT / "runs.csv", rows)
    write_rows(OUTPUT / "summary.csv", summarize(rows))
    write_rows(OUTPUT / "windows.csv", [w for _, windows in results for w in windows])


if __name__ == "__main__":
    main()
