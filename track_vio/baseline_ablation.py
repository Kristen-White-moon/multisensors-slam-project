"""先逐帧验证 B 的两条视觉基线，再用同一批视觉因子做 IMU 消融。"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .dense_vio import VisualData
from .repeat_seeds import PROJECT, SEEDS, dataset, summarize, write_rows
from .tight_coupled import _imu_sample_windows, _preintegrate_windows
from .visual_imu_ba import replay, visual_windows
from slam_platform import evaluate, load_sequence, read_tum, wrap_angle, write_tum
from track_visual.loop_closure import close_loops, optimize_graph
from track_visual.run_slam import run_slam
from track_visual.visual_odometry import run_odometry

OUTPUT = Path(__file__).parent / "baseline_ablation"
PAIRS = (("ba_off", "ba_on"), ("loop_off", "loop_on"))


@dataclass
class Trial(VisualData):
    seed: int
    path: Path
    checks: list


def compare(times, poses, reference_times, reference):
    np.testing.assert_array_equal(times, reference_times)
    dxy = np.linalg.norm(poses[:, :2] - reference[:, :2], axis=1)
    dyaw = np.abs(wrap_angle(poses[:, 2] - reference[:, 2]))
    if not (dxy.max() <= 1e-9 and dyaw.max() <= 1e-9):
        raise ValueError(f"与 B 基线不一致，最大位置差 {dxy.max()} m，最大航向差 {dyaw.max()} rad")
    return dict(frames=len(times), max_xy_m=dxy.max(), max_yaw_rad=dyaw.max())


def verify_one(args):
    seed, work = args
    path = dataset(seed, work)
    camera, vo = run_odometry(path)
    local, indices, windows = visual_windows(camera, vo)
    loop, nodes, edges, _ = close_loops(camera, vo, local)
    checks = []
    for use_loop, poses in [(False, local), (True, loop)]:
        ref = run_slam(path, use_loop=use_loop)
        diff = compare(vo.times, poses, ref.times, ref.poses)
        checks.append(dict(seed=seed, reference="run_slam", loop=int(use_loop), **diff))
    if seed == 0:
        saved = read_tum(PROJECT / "track_visual" / "est.tum")
        checks.append(dict(seed=seed, reference="est.tum", loop=1, **compare(vo.times, loop, *saved)))
    print(f"seed={seed} verified {len(vo.times)} poses x 2, edges={len(edges)}", flush=True)
    return Trial(vo.times, vo.poses, indices, windows, nodes, edges, local, loop, vo, seed, path, checks)


def measure(trial):
    t = trial
    sample_times = t.times[t.indices]
    sequence = load_sequence(t.path)
    samples = _imu_sample_windows(sequence, sample_times)
    preint = _preintegrate_windows(sequence, sample_times, samples)
    on, reports = replay(t.raw, t.indices, t.windows, preint)
    camera = t.windows[0][1].camera
    # 同一份视觉回环边及其相对位姿、权重。顺序边由各组局部解生成。
    def fixed_loop(poses):
        return optimize_graph(camera, t.times, poses, t.nodes, t.edges)[0] if t.edges else poses

    loop_on = fixed_loop(on)
    # 另跑完整检测流程，单列新轨迹改变回环关联的影响。
    cam, vo = run_odometry(t.path)
    redetected, _, new_edges, _ = close_loops(cam, vo, on)
    # 在相同的视觉问题上同时延长两组的迭代预算，保留原始 7 次结果。
    off50, visual_reports = replay(t.raw, t.indices, t.windows, iterations=50)
    on50, imu_reports = replay(t.raw, t.indices, t.windows, preint, iterations=50)
    trajectories = dict(ba_off=t.local, ba_on=on, loop_off=t.loop,
                        loop_on=loop_on, loop_redetect=redetected,
                        ba_off50=off50, ba_on50=on50,
                        loop_off50=fixed_loop(off50), loop_on50=fixed_loop(on50))
    windows = []
    for (_, problem, off), active, v50, i50 in zip(
            t.windows, reports, visual_reports, imu_reports, strict=True):
        windows.append(dict(
            seed=t.seed, start_s=problem.timestamps[0], end_s=problem.timestamps[-1],
            pixels=sum(f.kind == "cam_px" for f in problem.factors),
            between=sum(f.kind == "between" for f in problem.factors),
            imu=len(problem.poses) - 1, off_converged=int(off.converged),
            on_converged=int(active.converged), off_iters=off.iters, on_iters=active.iters,
            off50_converged=int(v50.converged), on50_converged=int(i50.converged),
            off50_iters=v50.iters, on50_iters=i50.iters,
        ))
    rows = []
    with TemporaryDirectory(dir=OUTPUT) as tmp:
        for name, poses in trajectories.items():
            target = (OUTPUT if t.seed == 0 else Path(tmp)) / f"{name}.tum"
            write_tum(target, t.times, poses)
            scores = evaluate(target, t.path / "gt.tum")
            edges = new_edges if name == "loop_redetect" else t.edges if name.startswith("loop") else []
            rows.append(dict(seed=t.seed, name=name, ate=scores.ate, rpe=scores.rpe,
                             frames=len(poses), loop_edges=len(edges)))
    np.savez_compressed(OUTPUT / f"seed{t.seed}.npz", times=t.times, **trajectories)
    print(f"seed={t.seed} ATE {[round(r['ate'], 4) for r in rows]}", flush=True)
    return rows, windows


def paired_changes(rows):
    results = []
    for first, second in (*PAIRS, ("loop_off", "loop_redetect"),
                          ("ba_off50", "ba_on50"), ("loop_off50", "loop_on50")):
        for metric in ("ate", "rpe"):
            by_key = {(r["seed"], r["name"]): r[metric] for r in rows}
            off = np.array([by_key[s, first] for s in SEEDS])
            on = np.array([by_key[s, second] for s in SEEDS])
            results.append(dict(baseline=first, method=second, metric=metric,
                                mean_delta_m=(on-off).mean(), reduction_pct=100*(1-on.mean()/off.mean()),
                                improved=int((on < off).sum()), n=len(off)))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    OUTPUT.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=OUTPUT) as work, ProcessPoolExecutor(max_workers=args.jobs) as pool:
        trials = list(pool.map(verify_one, [(seed, Path(work)) for seed in SEEDS]))
        write_rows(OUTPUT / "verification.csv", [r for trial in trials for r in trial.checks])
        if args.verify_only:
            return
        print("Both visual baselines verified for all seeds. Enabling IMU.", flush=True)
        results = list(pool.map(measure, trials))
    rows = [r for group, _ in results for r in group]
    write_rows(OUTPUT / "runs.csv", rows)
    write_rows(OUTPUT / "summary.csv", summarize(rows))
    write_rows(OUTPUT / "changes.csv", paired_changes(rows))
    write_rows(OUTPUT / "windows.csv", [w for _, windows in results for w in windows])


if __name__ == "__main__":
    main()
