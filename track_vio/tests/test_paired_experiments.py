"""配对实验的控制变量、时钟及统计口径。"""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from track_vio import imu_ablation as ab
from track_vio.repeat_seeds import PROJECT, summarize
from track_vio.tight_coupled import _window_problem
from track_visual.lsq import least_squares


class PairedExperimentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = PROJECT / "data" / "loop_seed0"
        seq = ab.load_sequence(path)
        cls.camera, vo = ab.run_odometry(path)
        # 32 帧包含两个完整窗口和一个尾窗。
        cls.vo = SimpleNamespace(times=vo.times[:32], poses=vo.poses[:32], tracks=vo.tracks)
        samples = ab._imu_sample_windows(seq, cls.vo.times)
        cls.imu = ab._preintegrate_windows(seq, cls.vo.times, samples)
        cls.shifted = ab._preintegrate_windows(seq, cls.vo.times, samples, gyro_bias=0.1)

    def test_paired_visual_inputs_and_no_inertial_leakage(self):
        with patch.object(ab, "_window_problem", wraps=_window_problem) as solve:
            pair, diagnostics = ab.solve_pair(self.camera, self.vo, self.imu)
        self.assertEqual(len(diagnostics), 3)
        self.assertEqual(diagnostics[-1]["end_s"], self.vo.times[-1])
        self.assertEqual(solve.call_count, 6)
        for off, on in zip(solve.call_args_list[::2], solve.call_args_list[1::2]):
            off_points, off_pixels = off.kwargs["selected_visual"]
            on_points, on_pixels = on.kwargs["selected_visual"]
            self.assertIs(off_points, on_points)
            self.assertIs(off_pixels, on_pixels)
            np.testing.assert_array_equal(off.args[1][:, :3], on.args[1][:, :3])
            self.assertEqual(len(off.args[2]), 0)
            self.assertEqual(len(on.args[2]), len(on.args[1]) - 1)
        changed, _ = ab.solve_pair(self.camera, self.vo, self.shifted)
        np.testing.assert_array_equal(pair["imu_off"], changed["imu_off"])
        self.assertGreater(np.max(np.abs(pair["imu_on"] - changed["imu_on"])), 1e-4)
        for poses in pair.values():
            self.assertEqual(poses.shape, self.vo.poses.shape)
            np.testing.assert_allclose(poses[0], self.vo.poses[0], atol=1e-12)

    def test_unobserved_pose_keeps_visual_initialization(self):
        states = np.array([[0., 0., 0., 1., 0.], [0.1, 0., 0., 1., 0.]])
        with patch("track_vio.tight_coupled.least_squares", wraps=least_squares) as solve:
            fitted, _, _, n, _ = _window_problem(
                self.camera, states, [], {}, {}, visual_gate_px=8., huber_px=3., iterations=20)
        self.assertEqual(len(solve.call_args.args[1]), 3)
        self.assertEqual(n, 0)
        np.testing.assert_array_equal(fitted, states)

    def test_sample_standard_deviation(self):
        rows = [dict(name="off", ate=1., rpe=0.2), dict(name="off", ate=3., rpe=0.4)]
        group, = summarize(rows)
        self.assertEqual(group["n"], 2)
        self.assertEqual(group["ate_mean"], 2.)
        self.assertAlmostEqual(group["rpe_sd"], np.sqrt(0.02))
