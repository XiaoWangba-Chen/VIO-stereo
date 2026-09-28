#!/usr/bin/env python3
import importlib.util
import math
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

MODULE = Path(__file__).with_name("euroc_benchmark_metrics.py")
SPEC = importlib.util.spec_from_file_location("benchmark_metrics", str(MODULE))
METRICS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(METRICS)

RUNNER_SPEC = importlib.util.spec_from_file_location(
    "benchmark_runner", str(Path(__file__).with_name("run_euroc_benchmark.py")))
RUNNER = importlib.util.module_from_spec(RUNNER_SPEC)
RUNNER_SPEC.loader.exec_module(RUNNER)

EVALUATOR_SPEC = importlib.util.spec_from_file_location(
    "benchmark_evaluator", str(Path(__file__).with_name("evaluate_euroc_benchmark.py")))
EVALUATOR = importlib.util.module_from_spec(EVALUATOR_SPEC)
EVALUATOR_SPEC.loader.exec_module(EVALUATOR)


class BenchmarkMetricsTest(unittest.TestCase):
    def test_umeyama_recovers_rigid_transform(self):
        source = np.asarray([[0, 0, 0], [1, 0, 0], [0, 2, 0], [0, 0, 3]], dtype=float)
        rotation = np.asarray([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=float)
        target = (rotation @ source.T).T + [4, 5, 6]
        aligned, recovered, _, scale = METRICS.umeyama(source, target)
        np.testing.assert_allclose(aligned, target, atol=1e-10)
        np.testing.assert_allclose(recovered, rotation, atol=1e-10)
        self.assertAlmostEqual(scale, 1.0)

    def test_rotation_rpe(self):
        times = np.asarray([0.0, 1.0, 2.0])
        positions = np.zeros((3, 3))
        identity = np.tile([1.0, 0.0, 0.0, 0.0], (3, 1))
        _, errors = METRICS.relative_pose_errors(times, positions, identity,
                                                  positions, identity)
        np.testing.assert_allclose(errors, 0.0)

    def test_percentiles_ignore_nan(self):
        self.assertEqual(METRICS.percentile([1, 2, float("nan"), 3], 50), 2.0)

    def test_quaternion_interpolation(self):
        result = METRICS.interpolate_quaternions(
            [0.0, 2.0], [[1, 0, 0, 0], [0, 0, 0, 1]], [1.0])[0]
        self.assertAlmostEqual(abs(result[0]), math.sqrt(0.5), places=6)
        self.assertAlmostEqual(abs(result[3]), math.sqrt(0.5), places=6)

    def test_dropped_frames_never_negative(self):
        self.assertEqual(METRICS.dropped_frames(100, 97), 3)
        self.assertEqual(METRICS.dropped_frames(100, 101), 0)

    def test_process_tree_sampler_reads_current_process(self):
        self.assertIn(os.getpid(), RUNNER.descendants(os.getpid()))
        ticks, rss = RUNNER.process_stats(os.getpid())
        self.assertGreaterEqual(ticks, 0)
        self.assertGreater(rss, 0)

    def test_materialized_config_preserves_absolute_calibration(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "cam.yaml").write_text("calibration")
            source = root / "source.yaml"
            source.write_text('output_path: "/tmp/old/"\ncam0_calib: "cam.yaml"\n')
            destination = root / "run/config.yaml"
            destination.parent.mkdir()
            RUNNER.materialize_config(source, destination, destination.parent)
            text = destination.read_text()
            self.assertIn(str((root / "cam.yaml").resolve()), text)
            self.assertIn(str(destination.parent.resolve()), text)

    def test_materialized_config_applies_ablation_overrides(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.yaml"
            source.write_text('output_path: "/tmp/old/"\nstereo_use_geometry_weight: 1\n'
                              'stereo_use_depth_prior: 1\n')
            destination = root / "run/config.yaml"
            destination.parent.mkdir()
            RUNNER.materialize_config(
                source, destination, destination.parent,
                {"stereo_use_geometry_weight": "0", "stereo_use_depth_prior": "0"})
            text = destination.read_text()
            self.assertIn("stereo_use_geometry_weight: 0", text)
            self.assertIn("stereo_use_depth_prior: 0", text)

    def test_five_run_ablation_order_is_balanced_and_interleaved(self):
        order = RUNNER.ablation_order(5)
        self.assertEqual(order.count("baseline"), 5)
        self.assertEqual(order.count("weighted"), 5)
        self.assertEqual(order[:4], ["baseline", "weighted", "weighted", "baseline"])

    def test_nec_ablation_order_is_balanced_and_interleaved(self):
        order = RUNNER.ablation_order(3, "nec")
        self.assertEqual(order.count("baseline"), 3)
        self.assertEqual(order.count("nec"), 3)
        self.assertEqual(order[:4], ["baseline", "nec", "nec", "baseline"])

    def test_progressive_ablation_order_is_balanced_and_counterbalanced(self):
        groups = ("baseline", "grid", "on_demand", "imu")
        order = RUNNER.progressive_ablation_order(groups, 3)
        self.assertTrue(all(order.count(group) == 3 for group in groups))
        self.assertEqual(order[:8], list(groups) + list(reversed(groups)))

    def test_describe_includes_p99(self):
        result = EVALUATOR.describe("latency", range(1, 101))
        self.assertIn("latency_p99", result)
        self.assertAlmostEqual(result["latency_p99"], 99.01)

    def test_ablation_summary_contains_iqr(self):
        rows = [{"mode": mode, "run": f"run_{index}", "metric": value}
                for mode, values in (("baseline", (1.0, 2.0, 3.0)),
                                     ("weighted", (0.5, 1.0, 1.5)))
                for index, value in enumerate(values)]
        summary = EVALUATOR.summarize(rows, ("baseline", "weighted"))
        self.assertTrue(all("iqr" in row for row in summary))

    def test_collected_tree_is_made_host_writable(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "output"
            child = root / "group" / "status.json"
            child.parent.mkdir(parents=True)
            child.write_text("{}")
            RUNNER.make_tree_user_writable(root)
            self.assertEqual(root.stat().st_mode & 0o777, 0o777)
            self.assertEqual(child.stat().st_mode & 0o777, 0o666)

    def test_progressive_runs_keep_resets_as_measured_outcomes(self):
        source = Path(RUNNER.__file__).read_text()
        self.assertNotIn('raise RuntimeError("estimator rebooted")', source)


if __name__ == "__main__":
    unittest.main()
