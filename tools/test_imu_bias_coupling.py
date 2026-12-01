#!/usr/bin/env python3
"""Numerical and end-to-end regression tests; fixtures are synthetic, not VINS runs."""
import csv
import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

SPEC = importlib.util.spec_from_file_location("coupling", Path(__file__).with_name("analyze_imu_bias_coupling.py"))
M = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(M)


class CouplingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.epoch = 1403637132888318976
        self.ns = self.epoch + np.arange(21, dtype=np.int64) * 50_000_000
        self.gt_r = Rotation.from_euler("xyz", np.column_stack([
            np.linspace(-0.1, 0.2, 21), np.linspace(0.2, -0.1, 21), np.linspace(0.3, 0.7, 21)]))
        self.ref = np.array([-0.02, 0.12, 0.05])
        self.gt = self.root / "gt.csv"
        gt_ns = self.epoch + np.arange(201, dtype=np.int64) * 5_000_000
        dense = M.interpolate({"ns": self.ns, "rotation": self.gt_r}, gt_ns, self.epoch)["rotation"]
        names = ["#timestamp"] + ["p_RS_R_" + a + " [m]" for a in "xyz"] + ["q_RS_" + a + " []" for a in "wxyz"]
        names += ["v_RS_R_" + a for a in "xyz"] + ["b_w_RS_S_" + a for a in "xyz"] + ["b_a_RS_S_" + a + " [m s^-2]" for a in "xyz"]
        with self.gt.open("w") as stream:
            writer = csv.writer(stream)
            writer.writerow(names)
            for ns, q in zip(gt_ns, dense.as_quat()):
                writer.writerow([int(ns), 0, 0, 0, q[3], *q[:3], 0, 0, 0, 0.01, 0.02, 0.03, *self.ref])

    def tearDown(self):
        self.temp.cleanup()

    def write_run(self, name, rotation, ba, alignment=None):
        q = rotation.as_quat()
        g = np.array([0, 0, 9.81]) if alignment is None else alignment.inv().apply([0, 0, 9.81])
        rows = []
        for i, ns in enumerate(self.ns):
            row = {"timestamp_ns": int(ns), "image_timestamp_ns": int(ns) - 1234567,
                   "td_input_s": 0.001234567, "td_optimized_s": 0.009, "segment": 1,
                   "rotation_convention": "IMU_to_world", "q_w": q[i, 3],
                   "q_x": q[i, 0], "q_y": q[i, 1], "q_z": q[i, 2]}
            for prefix, value in (("ba", ba[i]), ("bg", np.zeros(3)), ("g_vins", g)):
                row.update({f"{prefix}_{axis}": value[j] for j, axis in enumerate("xyz")})
            row["solver_usable"] = 1
            rows.append(row)
        path = self.root / (name + ".csv")
        M.write_csv(path, rows)
        return path

    def args(self, *extra):
        return M.parser().parse_args(["--gt", str(self.gt), "--output", str(self.root / "out"), *extra])

    def test_yaw_alignment_and_tilt_preserved(self):
        a = Rotation.from_euler("z", 0.8)
        est = a.inv() * self.gt_r
        recovered = M.align_world(est, self.gt_r, np.array([0, 0, 9.81]), "yaw")
        np.testing.assert_allclose(recovered.as_matrix(), a.as_matrix(), atol=1e-12)
        tilted = Rotation.from_euler("x", 0.05) * est
        aligned = M.align_world(tilted, self.gt_r, np.array([0, 0, 9.81]), "yaw") * tilted
        self.assertGreater(np.mean((self.gt_r.inv() * aligned).magnitude()), 0.04)

    def test_general_world_transform_gravity_invariance(self):
        a = Rotation.from_euler("xyz", [0.4, -0.2, 0.8])
        est = a.inv() * self.gt_r
        recovered = M.align_world(est, self.gt_r, np.array([0, 0, 9.81]), "so3")
        np.testing.assert_allclose(recovered.as_matrix(), a.as_matrix(), atol=1e-12)
        gt_in_vins = a.inv() * self.gt_r
        gravity_vins = a.inv().apply([0, 0, 9.81])
        dg_vins = est.inv().apply(gravity_vins) - gt_in_vins.inv().apply(gravity_vins)
        dg_gt = (a * est).inv().apply([0, 0, 9.81]) - self.gt_r.inv().apply([0, 0, 9.81])
        np.testing.assert_allclose(dg_vins, dg_gt, atol=1e-12)

    def test_nanosecond_slerp_and_quaternion_sign(self):
        ns = np.array([self.epoch, self.epoch + 10], dtype=np.int64)
        q = Rotation.from_euler("z", [0, 1]).as_quat()
        q[1] *= -1
        interp = M.interpolate({"ns": ns, "rotation": Rotation.from_quat(q)}, ns[:1] + 5, self.epoch)
        self.assertAlmostEqual(interp["rotation"].as_rotvec()[0, 2], 0.5, places=12)
        loaded = M.load_gt(self.gt)
        self.assertEqual(loaded["ns"][0], self.epoch)

    def test_gap_and_segment_rejection(self):
        source = np.array([0, 5_000_000, 1_000_000_000], dtype=np.int64)
        np.testing.assert_array_equal(M.gap_mask(source, np.array([0, 5_000_000, 500_000_000, 1_000_000_000]), 0.02), [True, True, False, True])
        path = self.write_run("segments", self.gt_r, np.tile(self.ref, (21, 1)))
        table = M.read_table(path)
        rows = [{key: value[i] for key, value in table.items()} for i in range(21)]
        for row in rows[10:]:
            row["segment"] = 2
        M.write_csv(path, rows)
        with self.assertRaisesRegex(ValueError, "restart segments"):
            M.load_estimate(path)
        selected = M.load_estimate(path, 2)
        self.assertEqual(selected["ns"][0], self.ns[10])
        rows[-1]["timestamp_ns"] = int(rows[-1]["timestamp_ns"]) + 50
        M.write_csv(path, rows)
        with self.assertRaisesRegex(ValueError, "state timestamps disagree"):
            M.load_estimate(path, 2)

    def test_end_to_end_sign_consistency_multi_run(self):
        tilt = Rotation.from_euler("x", np.linspace(0.01, 0.06, 21))
        est = tilt * self.gt_r
        dg = est.inv().apply([0, 0, 9.81]) - self.gt_r.inv().apply([0, 0, 9.81])
        p1 = self.write_run("tilted", est, self.ref - dg)
        p2 = self.write_run("perfect", self.gt_r, np.tile(self.ref, (21, 1)))
        rows = M.analyze(self.args("--run", f"tilted={p1}", "--run", f"perfect={p2}", "--alignment", "identity"))
        self.assertGreater(rows[0]["attitude_rmse_deg"], 1)
        self.assertLess(rows[0]["consistency_residual_vector_rmse_m_s2"], 1e-12)
        self.assertAlmostEqual(rows[0]["consistency_cosine"], -1, places=12)
        self.assertAlmostEqual(rows[0]["consistency_expected_cosine"], 1, places=12)
        self.assertLess(rows[1]["attitude_rmse_deg"], 1e-12)
        self.assertEqual(rows[0]["samples"], rows[1]["samples"])
        self.assertEqual(rows[0]["reference_status"], "dataset_estimated_reference")
        for name in ("tilted_coupling.png", "perfect_samples.csv", "statistics.csv", "metadata.json", "comparison.png"):
            self.assertTrue((self.root / "out" / name).exists())

    def test_physical_gravity_consistency_sign(self):
        est = Rotation.from_euler("x", np.linspace(0.01, 0.06, 21)) * self.gt_r
        dg_physical = est.inv().apply([0, 0, -9.81]) - self.gt_r.inv().apply([0, 0, -9.81])
        path = self.write_run("physical", est, self.ref + dg_physical)
        rows = M.analyze(self.args("--run", f"physical={path}", "--alignment", "identity", "--gravity-convention", "physical"))
        self.assertEqual(rows[0]["coupling_expected_sign"], 1)
        self.assertLess(rows[0]["consistency_residual_vector_rmse_m_s2"], 1e-12)
        self.assertAlmostEqual(rows[0]["consistency_cosine"], 1, places=12)
        self.assertLess(rows[0]["gravity_definition_mismatch_rmse_m_s2"], 1e-12)

    def test_missing_reference_never_reports_bias_error(self):
        path = self.write_run("none", self.gt_r, np.tile(self.ref, (21, 1)))
        table = M.read_table(self.gt)
        rows = [{key: value[i] for key, value in table.items() if not key.startswith("b_a_")} for i in range(len(table["timestamp"]))]
        M.write_csv(self.gt, rows)
        rows = M.analyze(self.args("--run", f"none={path}"))
        self.assertEqual(rows[0]["reference_status"], "unavailable")
        self.assertTrue(np.isnan(rows[0]["ba_reference_error_vector_rmse_m_s2"]))
        self.assertTrue(np.isnan(rows[0]["consistency_cosine"]))

    def test_sensor_frame_confirmation(self):
        gt_dir = self.root / "mav0/state_groundtruth_estimate0"
        imu_dir = self.root / "mav0/imu0"
        gt_dir.mkdir(parents=True)
        imu_dir.mkdir()
        def metadata(rotation):
            transform = np.eye(4)
            transform[:3, :3] = rotation
            return "T_BS:\n  cols: 4\n  rows: 4\n  data: [" + ",".join(map(str, transform.ravel())) + "]\n"
        (gt_dir / "sensor.yaml").write_text(metadata(np.eye(3)))
        (imu_dir / "sensor.yaml").write_text(metadata(np.eye(3)))
        checked = M.sensor_metadata(gt_dir / "data.csv")
        self.assertEqual(checked["frame_check"], "matching_T_BS_rotations")
        (imu_dir / "sensor.yaml").write_text(metadata(Rotation.from_euler("z", 0.2).as_matrix()))
        with self.assertRaisesRegex(ValueError, "T_BS rotations differ"):
            M.sensor_metadata(gt_dir / "data.csv")

    def test_external_reference_provenance(self):
        path = self.write_run("calibrated", self.gt_r, np.tile(self.ref, (21, 1)))
        with self.assertRaisesRegex(ValueError, "reference-source"):
            M.analyze(self.args("--run", f"calibrated={path}", "--bias-reference", "constant", "--reference-ba", *map(str, self.ref)))
        ref_csv = self.root / "reference.csv"
        M.write_csv(ref_csv, [{"timestamp_ns": int(ns), **{f"ba_{axis}": self.ref[j] for j, axis in enumerate("xyz")}} for ns in self.ns])
        rows = M.analyze(self.args("--run", f"calibrated={path}", "--bias-reference", "csv", "--reference-csv", str(ref_csv),
                                   "--reference-source", "synthetic calibration fixture", "--reference-quality", "calibrated", "--max-gt-gap", "0.06"))
        self.assertEqual(rows[0]["reference_status"], "calibrated_reference")
        self.assertLess(rows[0]["ba_reference_error_vector_rmse_m_s2"], 1e-12)


if __name__ == "__main__":
    unittest.main()
