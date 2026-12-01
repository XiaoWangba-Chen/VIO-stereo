#!/usr/bin/env python3
"""Compare VINS stereo loop/no-loop and MSCKF trajectories on EuRoC ground truth."""

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from euroc_benchmark_metrics import (interpolate_quaternions, percentile,
                                     quat_multiply, relative_pose_errors,
                                     rmse, rotation_matrix_to_quat, umeyama,
                                     vector_rmse)


def numeric_rows(path, header=False):
    rows = []
    with Path(path).open(newline="") as stream:
        reader = csv.reader(stream)
        if header:
            next(reader)
        for row in reader:
            if row and not row[0].startswith("#"):
                rows.append([float(value) for value in row[:8]])
    return np.asarray(rows)


def first_numeric_column(path):
    values = []
    with Path(path).open(newline="") as stream:
        for row in csv.reader(stream):
            if row and not row[0].startswith("#"):
                values.append(float(row[0]))
    return np.asarray(values)


def load_vins(path):
    data = numeric_rows(path)
    data[:, 0] *= 1e-9
    # VINS output is timestamp, xyz, qw, qx, qy, qz.
    return data


def load_msckf(path):
    data = numeric_rows(path, header=True)
    data[:, 0] *= 1e-9
    # Recorder output is timestamp, xyz, qx, qy, qz, qw.
    data[:, 4:8] = data[:, [7, 4, 5, 6]]
    return data


def load_ground_truth(path):
    data = numeric_rows(path)
    data[:, 0] *= 1e-9
    return data


def truth_at(ground, timestamps):
    valid = (timestamps >= ground[0, 0]) & (timestamps <= ground[-1, 0])
    times = timestamps[valid]
    positions = np.column_stack([
        np.interp(times, ground[:, 0], ground[:, axis]) for axis in range(1, 4)
    ])
    quaternions = interpolate_quaternions(ground[:, 0], ground[:, 4:8], times)
    return valid, times, positions, quaternions


def evaluate(name, trajectory, ground, camera_start, camera_end):
    valid, times, truth_p, truth_q = truth_at(ground, trajectory[:, 0])
    estimate_p = trajectory[valid, 1:4]
    estimate_q = trajectory[valid, 4:8]
    aligned_p, rotation, _, _ = umeyama(estimate_p, truth_p, False)
    sim3_p, _, _, scale = umeyama(estimate_p, truth_p, True)
    alignment_q = rotation_matrix_to_quat(rotation)
    aligned_q = quat_multiply(np.broadcast_to(alignment_q, estimate_q.shape), estimate_q)
    translation_rpe, rotation_rpe = relative_pose_errors(
        times, aligned_p, aligned_q, truth_p, truth_q)
    errors = np.linalg.norm(aligned_p - truth_p, axis=1)
    steps = np.linalg.norm(np.diff(estimate_p, axis=0), axis=1)
    truth_steps = np.linalg.norm(np.diff(truth_p, axis=0), axis=1)
    metrics = {
        "name": name,
        "states": int(len(estimate_p)),
        "duration_s": float(times[-1] - times[0]),
        "coverage_percent": float(100.0 * (times[-1]-times[0]) / (camera_end-camera_start)),
        "initialization_latency_s": float(times[0] - camera_start),
        "ate_se3_rmse_m": vector_rmse(aligned_p - truth_p),
        "ate_se3_median_m": percentile(errors, 50),
        "ate_se3_p95_m": percentile(errors, 95),
        "ate_se3_max_m": float(np.max(errors)),
        "ate_sim3_rmse_m": vector_rmse(sim3_p - truth_p),
        "sim3_scale": float(scale),
        "rpe_translation_1s_rmse_m": rmse(translation_rpe),
        "rpe_translation_1s_p95_m": percentile(translation_rpe, 95),
        "rpe_rotation_1s_rmse_deg": float(np.degrees(rmse(rotation_rpe))),
        "path_length_m": float(np.sum(steps)),
        "sampled_gt_path_length_m": float(np.sum(truth_steps)),
        "aligned_final_position_error_m": float(errors[-1]),
        "trajectory_endpoint_distance_m": float(np.linalg.norm(estimate_p[-1]-estimate_p[0])),
        "sampled_gt_endpoint_distance_m": float(np.linalg.norm(truth_p[-1]-truth_p[0])),
        "all_finite": bool(np.all(np.isfinite(trajectory))),
    }
    return metrics, times, truth_p, aligned_p, errors


def set_equal_xy(axis):
    axis.set_aspect("equal", adjustable="datalim")
    axis.grid(True, alpha=0.3)
    axis.set_xlabel("x [m]")
    axis.set_ylabel("y [m]")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--vins-dir", type=Path, required=True)
    parser.add_argument("--msckf-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    ground = load_ground_truth(args.dataset / "mav0/state_groundtruth_estimate0/data.csv")
    camera = first_numeric_column(args.dataset / "mav0/cam0/data.csv") * 1e-9
    trajectories = {
        "VINS stereo, no loop": load_vins(args.vins_dir / "vins_result_no_loop.csv"),
        "VINS stereo, loop": load_vins(args.vins_dir / "vins_result_loop.csv"),
        "MSCKF (no loop module)": load_msckf(args.msckf_dir / "msckf_trajectory.csv"),
    }
    results, plots = {}, {}
    for name, trajectory in trajectories.items():
        evaluated = evaluate(name, trajectory, ground, camera[0], camera[-1])
        results[name] = evaluated[0]
        plots[name] = evaluated[1:]

    loop_stats = json.loads((args.vins_dir / "loop_statistics.json").read_text())
    loop_stats["candidate_to_geometry_percent"] = (
        100.0 * loop_stats["geometry_passed"] / loop_stats["candidate_loops"])
    loop_stats["geometry_to_graph_percent"] = (
        100.0 * loop_stats["constraints_added"] / loop_stats["geometry_passed"])
    output = {
        "dataset": "EuRoC MH_03_medium",
        "ground_truth": "mav0/state_groundtruth_estimate0/data.csv",
        "loop_statistics": loop_stats,
        "trajectory_metrics": results,
    }
    (args.output / "metrics.json").write_text(json.dumps(output, indent=2) + "\n")

    colors = {
        "VINS stereo, no loop": "#e66101",
        "VINS stereo, loop": "#1b9e77",
        "MSCKF (no loop module)": "#377eb8",
    }
    fig, axis = plt.subplots(figsize=(9, 7))
    gt_drawn = False
    for name, (_, truth_p, aligned_p, _) in plots.items():
        if not gt_drawn:
            axis.plot(truth_p[:, 0], truth_p[:, 1], color="black", lw=2.0,
                      label="EuRoC ground truth")
            gt_drawn = True
        axis.plot(aligned_p[:, 0], aligned_p[:, 1], color=colors[name], lw=1.2,
                  label=name)
    axis.set_title("MH_03 trajectory comparison — SE(3) aligned")
    set_equal_xy(axis)
    axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.output / "trajectories_xy.png", dpi=180)
    fig.savefig(args.output / "trajectories_xy.pdf")
    plt.close(fig)

    fig = plt.figure(figsize=(10, 7))
    axis = fig.add_subplot(111, projection="3d")
    gt_drawn = False
    for name, (_, truth_p, aligned_p, _) in plots.items():
        if not gt_drawn:
            axis.plot(*truth_p.T, color="black", lw=2.0, label="EuRoC ground truth")
            gt_drawn = True
        axis.plot(*aligned_p.T, color=colors[name], lw=1.0, label=name)
    axis.set(title="MH_03 trajectory comparison — 3D", xlabel="x [m]",
             ylabel="y [m]", zlabel="z [m]")
    axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.output / "trajectories_3d.png", dpi=180)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(10, 5))
    for name, (times, _, _, errors) in plots.items():
        axis.plot(times-times[0], errors, color=colors[name], lw=1.0, label=name)
    axis.set(title="MH_03 aligned absolute position error", xlabel="time [s]",
             ylabel="position error [m]")
    axis.grid(True, alpha=0.3)
    axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.output / "position_error.png", dpi=180)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(7, 4.5))
    labels = ["BoW candidates", "Geometry passed", "Graph constraints"]
    values = [loop_stats["candidate_loops"], loop_stats["geometry_passed"],
              loop_stats["constraints_added"]]
    bars = axis.bar(labels, values, color=["#7570b3", "#d95f02", "#1b9e77"])
    axis.bar_label(bars)
    axis.set(title="VINS loop-closure gate statistics", ylabel="count")
    axis.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(args.output / "loop_statistics.png", dpi=180)
    plt.close(fig)

    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
