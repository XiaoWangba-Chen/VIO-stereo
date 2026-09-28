#!/usr/bin/env python3
"""Evaluate all successful runs produced by run_euroc_benchmark.py."""

import argparse
import csv
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from euroc_benchmark_metrics import (interpolate_quaternions, percentile,
                                     quat_multiply, read_numeric_csv,
                                     relative_pose_errors, rmse,
                                     rotation_matrix_to_quat, umeyama,
                                     vector_rmse)


def dict_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def finite(values):
    return [float(value) for value in values if value not in (None, "") and math.isfinite(float(value))]


def describe(prefix, values):
    values = finite(values)
    if not values:
        return {prefix + suffix: float("nan") for suffix in
                ("_mean", "_p50", "_p90", "_p95", "_p99", "_max")}
    return {prefix + "_mean": float(np.mean(values)),
            prefix + "_p50": percentile(values, 50),
            prefix + "_p90": percentile(values, 90),
            prefix + "_p95": percentile(values, 95),
            prefix + "_p99": percentile(values, 99),
            prefix + "_max": max(values)}


def read_trajectory(path):
    data = read_numeric_csv(path, tuple(range(8)))
    if data.ndim != 2 or data.shape[1] != 8 or len(data) < 2:
        raise ValueError("trajectory has fewer than two valid poses")
    if np.any(np.diff(data[:, 0]) <= 0):
        raise ValueError("trajectory timestamps are not strictly increasing")
    data[:, 0] /= 1e9
    data[:, 4:8] = data[:, [4, 5, 6, 7]]  # already qw,qx,qy,qz
    return data


def ground_truth_at(dataset, timestamps):
    ground = read_numeric_csv(dataset / "mav0/state_groundtruth_estimate0/data.csv", tuple(range(8)))
    ground[:, 0] /= 1e9
    valid = (timestamps >= ground[0, 0]) & (timestamps <= ground[-1, 0])
    selected = timestamps[valid]
    positions = np.column_stack([np.interp(selected, ground[:, 0], ground[:, axis]) for axis in range(1, 4)])
    quaternions = interpolate_quaternions(ground[:, 0], ground[:, 4:8], selected)
    return valid, selected, positions, quaternions


def resource_metrics(path):
    rows = dict_rows(path)
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["group"]].append(row)
    metrics = {}
    for name in ("feature_tracker", "vins_estimator", "roscore", "player"):
        entries = grouped.get(name, [])
        metrics.update(describe(name + "_cpu_percent", [row["cpu_percent"] for row in entries]))
        rss_mib = [float(row["rss_bytes"]) / 1048576.0 for row in entries]
        metrics.update(describe(name + "_rss_mib", rss_mib))
        if len(entries) > 1:
            elapsed = np.asarray([float(row["elapsed_s"]) for row in entries])
            cpu = np.asarray([float(row["cpu_percent"]) for row in entries])
            metrics[name + "_cpu_core_seconds"] = float(np.trapz(cpu / 100.0, elapsed))
        else:
            metrics[name + "_cpu_core_seconds"] = float("nan")
    core_names = ("feature_tracker", "vins_estimator", "roscore")
    metrics["vins_cpu_core_seconds"] = sum(metrics[name + "_cpu_core_seconds"] for name in core_names)
    # Samples are emitted consecutively for each group, so index alignment is deterministic.
    count = min((len(grouped.get(name, [])) for name in core_names), default=0)
    total_cpu, total_rss = [], []
    for index in range(count):
        total_cpu.append(sum(float(grouped[name][index]["cpu_percent"]) for name in core_names))
        total_rss.append(sum(float(grouped[name][index]["rss_bytes"]) for name in core_names) / 1048576.0)
    metrics.update(describe("vins_cpu_percent", total_cpu))
    metrics.update(describe("vins_rss_mib", total_rss))
    return metrics


def parse_final_sync(text):
    match = re.search(r"FINAL stereo sync: left=(\d+) right=(\d+) paired=(\d+) "
                      r"left_unpaired=(\d+) right_unpaired=(\d+) out_of_order=(\d+) "
                      r"overflow=(\d+) restarts=(\d+) max_queue=(\d+)", text)
    names = ("left_input", "right_input", "stereo_pairs", "left_unpaired", "right_unpaired",
             "out_of_order", "sync_overflow", "tracker_restarts", "stereo_sync_queue_max")
    return dict(zip(names, map(int, match.groups()))) if match else {}


def evaluate_run(dataset, group, run_dir, is_stereo=None):
    if is_stereo is None:
        is_stereo = group == "stereo"
    estimator_log = (run_dir / "vins_estimator.log").read_text(errors="ignore")
    reboot_count = estimator_log.count("system reboot!")
    trajectory = read_trajectory(run_dir / "vins_result_no_loop.csv")
    trajectory_states_total = len(trajectory)
    trajectory_segment_start = 0
    # A reboot starts a new local map but VINS appends it to the same output file.
    # Comparing two coordinate systems with one SE(3) fit is invalid, so evaluate
    # the final stable segment while reporting the reboot separately.
    if reboot_count and len(trajectory) > 2:
        steps = np.linalg.norm(np.diff(trajectory[:, 1:4], axis=0), axis=1)
        trajectory_segment_start = int(np.argmax(steps)) + 1
        trajectory = trajectory[trajectory_segment_start:]
    valid, timestamps, truth_p, truth_q = ground_truth_at(dataset, trajectory[:, 0])
    estimate_p, estimate_q = trajectory[valid, 1:4], trajectory[valid, 4:8]
    aligned_p, align_rotation, _, _ = umeyama(estimate_p, truth_p, False)
    sim3_p, _, _, sim3_scale = umeyama(estimate_p, truth_p, True)
    align_q = rotation_matrix_to_quat(align_rotation)
    aligned_q = quat_multiply(np.broadcast_to(align_q, estimate_q.shape), estimate_q)
    translation_rpe, rotation_rpe = relative_pose_errors(
        timestamps, aligned_p, aligned_q, truth_p, truth_q)

    camera = read_numeric_csv(dataset / "mav0/cam0/data.csv", (0,))[:, 0] / 1e9
    right_camera = read_numeric_csv(dataset / "mav0/cam1/data.csv", (0,))[:, 0]
    imu_input = read_numeric_csv(dataset / "mav0/imu0/data.csv", (0,))[:, 0]
    feature_rows = dict_rows(run_dir / "feature_timing.csv")
    backend_rows = dict_rows(run_dir / "backend_timing.csv")
    published = {row["timestamp_ns"]: row for row in feature_rows if row["estimator_published"] == "1"}
    backend_by_stamp = {row["timestamp_ns"]: row for row in backend_rows}
    joined = [(published[stamp], backend_by_stamp[stamp]) for stamp in published.keys() & backend_by_stamp.keys()]
    end_to_end = [(float(back["backend_finish_monotonic_ns"]) - float(front["frame_start_monotonic_ns"])) / 1e6
                  for front, back in joined]
    keyframe_lag = [(float(back["backend_finish_monotonic_ns"]) - float(front["frame_start_monotonic_ns"])) / 1e6
                    for front, back in joined if back["keyframe"] == "1"]
    processing_ms = []
    for front, back in joined:
        stereo_ms = max(0.0, float(front["stereo_matching_ms"] or 0.0))
        processing_ms.append(float(front["feature_tracking_ms"]) + stereo_ms +
                             float(back["backend_total_ms"]))
    optimized_rows = [row for row in backend_rows
                      if row["optimization_ms"] not in (None, "") and
                      ("ceres_iterations" not in row or int(row["ceres_iterations"] or 0) > 0)]
    tracker_log = (run_dir / "feature_tracker.log").read_text(errors="ignore")
    missing_backend = max(0, len(published) - len(backend_rows))
    startup_skipped = min(1, missing_backend)  # estimator intentionally discards its first feature message
    metrics = {
        "mode": group,
        "run": run_dir.name,
        "success": 1,
        "states": len(estimate_p),
        "trajectory_states_total": trajectory_states_total,
        "trajectory_segment_start": trajectory_segment_start,
        "trajectory_rate_hz": (len(estimate_p) - 1) / (timestamps[-1] - timestamps[0]),
        "coverage_percent": 100.0 * (timestamps[-1] - timestamps[0]) / (camera[-1] - camera[0]),
        "init_latency_s": timestamps[0] - camera[0],
        "ate_se3_rmse_m": vector_rmse(aligned_p - truth_p),
        "ate_sim3_rmse_m": vector_rmse(sim3_p - truth_p),
        "sim3_scale": sim3_scale,
        "rpe_translation_1s_rmse_m": rmse(translation_rpe),
        "rpe_translation_1s_median_m": percentile(translation_rpe, 50),
        "rpe_translation_1s_p95_m": percentile(translation_rpe, 95),
        "rpe_rotation_1s_rmse_rad": rmse(rotation_rpe),
        "rpe_rotation_1s_median_rad": percentile(rotation_rpe, 50),
        "rpe_rotation_1s_p95_rad": percentile(rotation_rpe, 95),
        "initializations": estimator_log.count("Initialization finish!"),
        "failures": estimator_log.count("failure detection!"),
        "reboots": reboot_count,
        "feature_frames": len(feature_rows),
        "cam0_input": len(camera),
        "cam1_input": len(right_camera) if is_stereo else 0,
        "imu_input": len(imu_input),
        "feature_published": len(published),
        "backend_processed": len(backend_rows),
        "startup_skipped_frames": startup_skipped,
        "dropped_frames": missing_backend - startup_skipped,
        "keyframes": sum(row["keyframe"] == "1" for row in backend_rows),
        "keyframe_rate_percent": 100.0 * sum(row["keyframe"] == "1" for row in backend_rows) / len(backend_rows),
        "window_size_max": max(int(row["window_states"]) for row in backend_rows),
        "stereo_queue_depth_max": max(int(row["stereo_queue_depth"]) for row in feature_rows),
        "initialization_success": int(estimator_log.count("Initialization finish!") > 0),
    }
    metrics.update(parse_final_sync(tracker_log))
    metrics.update(describe("feature_tracking_ms", [row["feature_tracking_ms"] for row in feature_rows]))
    stereo_invoked = [row["stereo_matching_ms"] for row in feature_rows
                      if row["stereo_matching_ms"] not in (None, "") and
                      float(row["stereo_matching_ms"]) >= 0.0]
    stereo_per_frame = [max(0.0, float(row["stereo_matching_ms"] or -1.0))
                        for row in feature_rows]
    metrics.update(describe("stereo_matching_ms", stereo_per_frame))
    metrics.update(describe("stereo_matching_invoked_ms", stereo_invoked))
    metrics.update(describe("optimization_ms", [row["optimization_ms"] for row in backend_rows]))
    metrics.update(describe("marginalization_ms", [row["marginalization_ms"] for row in backend_rows]))
    metrics.update(describe("backend_total_ms", [row["backend_total_ms"] for row in backend_rows]))
    metrics.update(describe("end_to_end_latency_ms", end_to_end))
    metrics.update(describe("processing_capacity_fps", [1000.0 / value for value in processing_ms if value > 0.0]))
    metrics.update(describe("keyframe_backend_lag_ms", keyframe_lag))
    metrics.update(describe("imu_span_s", [row["imu_span_s"] for row in backend_rows]))
    for column in ("stereo_candidates", "grid_occupied_cells", "grid_entropy",
                   "quality_rejected", "imu_prediction_used", "stereo_accepted"):
        if feature_rows and column in feature_rows[0]:
            metrics.update(describe(column, [row[column] for row in feature_rows]))
    published_feature_rows = [row for row in feature_rows if row["estimator_published"] == "1"]
    for column in ("active_tracks", "mean_track_age"):
        if published_feature_rows and column in published_feature_rows[0]:
            metrics.update(describe(column, [row[column] for row in published_feature_rows]))
    accepted_stereo_rows = [row for row in feature_rows
                            if float(row.get("stereo_accepted", 0) or 0) > 0]
    for column in ("stereo_epipolar_mean", "stereo_fb_mean"):
        if accepted_stereo_rows and column in accepted_stereo_rows[0]:
            metrics.update(describe(column, [row[column] for row in accepted_stereo_rows]))
    if feature_rows and "full_stereo_refresh" in feature_rows[0]:
        metrics["full_stereo_refreshes"] = sum(
            row["full_stereo_refresh"] == "1" for row in feature_rows)
    ratio_specs = (("ransac_inlier_ratio", "ransac_inliers", "ransac_input"),
                   ("klt_survival_ratio", "klt_survived", "klt_input"),
                   ("stereo_acceptance_ratio", "stereo_accepted", "stereo_candidates"),
                   ("right_participation_ratio", "stereo_candidates", "active_tracks"))
    for name, numerator, denominator in ratio_specs:
        source_rows = published_feature_rows if name == "ransac_inlier_ratio" else feature_rows
        values = [float(row[numerator]) / float(row[denominator])
                  for row in source_rows if float(row.get(denominator, 0) or 0) > 0]
        metrics.update(describe(name, values))
    if backend_rows and "quality_pruned" in backend_rows[0]:
        metrics["quality_pruned_total"] = sum(int(row["quality_pruned"]) for row in backend_rows)
    for column in ("optimized_features", "left_visual_residuals", "right_visual_residuals",
                   "ceres_iterations", "ceres_initial_cost", "ceres_final_cost"):
        if optimized_rows and column in optimized_rows[0]:
            metrics.update(describe(column, [row[column] for row in optimized_rows]))
    if optimized_rows and "solver_usable" in optimized_rows[0]:
        metrics["solver_failures"] = sum(row["solver_usable"] != "1" for row in optimized_rows)
        reductions = [(float(row["ceres_initial_cost"]) - float(row["ceres_final_cost"])) /
                      max(abs(float(row["ceres_initial_cost"])), 1e-12)
                      for row in optimized_rows]
        metrics.update(describe("ceres_cost_reduction_ratio", reductions))
    metrics.update(resource_metrics(run_dir / "resources.csv"))
    # VINS intentionally publishes only after initialization. A post-reboot
    # segment also has lower coverage and therefore remains an integrity failure.
    integrity = (metrics["coverage_percent"] >= 97.0 and metrics["reboots"] == 0 and
                 metrics["failures"] == 0 and metrics["dropped_frames"] == 0)
    if is_stereo:
        expected_pairs = len(read_numeric_csv(dataset / "mav0/cam0/data.csv", (0,)))
        integrity = integrity and metrics.get("stereo_pairs", 0) == expected_pairs
    metrics["integrity_pass"] = int(integrity)
    metrics["realtime_pass"] = int(metrics["end_to_end_latency_ms_p95"] <= 100.0)
    aligned_csv = run_dir / "aligned_trajectory.csv"
    with aligned_csv.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("timestamp_s", "gt_x", "gt_y", "gt_z", "aligned_x", "aligned_y", "aligned_z"))
        writer.writerows(np.column_stack((timestamps, truth_p, aligned_p)))
    return metrics, (truth_p, aligned_p)


def write_csv(path, rows):
    keys = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows, groups):
    result = []
    identity = {"mode", "run"}
    for mode in groups:
        selected = [row for row in rows if row["mode"] == mode]
        for metric in rows[0]:
            if metric in identity:
                continue
            values = finite(row.get(metric) for row in selected)
            if not values:
                continue
            q25, q75 = percentile(values, 25), percentile(values, 75)
            result.append({"mode": mode, "metric": metric, "median": percentile(values, 50),
                           "q25": q25, "q75": q75, "iqr": q75 - q25,
                           "min": min(values), "max": max(values),
                           "p90": percentile(values, 90), "p95": percentile(values, 95)})
    return result


def classify_conclusion(rows, groups):
    baseline, candidate = groups
    key = ("ate_se3_rmse_m", "rpe_translation_1s_rmse_m")
    medians = {group: {metric: percentile([row[metric] for row in rows if row["mode"] == group], 50)
                       for metric in key} for group in groups}
    candidate_wins = sum(medians[candidate][metric] < medians[baseline][metric] for metric in key)
    paired_wins = []
    for metric in key:
        left = sorted((row for row in rows if row["mode"] == baseline), key=lambda row: row["run"])
        right = sorted((row for row in rows if row["mode"] == candidate), key=lambda row: row["run"])
        paired_wins.append(sum(b[metric] > c[metric] for b, c in zip(left, right)))
    integrity_ok = all(row["integrity_pass"] for row in rows if row["mode"] == candidate)
    if candidate_wins == 2 and all(wins > len(rows) / len(groups) / 2 for wins in paired_wins) and integrity_ok:
        return "明确改善"
    if candidate_wins == 0 or not integrity_ok:
        return "无收益/退化"
    return "收益混合"


def write_comparison(path, rows, groups):
    important = ("ate_se3_rmse_m", "rpe_translation_1s_rmse_m", "rpe_rotation_1s_rmse_rad",
                 "feature_tracking_ms_p50", "stereo_matching_ms_p50", "optimization_ms_p50",
                 "end_to_end_latency_ms_p95", "vins_cpu_percent_mean", "vins_rss_mib_max",
                 "keyframe_rate_percent", "imu_span_s_p95", "dropped_frames")
    lines = ["# Stereo frontend comparison", "",
             "| Group | " + " | ".join(important) + " |",
             "|---|" + "---:|" * len(important)]
    for group in groups:
        cells = []
        for key in important:
            values = [row[key] for row in rows if row["mode"] == group]
            median = percentile(values, 50)
            iqr = percentile(values, 75) - percentile(values, 25)
            cells.append(f"{median:.6g} ({iqr:.3g})")
        lines.append(f"| {group} | " + " | ".join(cells) + " |")
    lines += ["", "## Per-run accuracy", "",
              "| Group | Run | ATE SE(3) RMSE [m] | RPE trans. RMSE [m] | RPE rot. RMSE [rad] | Sim(3) scale | Integrity |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| {row['mode']} | {row['run']} | {row['ate_se3_rmse_m']:.6g} | "
                     f"{row['rpe_translation_1s_rmse_m']:.6g} | {row['rpe_rotation_1s_rmse_rad']:.6g} | "
                     f"{row['sim3_scale']:.6g} | {row['integrity_pass']} |")
    if tuple(groups) == ("baseline", "weighted"):
        lines += ["", "## Conclusion", "", f"**{classify_conclusion(rows, groups)}** on MH_03_medium.",
                  "This is a single-sequence empirical result and is not a claim of general improvement."]
    lines += ["", "Integrity: %d/%d runs passed; real-time reference (P95 <= 100 ms): %d/%d runs passed." %
              (sum(row["integrity_pass"] for row in rows), len(rows),
               sum(row["realtime_pass"] for row in rows), len(rows)), ""]
    path.write_text("\n".join(lines))


def plot_results(output, rows, trajectories, groups):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    palette = ("tab:orange", "tab:blue", "tab:green", "tab:red")
    colors = {group: palette[index % len(palette)] for index, group in enumerate(groups)}
    for mode, run, truth, aligned in trajectories:
        axes[0].plot(aligned[:, 0], aligned[:, 1], color=colors[mode], alpha=0.55, label=f"{mode}/{run}")
        axes[1].plot(aligned[:, 0], aligned[:, 2], color=colors[mode], alpha=0.55, label=f"{mode}/{run}")
    truth = trajectories[0][2]
    axes[0].plot(truth[:, 0], truth[:, 1], "k--", label="ground truth")
    axes[1].plot(truth[:, 0], truth[:, 2], "k--", label="ground truth")
    for axis, ylabel in zip(axes, ("y [m]", "z [m]")):
        axis.set_xlabel("x [m]"); axis.set_ylabel(ylabel); axis.grid(alpha=.25); axis.axis("equal")
    axes[0].legend(fontsize=7)
    figure.tight_layout(); figure.savefig(output / "trajectory_comparison.png", dpi=160); plt.close(figure)

    names = ("ate_se3_rmse_m", "end_to_end_latency_ms_p95", "vins_cpu_percent_mean", "vins_rss_mib_max")
    figure, axes = plt.subplots(2, 2, figsize=(10, 7))
    for axis, name in zip(axes.flat, names):
        values = [[row[name] for row in rows if row["mode"] == mode] for mode in groups]
        axis.boxplot(values, labels=groups); axis.set_title(name); axis.grid(axis="y", alpha=.25)
    figure.tight_layout(); figure.savefig(output / "metric_distributions.png", dpi=160); plt.close(figure)

    figure, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    for mode in groups:
        for run_dir in sorted((output / mode).glob("run_*")):
            resource_rows = dict_rows(run_dir / "resources.csv")
            resource_groups = defaultdict(list)
            for row in resource_rows:
                if row["group"] in ("feature_tracker", "vins_estimator", "roscore"):
                    resource_groups[row["group"]].append(row)
            count = min((len(value) for value in resource_groups.values()), default=0)
            elapsed, cpu, rss = [], [], []
            for index in range(count):
                batch = [resource_groups[name][index] for name in ("feature_tracker", "vins_estimator", "roscore")]
                elapsed.append(float(batch[0]["elapsed_s"]))
                cpu.append(sum(float(row["cpu_percent"]) for row in batch))
                rss.append(sum(float(row["rss_bytes"]) for row in batch) / 1048576.0)
            label = f"{mode}/{run_dir.name}"
            axes[0].plot(elapsed, cpu, alpha=.65, label=label)
            axes[1].plot(elapsed, rss, alpha=.65, label=label)
    axes[0].set_ylabel("VINS CPU [%]"); axes[1].set_ylabel("VINS RSS [MiB]")
    axes[1].set_xlabel("elapsed [s]")
    for axis in axes: axis.grid(alpha=.25)
    axes[0].legend(fontsize=7, ncol=2)
    figure.tight_layout(); figure.savefig(output / "resource_timeseries.png", dpi=160); plt.close(figure)

    timing_names = ("feature_tracking_ms", "stereo_matching_ms", "optimization_ms",
                    "marginalization_ms", "backend_total_ms", "end_to_end_latency_ms")
    values = {mode: {name: [] for name in timing_names} for mode in groups}
    for mode in groups:
        for run_dir in sorted((output / mode).glob("run_*")):
            front = dict_rows(run_dir / "feature_timing.csv")
            back = dict_rows(run_dir / "backend_timing.csv")
            published = {row["timestamp_ns"]: row for row in front if row["estimator_published"] == "1"}
            backend = {row["timestamp_ns"]: row for row in back}
            values[mode]["feature_tracking_ms"] += finite(row["feature_tracking_ms"] for row in front)
            values[mode]["stereo_matching_ms"] += [
                max(0.0, float(row["stereo_matching_ms"] or -1.0)) for row in front]
            for name in timing_names[2:5]: values[mode][name] += finite(row[name] for row in back)
            values[mode]["end_to_end_latency_ms"] += [
                (float(backend[stamp]["backend_finish_monotonic_ns"]) -
                 float(published[stamp]["frame_start_monotonic_ns"])) / 1e6
                for stamp in published.keys() & backend.keys()]
    figure, axes = plt.subplots(2, 3, figsize=(12, 7))
    for axis, name in zip(axes.flat, timing_names):
        axis.boxplot([values[mode][name] for mode in groups], labels=groups,
                     showfliers=False)
        axis.set_title(name); axis.grid(axis="y", alpha=.25)
    figure.tight_layout(); figure.savefig(output / "timing_distributions.png", dpi=160); plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--groups", nargs="+", default=("mono", "stereo"))
    parser.add_argument("--all-stereo", action="store_true")
    args = parser.parse_args()
    repo = args.repo.resolve()
    dataset = (args.dataset or repo / "datasets/MH_03_medium").resolve()
    output = (args.output or repo / "outputs/euroc_eval/MH_03_medium").resolve()
    groups = tuple(args.groups)
    rows, trajectories = [], []
    for mode in groups:
        for run_dir in sorted((output / mode).glob("run_*")):
            metrics, trajectory = evaluate_run(dataset, mode, run_dir,
                                               is_stereo=args.all_stereo or mode == "stereo")
            rows.append(metrics)
            trajectories.append((mode, run_dir.name, *trajectory))
    if not rows or {row["mode"] for row in rows} != set(groups):
        raise SystemExit("successful runs are required for both groups: " + ", ".join(groups))
    write_csv(output / "run_metrics.csv", rows)
    write_csv(output / "summary.csv", summarize(rows, groups))
    write_comparison(output / "comparison.md", rows, groups)
    plot_results(output, rows, trajectories, groups)
    print("wrote benchmark report to", output)


if __name__ == "__main__":
    main()
