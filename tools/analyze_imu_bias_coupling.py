#!/usr/bin/env python3
"""Compare backend IMU bias and attitude-induced gravity projection on EuRoC."""
import argparse
import csv
import json
import re
from decimal import Decimal
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EUROC_SOURCE = "https://projects.asl.ethz.ch/datasets/euroc-mav/"
AXES = "xyz"


def read_table(path):
    with Path(path).open(newline="") as stream:
        header = next(csv.reader(stream))
        names = [name.strip().lstrip("#").strip() for name in header]
        if len(set(names)) != len(names):
            raise ValueError(f"{path}: duplicate column names")
        rows = [row for row in csv.reader(stream) if row and not row[0].startswith("#")]
    if not rows or any(len(row) != len(names) for row in rows):
        raise ValueError(f"{path}: empty or malformed CSV")
    return {name: np.array([row[i].strip() for row in rows]) for i, name in enumerate(names)}


def column(table, prefix):
    keys = [key for key in table if key == prefix or key.startswith(prefix + " ")]
    if len(keys) != 1:
        raise ValueError(f"expected one column {prefix}, found {keys}")
    return table[keys[0]]


def vector(table, prefix):
    values = np.column_stack([column(table, prefix + axis).astype(float) for axis in AXES])
    if not np.isfinite(values).all():
        raise ValueError(f"non-finite {prefix} values")
    return values


def orientations(table, prefix):
    q = np.column_stack([column(table, prefix + axis).astype(float) for axis in "xyzw"])
    norm = np.linalg.norm(q, axis=1)
    if not np.isfinite(q).all() or np.any(np.abs(norm - 1) > 0.01):
        raise ValueError("invalid quaternion: expected finite unit quaternions (tolerance 0.01)")
    return Rotation.from_quat(q / norm[:, None])


def check_times(timestamps):
    if len(timestamps) < 2 or np.any(np.diff(timestamps) <= 0):
        raise ValueError("need at least two strictly increasing, unique timestamps; select one segment")


def sensor_metadata(gt_path):
    """Confirm matching sensor rotations when EuRoC companion metadata exists."""
    gt_path = Path(gt_path)
    result = {}
    rotations = {}
    for name, path in (("gt", gt_path.parent / "sensor.yaml"),
                       ("imu", gt_path.parent.parent / "imu0" / "sensor.yaml")):
        if not path.is_file():
            continue
        content = path.read_text()
        result[name] = {"path": str(path.resolve()), "content": content}
        block = re.search(r"T_BS:\s*(.*?)(?=\n[^ #\s]|\Z)", content, re.S)
        data = re.search(r"data:\s*\[([^]]+)\]", block.group(1), re.S) if block else None
        if data is None:
            raise ValueError(f"{path}: missing T_BS data")
        values = np.array([float(v.strip()) for v in data.group(1).split(",") if v.strip()])
        if values.size != 16 or not np.isfinite(values).all():
            raise ValueError(f"{path}: invalid T_BS")
        rotation = values.reshape(4, 4)[:3, :3]
        if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6) or not np.isclose(np.linalg.det(rotation), 1, atol=1e-6):
            raise ValueError(f"{path}: invalid T_BS rotation")
        rotations[name] = rotation
    if len(rotations) == 2 and not np.allclose(rotations["gt"], rotations["imu"], atol=1e-6):
        raise ValueError("GT and IMU T_BS rotations differ; convert GT attitude/bias to the IMU frame first")
    result["frame_check"] = ("matching_T_BS_rotations" if len(rotations) == 2 else
                             "EuRoC_q_RS_convention; companion metadata incomplete")
    return result


def load_gt(path):
    table = read_table(path)
    result = {"ns": column(table, "timestamp").astype(np.int64),
              "rotation": orientations(table, "q_RS_")}
    check_times(result["ns"])
    for name, prefix in (("ba", "b_a_RS_S_"), ("bg", "b_w_RS_S_")):
        if all(any(k == prefix + a or k.startswith(prefix + a + " ") for k in table) for a in AXES):
            result[name] = vector(table, prefix)
    return result


def load_estimate(path, segment=None, offset_ns=0):
    table = read_table(path)
    if set(column(table, "rotation_convention")) != {"IMU_to_world"}:
        raise ValueError("VINS CSV must declare rotation_convention=IMU_to_world")
    segments = column(table, "segment").astype(int)
    unique = np.unique(segments)
    if segment is None:
        if len(unique) != 1:
            raise ValueError(f"{path}: restart segments {unique.tolist()}; specify --segment NAME=ID")
        segment = int(unique[0])
    mask = segments == segment
    if not mask.any():
        raise ValueError(f"{path}: no segment {segment}")
    usable = column(table, "solver_usable").astype(int)
    if not np.isin(usable, [0, 1]).all():
        raise ValueError("solver_usable must be 0 or 1")
    rejected = int(np.sum(mask & (usable == 0)))
    table = {key: value[mask & (usable == 1)] for key, value in table.items()}
    ns = column(table, "timestamp_ns").astype(np.int64)
    image_ns = column(table, "image_timestamp_ns").astype(np.int64)
    td = column(table, "td_input_s").astype(float)
    if not np.isfinite(td).all() or np.any(np.abs((ns - image_ns) - np.rint(td * 1e9).astype(np.int64)) > 1):
        raise ValueError("state timestamps disagree with image_timestamp_ns + td_input_s")
    ns = ns + offset_ns
    check_times(ns)
    return {"ns": ns, "rotation": orientations(table, "q_"),
            "ba": vector(table, "ba_"), "bg": vector(table, "bg_"),
            "gravity": vector(table, "g_vins_"), "segment": segment,
            "solver_rejected": rejected, "offset_ns": offset_ns}


def gap_mask(source_ns, query_ns, max_gap_s):
    right = np.searchsorted(source_ns, query_ns)
    exact = source_ns[np.minimum(right, len(source_ns) - 1)] == query_ns
    right = np.clip(right, 1, len(source_ns) - 1)
    gap = (source_ns[right] - source_ns[right - 1]) * 1e-9
    return ((query_ns >= source_ns[0]) & (query_ns <= source_ns[-1]) &
            (exact | (gap <= max_gap_s)))


def interpolate(data, ns, origin):
    # Subtract integers BEFORE converting to seconds; preserve epoch-ns precision.
    t = (data["ns"] - origin).astype(float) * 1e-9
    query = (ns - origin).astype(float) * 1e-9
    out = {}
    if "rotation" in data:
        out["rotation"] = Slerp(t, data["rotation"])(query)
    for key in ("ba", "bg", "gravity"):
        if key in data:
            out[key] = np.column_stack([np.interp(query, t, data[key][:, a]) for a in range(3)])
    return out


def align_world(est, gt, gravity, mode):
    """Return A mapping VINS world vectors into GT world coordinates."""
    relative = gt.as_matrix() @ est.as_matrix().transpose(0, 2, 1)
    if mode == "identity":
        return Rotation.identity()
    if mode == "so3":
        return Rotation.from_matrix(relative).mean()
    axis = gravity / np.linalg.norm(gravity)
    x, y, z = axis
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    c = relative.sum(axis=0)
    sine = np.trace(skew.T @ c)
    cosine = np.trace(c) - axis @ c @ axis
    if np.hypot(sine, cosine) < 1e-10:
        raise ValueError("yaw alignment is degenerate")
    return Rotation.from_rotvec(axis * np.arctan2(sine, cosine))


def rms(values):
    return float(np.sqrt(np.mean(np.asarray(values) ** 2)))


def consistency(bias_error, dg, expected_sign=-1):
    result = {}
    expected = expected_sign * dg
    for a, axis in enumerate(AXES):
        b, g = bias_error[:, a], dg[:, a]
        result[f"consistency_pearson_{axis}"] = (
            float(np.corrcoef(b, g)[0, 1]) if np.std(b) > 1e-12 and np.std(g) > 1e-12 else np.nan)
        result[f"consistency_slope_{axis}"] = (
            float(g @ b / (g @ g)) if g @ g > 1e-20 else np.nan)
        result[f"consistency_residual_rmse_{axis}_m_s2"] = rms(b - expected[:, a])
    b, g = bias_error.ravel(), dg.ravel()
    denom = np.linalg.norm(b) * np.linalg.norm(g)
    result["consistency_cosine"] = float(b @ g / denom) if denom > 1e-20 else np.nan
    result["consistency_expected_cosine"] = expected_sign * result["consistency_cosine"]
    result["consistency_residual_vector_rmse_m_s2"] = float(np.sqrt(np.mean(np.sum((bias_error - expected)**2, axis=1))))
    result["consistency_normalized_residual"] = (
        float(np.linalg.norm(b - expected.ravel()) / np.linalg.norm(b)) if np.linalg.norm(b) > 1e-12 else np.nan)
    return result


def named_values(items, convert=str):
    result = {}
    for item in items:
        name, sep, value = item.partition("=")
        if not sep or not name or not value or name in result:
            raise ValueError(f"expected unique NAME=VALUE, got {item}")
        result[name] = convert(value)
    return result


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_run(path, name, t, ba, dg, error, reference_status, step_s):
    # Leave visual breaks at rejected evaluation intervals as well.
    breaks = np.flatnonzero(np.diff(t) > step_s * 1.5) + 1
    plot_t = np.insert(t, breaks, np.nan)
    plot_dg = np.insert(dg, breaks, np.nan, axis=0)
    panels = 2 if error is not None else 1
    fig, axes = plt.subplots(panels, 1, figsize=(12, 3.7 * panels), squeeze=False, sharex=True)
    for row, data in enumerate([ba] + ([error] if error is not None else [])):
        ax = axes[row, 0]
        plot_data = np.insert(data, breaks, np.nan, axis=0)
        for a, (axis, color) in enumerate(zip("XY", ("tab:blue", "tab:orange"))):
            ax.plot(plot_t, plot_data[:, a], color=color, linewidth=1.1,
                    label=f"{axis}: " + ("estimated ba" if row == 0 else "ba - reference"))
            ax.plot(plot_t, plot_dg[:, a], color=color, linestyle="--", linewidth=1.1, label=f"{axis}: delta g")
        ax.set_ylabel("Acceleration [m/s²]")
        ax.set_title(f"{name}: " + ("raw bias" if row == 0 else reference_status))
        ax.grid(alpha=0.25)
        ax.legend(ncol=2)
    axes[-1, 0].set_xlabel("Time since common evaluation start [s]")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def analyze(args):
    runs = named_values(args.run, Path)
    segments = named_values(args.segment, int)
    offsets = named_values(args.time_offset, lambda s: int(Decimal(s) * Decimal(10**9)))
    if any(name not in runs for name in set(segments) | set(offsets)):
        raise ValueError("segment/time-offset names must match a --run name")
    if any(not name or any(ch not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for ch in name) for name in runs):
        raise ValueError("run names must contain only ASCII letters, digits, '_' or '-'")
    gt_sensors = sensor_metadata(args.gt)
    gt = load_gt(args.gt)
    ests = {name: load_estimate(path, segments.get(name), offsets.get(name, 0)) for name, path in runs.items()}
    expected_sign = -1 if args.gravity_convention == "compensation" else 1
    default_gravity = [0, 0, 9.81] if expected_sign == -1 else [0, 0, -9.81]
    gravity = np.array(args.gt_gravity if args.gt_gravity is not None else default_gravity, dtype=float)
    compensation_gravity = gravity if expected_sign == -1 else -gravity
    if not np.isfinite(gravity).all() or np.linalg.norm(gravity) < 1:
        raise ValueError("--gt-gravity must be a finite gravity vector with norm >= 1 m/s²")
    ref_mode = args.bias_reference
    if ref_mode == "auto":
        ref_mode = "euroc" if "ba" in gt else "none"
    ref_data = None
    ref_status, ref_source = "unavailable", ""
    if ref_mode == "euroc":
        if "ba" not in gt:
            raise ValueError("EuRoC CSV has no complete finite accelerometer bias reference")
        ref_status = "dataset_estimated_reference"
        ref_source = f"{Path(args.gt).resolve()} (b_a_RS_S); {EUROC_SOURCE}"
    elif ref_mode in ("constant", "csv"):
        if not args.reference_source:
            raise ValueError("constant/CSV bias references require --reference-source")
        ref_source = args.reference_source
        ref_status = args.reference_quality + "_reference"
        if ref_mode == "constant":
            if args.reference_ba is None or not np.isfinite(args.reference_ba).all():
                raise ValueError("constant reference requires finite --reference-ba X Y Z")
        else:
            if not args.reference_csv:
                raise ValueError("CSV reference requires --reference-csv")
            table = read_table(args.reference_csv)
            ref_data = {"ns": column(table, "timestamp_ns").astype(np.int64), "ba": vector(table, "ba_")}
            check_times(ref_data["ns"])
            ref_source += f"; {Path(args.reference_csv).resolve()}"
    sources = [gt] + list(ests.values()) + ([ref_data] if ref_data is not None else [])
    start, end = max(d["ns"][0] for d in sources), min(d["ns"][-1] for d in sources)
    step_ns = int(Decimal(str(args.step)) * Decimal(10**9))
    if step_ns <= 0 or args.max_gt_gap <= 0 or args.max_est_gap <= 0:
        raise ValueError("step and maximum gaps must be positive")
    if end <= start:
        raise ValueError("no common timestamp interval")
    ns = np.arange(start, end + 1, step_ns, dtype=np.int64)
    valid = gap_mask(gt["ns"], ns, args.max_gt_gap)
    for data in ests.values():
        valid &= gap_mask(data["ns"], ns, args.max_est_gap)
    if ref_data is not None:
        valid &= gap_mask(ref_data["ns"], ns, args.max_gt_gap)
    rejected = int(np.sum(~valid))
    ns = ns[valid]
    if len(ns) < 3:
        raise ValueError("fewer than 3 shared evaluation samples after overlap/gap filtering")
    gt_sync = interpolate(gt, ns, start)
    t = (ns - start).astype(float) * 1e-9
    reference = None
    if ref_mode == "euroc":
        reference = gt_sync["ba"]
    elif ref_mode == "constant":
        reference = np.tile(args.reference_ba, (len(ns), 1))
    elif ref_mode == "csv":
        reference = interpolate(ref_data, ns, start)["ba"]
    args.output.mkdir(parents=True, exist_ok=True)
    metrics, metadata = [], {"gt": str(Path(args.gt).resolve()), "gt_convention": "q_RS: IMU S -> reference world R",
        "sensor_metadata": gt_sensors,
        "gravity_convention": args.gravity_convention, "coupling_expected_sign": expected_sign,
        "gt_gravity_m_s2": gravity.tolist(), "alignment": args.alignment,
        "reference_status": ref_status, "reference_source": ref_source,
        "shared_samples": len(ns), "gap_rejected": rejected, "step_s": args.step,
        "max_gt_gap_s": args.max_gt_gap, "max_est_gap_s": args.max_est_gap,
        "evaluation_start_ns": int(ns[0]), "evaluation_end_ns": int(ns[-1]), "runs": {}}
    for name, data in ests.items():
        synced = interpolate(data, ns, start)
        align_mask = np.ones(len(ns), dtype=bool)
        if args.alignment_seconds is not None:
            if args.alignment_seconds <= 0:
                raise ValueError("alignment-seconds must be positive")
            align_mask = t <= t[0] + args.alignment_seconds
        if align_mask.sum() < 3:
            raise ValueError("alignment interval contains fewer than 3 samples")
        a = align_world(synced["rotation"][align_mask], gt_sync["rotation"][align_mask], gravity, args.alignment)
        r_est = a * synced["rotation"]
        # Equivalent to (R_est_vins.T - (A.T R_gt).T) (A.T g_gt).
        dg = r_est.inv().apply(gravity) - gt_sync["rotation"].inv().apply(gravity)
        attitude = (gt_sync["rotation"].inv() * r_est).magnitude() * 180 / np.pi
        error = synced["ba"] - reference if reference is not None else None
        # Do not rotate biases: both are already expressed in IMU S coordinates.
        g_vins = a.inv().apply(gravity)
        g_comp_vins = a.inv().apply(compensation_gravity)
        row = {"run": name, "segment": data["segment"], "samples": len(ns),
               "solver_rejected": data["solver_rejected"], "gap_rejected": rejected,
               "start_ns": int(ns[0]), "end_ns": int(ns[-1]),
               "alignment": args.alignment, "reference_status": ref_status, "reference_source": ref_source,
               "gravity_convention": args.gravity_convention, "coupling_expected_sign": expected_sign,
               "attitude_rmse_deg": rms(attitude),
               "gravity_projection_vector_rmse_m_s2": float(np.sqrt(np.mean(np.sum(dg**2, axis=1)))),
               "ba_reference_error_vector_rmse_m_s2": float(np.sqrt(np.mean(np.sum(error**2, axis=1)))) if error is not None else np.nan,
               "gravity_definition_mismatch_rmse_m_s2": float(np.sqrt(np.mean(np.sum((synced["gravity"] - g_comp_vins)**2, axis=1))))}
        for j, axis in enumerate(AXES):
            row[f"gravity_projection_rmse_{axis}_m_s2"] = rms(dg[:, j])
            row[f"ba_reference_error_rmse_{axis}_m_s2"] = rms(error[:, j]) if error is not None else np.nan
        row.update(consistency(error, dg, expected_sign) if error is not None else {key: np.nan for key in consistency(np.zeros_like(dg), dg)})
        metrics.append(row)
        sample_rows = []
        for i in range(len(ns)):
            sample = {"timestamp_ns": int(ns[i]), "time_s": t[i], "attitude_error_deg": attitude[i]}
            for key, values in (("ba", synced["ba"]), ("bg", synced["bg"]), ("delta_g", dg),
                                ("ba_reference", reference), ("ba_reference_error", error),
                                ("bg_euroc_reference", gt_sync.get("bg"))):
                for j, axis in enumerate(AXES):
                    sample[f"{key}_{axis}"] = values[i, j] if values is not None else np.nan
            sample_rows.append(sample)
        write_csv(args.output / f"{name}_samples.csv", sample_rows)
        plot_run(args.output / f"{name}_coupling.png", name, t, synced["ba"], dg, error, ref_status, args.step)
        metadata["runs"][name] = {"csv": str(runs[name].resolve()), "segment": data["segment"],
            "offset_ns": data["offset_ns"], "alignment_samples": int(align_mask.sum()),
            "alignment_xyzw_vins_to_gt": a.as_quat().tolist(), "gravity_in_vins_world_m_s2": g_vins.tolist(),
            "compensation_gravity_in_vins_world_m_s2": g_comp_vins.tolist()}
        print(f"{name}: n={len(ns)}, attitude RMSE={row['attitude_rmse_deg']:.6g} deg; reference={ref_status}")
    write_csv(args.output / "statistics.csv", metrics)
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    if len(metrics) > 1:
        fig, axes = plt.subplots(1, 3 if reference is not None else 2, figsize=(12, 4))
        fields = [("attitude_rmse_deg", "Attitude RMSE [deg]"),
                  ("gravity_projection_vector_rmse_m_s2", "Gravity projection RMSE [m/s²]")]
        if reference is not None:
            fields.append(("ba_reference_error_vector_rmse_m_s2", "Bias reference error RMSE [m/s²]"))
        for ax, (field, title) in zip(axes, fields):
            ax.bar([r["run"] for r in metrics], [r[field] for r in metrics])
            ax.set_title(title)
            ax.tick_params(axis="x", rotation=20)
        fig.tight_layout()
        fig.savefig(args.output / "comparison.png", dpi=180)
        plt.close(fig)
    return metrics


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gt", type=Path, required=True, help="EuRoC state_groundtruth_estimate0/data.csv")
    p.add_argument("--run", action="append", required=True, metavar="NAME=CSV")
    p.add_argument("--segment", action="append", default=[], metavar="NAME=ID")
    p.add_argument("--time-offset", action="append", default=[], metavar="NAME=SECONDS", help="add this offset to VINS state time")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--step", type=float, default=0.05, help="common evaluation grid in seconds")
    p.add_argument("--max-gt-gap", type=float, default=0.02)
    p.add_argument("--max-est-gap", type=float, default=0.25)
    p.add_argument("--gt-gravity", type=float, nargs=3, default=None, metavar=("GX", "GY", "GZ"))
    p.add_argument("--gravity-convention", choices=["compensation", "physical"], default="compensation",
                   help="default gravity: +Z compensation or -Z physical; controls expected bias coupling sign")
    p.add_argument("--alignment", choices=["yaw", "so3", "identity"], default="yaw")
    p.add_argument("--alignment-seconds", type=float, help="fit alignment on the initial N seconds only")
    p.add_argument("--bias-reference", choices=["auto", "euroc", "none", "constant", "csv"], default="auto")
    p.add_argument("--reference-ba", type=float, nargs=3)
    p.add_argument("--reference-csv", type=Path, help="timestamp_ns,ba_x,ba_y,ba_z in the same IMU frame")
    p.add_argument("--reference-source", help="reference provenance: calibration method/file/date")
    p.add_argument("--reference-quality", choices=["estimated", "calibrated"], default="estimated",
                   help="user-declared reliability for external/constant reference")
    return p


if __name__ == "__main__":
    try:
        analyze(parser().parse_args())
    except (ValueError, OSError, KeyError) as exc:
        raise SystemExit(f"analysis failed: {exc}") from exc
