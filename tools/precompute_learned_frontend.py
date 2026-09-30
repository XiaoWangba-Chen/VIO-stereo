#!/usr/bin/env python3
"""Precompute deterministic SuperPoint/LightGlue results for a EuRoC sequence."""

import argparse
import csv
import json
import os
import struct
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch


MAGIC = b"VINSLG01"
VERSION = 1


def dataset_frames(dataset):
    csv_path = dataset / "mav0/cam0/data.csv"
    image_root = dataset / "mav0/cam0/data"
    frames = []
    with csv_path.open(newline="") as stream:
        for row in csv.reader(line for line in stream if not line.startswith("#")):
            frames.append((int(row[0]), image_root / row[1]))
    return frames


def image_tensor(path, device):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise RuntimeError("cannot read image: %s" % path)
    tensor = torch.from_numpy(image).to(device=device, dtype=torch.float32)
    return image, tensor[None] / 255.0


def gpu_call(call, device):
    if device.type != "cuda":
        start = time.perf_counter()
        value = call()
        return value, (time.perf_counter() - start) * 1000.0
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    value = call()
    end.record()
    torch.cuda.synchronize()
    return value, start.elapsed_time(end)


def as_numpy(tensor):
    return tensor.detach().float().cpu().numpy()


def write_frame(stream, timestamp, width, height, features, match_result, previous):
    keypoints = as_numpy(features["keypoints"][0])
    scores = as_numpy(features["keypoint_scores"][0])
    stream.write(struct.pack("<QIII", timestamp, width, height, len(keypoints)))
    for point, score in zip(keypoints, scores):
        stream.write(struct.pack("<fff", float(point[0]), float(point[1]), float(score)))

    if previous is None:
        stream.write(struct.pack("<I", 0))
        return 0
    matches = as_numpy(match_result["matches"][0]).astype(np.int64, copy=False)
    match_scores = as_numpy(match_result["scores"][0])
    previous_points = as_numpy(previous["keypoints"][0])
    stream.write(struct.pack("<I", len(matches)))
    for indices, score in zip(matches, match_scores):
        old = previous_points[indices[0]]
        new = keypoints[indices[1]]
        stream.write(struct.pack("<fffff", float(old[0]), float(old[1]),
                                 float(new[0]), float(new[1]), float(score)))
    return len(matches)


def percentile(values, q):
    return float(np.percentile(np.asarray(values), q)) if values else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lightglue-repo", type=Path,
                        default=Path(__file__).resolve().parents[2] / "LightGlue")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--max-keypoints", type=int, default=256)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--filter-threshold", type=float, default=0.1)
    parser.add_argument("--throttle-ms", type=float, default=10.0,
                        help="idle time after each frame to reduce desktop contention")
    args = parser.parse_args()

    os.environ.setdefault("OMP_NUM_THREADS", "2")
    sys.path.insert(0, str(args.lightglue_repo.resolve()))
    from lightglue import LightGlue, SuperPoint

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")
    frames = dataset_frames(args.dataset.resolve())
    if not frames:
        raise SystemExit("dataset contains no cam0 frames")
    extractor = SuperPoint(max_num_keypoints=args.max_keypoints).eval().to(device)
    matcher = LightGlue(features="superpoint", n_layers=args.layers,
                        depth_confidence=0.90, width_confidence=-1,
                        filter_threshold=args.filter_threshold,
                        mp=device.type == "cuda").eval().to(device)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".partial")
    extraction_ms = []
    matching_ms = []
    match_counts = []
    previous = None
    started = time.perf_counter()
    with temporary.open("wb") as stream, torch.inference_mode():
        stream.write(MAGIC)
        stream.write(struct.pack("<II", VERSION, len(frames)))
        for index, (timestamp, path) in enumerate(frames):
            image, tensor = image_tensor(path, device)
            features, elapsed = gpu_call(
                lambda: extractor.extract(tensor, resize=None), device)
            extraction_ms.append(elapsed)
            if previous is None:
                result = None
            else:
                result, elapsed = gpu_call(
                    lambda: matcher({"image0": previous, "image1": features}), device)
                matching_ms.append(elapsed)
            match_counts.append(write_frame(stream, timestamp, image.shape[1], image.shape[0],
                                            features, result, previous))
            previous = features
            if args.throttle_ms > 0:
                time.sleep(args.throttle_ms / 1000.0)
            if (index + 1) % 200 == 0 or index + 1 == len(frames):
                print("processed %d/%d" % (index + 1, len(frames)), flush=True)
    temporary.replace(args.output)

    metadata = {
        "dataset": str(args.dataset.resolve()),
        "device": str(device),
        "frames": len(frames),
        "max_keypoints": args.max_keypoints,
        "lightglue_layers": args.layers,
        "filter_threshold": args.filter_threshold,
        "wall_seconds": time.perf_counter() - started,
        "superpoint_ms_p50": percentile(extraction_ms, 50),
        "superpoint_ms_p95": percentile(extraction_ms, 95),
        "lightglue_ms_p50": percentile(matching_ms, 50),
        "lightglue_ms_p95": percentile(matching_ms, 95),
        "matches_p50": percentile(match_counts[1:], 50),
        "matches_p05": percentile(match_counts[1:], 5),
        "torch": torch.__version__,
    }
    args.output.with_suffix(args.output.suffix + ".json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    print(json.dumps(metadata, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
