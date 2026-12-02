"""Compare two DINOv3 TensorRT engines using the organizer's installed grouping algorithm."""

import argparse
import csv
from hashlib import file_digest, sha256
import importlib.util
from itertools import combinations
import json
from mmap import ACCESS_READ, mmap
from pathlib import Path
from statistics import median
import sys

import numpy as np
from PIL import Image, ImageOps
import tensorrt_bindings as trt
import torch


def prepare(path):
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    width, height = image.size
    short = min(width, height)
    image = image.resize((width * 256 // short, height * 256 // short), Image.Resampling.BICUBIC)
    left, top = round((image.width - 256) / 2), round((image.height - 256) / 2)
    return np.asarray(image.crop((left, top, left + 256, top + 256)))


def measure_engine(path, pixels, runtime):
    with path.open("rb") as file, mmap(file.fileno(), 0, access=ACCESS_READ) as buffer:
        engine = runtime.deserialize_cuda_engine(buffer)
    assert engine is not None
    context = engine.create_execution_context()
    assert context is not None and context.set_input_shape("pixel_values", (1, 3, 256, 256))
    assert tuple(context.get_tensor_shape("embedding")) == (1, 4096)
    stream = torch.cuda.current_stream()
    vectors = torch.empty((len(pixels), 4096), device="cuda", dtype=torch.float32)

    def run(count):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record(stream)
        for image, vector in zip(pixels[:count], vectors[:count], strict=True):
            assert context.set_tensor_address("pixel_values", image.data_ptr())
            assert context.set_tensor_address("embedding", vector.data_ptr())
            assert context.execute_async_v3(stream.cuda_stream)
        end.record(stream)
        end.synchronize()
        return start.elapsed_time(end) / count

    run(8)
    times = [run(len(pixels)) for _ in range(3)]
    features = vectors.cpu().numpy()
    norms = np.linalg.norm(features, axis=1)
    assert np.all(np.isfinite(norms)) and np.all(norms > 0)
    return features / norms[:, None], times


def assignment(partition, count):
    predicted = [None] * count
    for label, members in partition:
        for index in members:
            predicted[index] = label if label != "Unmatched" else f"Unmatched/{index}"
    assert all(value is not None for value in predicted)
    return predicted


def score(expected, predicted):
    correct = merged = split = 0
    for i, j in combinations(range(len(expected)), 2):
        same = expected[i] == expected[j]
        together = predicted[i] == predicted[j]
        correct += same and together
        merged += not same and together
        split += same and not together
    precision = correct / (correct + merged) if correct + merged else 0
    recall = correct / (correct + split) if correct + split else 0
    f1 = 2 * correct / (2 * correct + merged + split) if correct else 0
    return {
        "precision": precision, "recall": recall, "f1": f1, "matched_pairs": correct,
        "false_merge_pairs": merged, "missed_pairs": split,
        "distractors_isolated": sum(
            expected[i].startswith("Unmatched/") and predicted.count(predicted[i]) == 1
            for i in range(len(expected))
        ),
        "groups": len({group for group in predicted if not group.startswith("Unmatched/")}),
        "isolated": sum(group.startswith("Unmatched/") for group in predicted),
    }


def evaluate(rows, vectors, group_images, thresholds=range(50, 99)):
    encoded = [(row["filename"], None, vector) for row, vector in zip(rows, vectors, strict=True)]
    subsets = {split: [i for i, row in enumerate(rows) if row["split"] == split]
               for split in ("validation", "test")}

    def at(split, threshold):
        indexes = subsets[split]
        local = [encoded[i] for i in indexes]
        expected = [rows[i]["expected_group"] for i in indexes]
        groups = group_images(local, threshold)
        inferred = assignment(groups, len(local))
        summary = score(expected, inferred)
        summary["threshold"] = threshold
        summary["assignments"] = {
            rows[i]["image_id"]: decision.split("/")[0]
            for i, decision in zip(indexes, inferred, strict=True)
        }
        return summary

    candidates = [at("validation", number / 100) for number in thresholds]
    best = max(candidates, key=lambda row: (row["f1"], row["precision"], row["threshold"]))
    indexes = subsets["test"]
    expected = [rows[i]["expected_group"] for i in indexes]
    similarities = vectors[indexes] @ vectors[indexes].T
    np.fill_diagonal(similarities, -np.inf)
    queries = [i for i, label in enumerate(expected) if not label.startswith("Unmatched/")]
    nearest = sum(expected[i] == expected[int(similarities[i].argmax())] for i in queries)
    return {
        "calibration": best,
        "calibration_curve": [{key: value for key, value in row.items() if key != "assignments"} for row in candidates],
        "test_tuned": at("test", best["threshold"]),
        "test_at_080": at("test", 0.80),
        "nearest_correct": nearest,
        "nearest_queries": len(queries),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grouping-source", type=Path, required=True)
    parser.add_argument("--meta", type=Path, required=True)
    parser.add_argument("--comicbox", type=Path, required=True)
    parser.add_argument("--sample", type=Path, default=Path("sample.csv"))
    parser.add_argument("--output", type=Path, default=Path("results.json"))
    args = parser.parse_args()
    comfy_root = args.grouping_source.resolve().parents[2]
    sys.path.insert(0, str(comfy_root))
    spec = importlib.util.spec_from_file_location("theme_organizer", args.grouping_source)
    organizer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(organizer)
    with args.sample.open(newline="") as file:
        rows = sorted(csv.DictReader(file), key=lambda row: row["filename"])
    assert len(rows) == len({row["image_id"] for row in rows})
    images = []
    for row in rows:
        path = args.sample.parent / "images" / row["filename"]
        assert sha256(path.read_bytes()).hexdigest() == row["sha256"], path
        images.append(prepare(path))
    pixels = torch.from_numpy(np.stack(images)).to(device="cuda", dtype=torch.float32)
    pixels = pixels.permute(0, 3, 1, 2).contiguous().div_(255)
    pixels.sub_(pixels.new_tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1))
    pixels.div_(pixels.new_tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1))

    logger = trt.Logger(trt.Logger.ERROR)
    runtime = trt.Runtime(logger)
    results = {
        "tensorrt": trt.__version__,
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(),
        "grouping_source_sha256": sha256(args.grouping_source.read_bytes()).hexdigest(),
        "sample_sha256": sha256(args.sample.read_bytes()).hexdigest(),
        "sample_size": len(rows),
        "engines": {},
    }
    for name, path in (("ComicBox", args.comicbox), ("Meta-derived", args.meta)):
        features, times = measure_engine(path, pixels, runtime)
        metrics = evaluate(rows, features, organizer.group_images)
        print(name, "tuned:", metrics["test_tuned"]["threshold"], "F1:", metrics["test_tuned"]["f1"], flush=True)
        with path.open("rb") as file:
            digest = file_digest(file, "sha256").hexdigest()
        results["engines"][name] = {
            "filename": path.name, "sha256": digest, "milliseconds_per_image": median(times),
            "timing_trials_ms": times, **metrics,
        }
    args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
