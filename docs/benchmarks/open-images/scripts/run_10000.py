"""Evaluate both engines on the complete 10,000-photo manifest."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import importlib.util
import json
from mmap import ACCESS_READ, mmap
from pathlib import Path
import sys
import time
from urllib.request import urlopen

import numpy as np
import tensorrt_bindings as trt
import torch
from run_benchmark import assignment, prepare


def wait_for_queue(url):
    while True:
        with urlopen(url.rstrip("/") + "/queue", timeout=8) as response:
            queue = json.load(response)
        if not (queue["queue_running"] or queue["queue_pending"]):
            return
        print("Waiting for the ComfyUI queue before the next embedding batch.", flush=True)
        time.sleep(15)


def encode(name, engine_path, rows, queue, runtime):
    features_path = Path(f"{name}-embeddings.npy")
    state_path = Path(f"{name}-progress.json")
    manifest_hash = sha256(Path("sample.csv").read_bytes()).hexdigest()
    identity = {"manifest_sha256": manifest_hash, "engine_bytes": engine_path.stat().st_size,
                "engine_modified_ns": engine_path.stat().st_mtime_ns}
    if state_path.exists():
        state = json.loads(state_path.read_text())
        if state["identity"] != identity:
            raise RuntimeError(f"Cannot resume {name}: manifest or engine changed.")
        features = np.lib.format.open_memmap(features_path, mode="r+")
    else:
        state = {"identity": identity, "processed": 0, "gpu_ms": 0.0}
        features = np.lib.format.open_memmap(features_path, mode="w+", dtype=np.float32,
                                             shape=(len(rows), 4096))
    if state["processed"] == len(rows):
        return features, state["gpu_ms"] / len(rows)

    wait_for_queue(queue)
    with engine_path.open("rb") as file, mmap(file.fileno(), 0, access=ACCESS_READ) as mapping:
        engine = runtime.deserialize_cuda_engine(mapping)
    context = engine.create_execution_context()
    assert context.set_input_shape("pixel_values", (1, 3, 256, 256))
    assert tuple(context.get_tensor_shape("embedding")) == (1, 4096)
    stream = torch.cuda.current_stream()
    means = torch.tensor((0.485, 0.456, 0.406), device="cuda").view(1, 3, 1, 1)
    deviations = torch.tensor((0.229, 0.224, 0.225), device="cuda").view(1, 3, 1, 1)
    warmup = True
    for offset in range(state["processed"], len(rows), 64):
        wait_for_queue(queue)
        batch = []
        for row in rows[offset:offset+64]:
            path = Path("images") / row["filename"]
            if sha256(path.read_bytes()).hexdigest() != row["sha256"]:
                raise ValueError(f"Changed input: {path}")
            batch.append(prepare(path))
        pixels = torch.from_numpy(np.stack(batch)).to(device="cuda", dtype=torch.float32)
        pixels = pixels.permute(0, 3, 1, 2).contiguous().div_(255).sub_(means).div_(deviations)
        outputs = torch.empty((len(batch), 4096), dtype=torch.float32, device="cuda")

        def infer(count):
            for image, vector in zip(pixels[:count], outputs[:count], strict=True):
                assert context.set_tensor_address("pixel_values", image.data_ptr())
                assert context.set_tensor_address("embedding", vector.data_ptr())
                assert context.execute_async_v3(stream.cuda_stream)

        if warmup:
            infer(8)
            stream.synchronize()
            warmup = False
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record(stream)
        infer(len(batch))
        end.record(stream)
        end.synchronize()
        vectors = outputs.cpu().numpy()
        norms = np.linalg.norm(vectors, axis=1)
        if np.any(~np.isfinite(norms)) or np.any(norms == 0):
            raise ValueError(f"{name} returned non-finite or empty embeddings at {offset}")
        next_offset = offset + len(batch)
        features[offset:next_offset] = vectors / norms[:, None]
        features.flush()
        state["processed"] = next_offset
        state["gpu_ms"] += start.elapsed_time(end)
        temporary = state_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(state))
        temporary.replace(state_path)
        if next_offset % 256 == 0 or next_offset == len(rows):
            print(f"{name} embeddings {next_offset}/{len(rows)}", flush=True)
    return features, state["gpu_ms"] / len(rows)


def pairs(size):
    return size * (size - 1) // 2


def metrics(expected, predicted):
    totals = Counter(expected)
    groups = Counter(predicted)
    joint = Counter(zip(expected, predicted, strict=True))
    same = defaultdict(int)
    b_precision = defaultdict(float)
    b_recall = defaultdict(float)
    for (label, cluster), count in joint.items():
        same[label] += pairs(count)
        b_precision[label] += count * count / groups[cluster] / totals[label]
        b_recall[label] += count * count / totals[label] ** 2
    true_joins = sum(same.values())
    expected_joins = sum(map(pairs, totals.values()))
    all_joins = sum(map(pairs, groups.values()))
    per_class = {}
    for label, size in sorted(totals.items()):
        bp, br = b_precision[label], b_recall[label]
        per_class[label] = {"count": size, "pair_recall": same[label] / pairs(size) if size > 1 else None,
                            "b_cubed_precision": bp, "b_cubed_recall": br,
                            "b_cubed_f1": 2 * bp * br / (bp + br)}
    return {
        "pair_precision": true_joins / all_joins if all_joins else 0.0,
        "pair_recall": true_joins / expected_joins,
        "pair_f1": 2 * true_joins / (all_joins + expected_joins),
        "macro_b_cubed_f1": float(np.mean([item["b_cubed_f1"] for label, item in per_class.items()
                                         if not label.startswith("Unmatched/")])),
        "correct_joins": true_joins, "false_joins": all_joins-true_joins,
        "missed_pairs": expected_joins-true_joins, "per_class": per_class,
        "isolated": sum(group.startswith("Unmatched/") for group in predicted),
    }


def evaluate(name, features, rows, group_images):
    split = {tag: np.array([i for i, row in enumerate(rows) if row["split"] == tag])
             for tag in ("validation", "test")}
    vectors = {tag: [(rows[i]["filename"], None, features[i]) for i in indexes]
               for tag, indexes in split.items()}
    labels = {tag: [rows[i]["expected_group"] for i in indexes] for tag, indexes in split.items()}

    def at(tag, value, include_assignments=False):
        clusters = group_images(vectors[tag], value / 100)
        predicted = assignment(clusters, len(vectors[tag]))
        result = metrics(labels[tag], predicted)
        result["threshold"] = value / 100
        if include_assignments:
            result["assignments"] = {rows[i]["image_id"]: group.split("/")[0]
                                     for i, group in zip(split[tag], predicted, strict=True)}
        return result

    def choose(lower, upper, results):
        def key(value):
            row = results[value]
            return row["macro_b_cubed_f1"], row["pair_f1"], row["threshold"]

        tested = [v for v in results if lower <= v <= upper]
        best = max(tested, key=key)
        for value in range(max(lower, best-4), min(upper, best+4)+1):
            if value not in results:
                results[value] = at("validation", value)
        return max((v for v in results if lower <= v <= upper), key=key)

    cutoffs = [*range(10, 96, 5), 98]
    results = {}
    for value in cutoffs:
        results[value] = at("validation", value)
        print(f"{name} calibration {value/100:.2f} pair F1 {results[value]['pair_f1']:.3f}", flush=True)
    ui = choose(50, 98, results)
    extended = choose(10, 98, results)
    return {"thresholds": [results[key] for key in sorted(results)],
            "test_ui": at("test", ui, True), "test_extended": at("test", extended, True),
            "test_080": at("test", 80, True)}


def nearest_neighbors(features, rows, queue):
    wait_for_queue(queue)
    test = [index for index, row in enumerate(rows) if row["split"] == "test"]
    labels = [rows[index]["expected_group"] for index in test]
    gallery = torch.from_numpy(np.asarray(features[test])).to("cuda")
    per_class = defaultdict(lambda: {"correct": 0, "total": 0})
    queries = {}
    for start in range(0, len(test), 160):
        end = min(start + 160, len(test))
        sims = gallery[start:end] @ gallery.T
        local = torch.arange(end-start, device="cuda")
        sims[local, local+start] = -torch.inf
        ranking = sims.argmax(dim=1).cpu().tolist()
        for index, neighbor in enumerate(ranking, start):
            label = labels[index]
            if label.startswith("Unmatched/"):
                continue
            matched = label == labels[neighbor]
            per_class[label]["total"] += 1
            per_class[label]["correct"] += int(matched)
            queries[rows[test[index]]["image_id"]] = matched
    return {"per_class": dict(per_class), "queries": queries,
            "correct": sum(queries.values()), "total": len(queries)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grouping-source", type=Path, required=True)
    parser.add_argument("--meta", type=Path, required=True)
    parser.add_argument("--comicbox", type=Path, required=True)
    parser.add_argument("--comfy-url", required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.grouping_source.resolve().parents[2]))
    spec = importlib.util.spec_from_file_location("theme_organizer", args.grouping_source)
    organizer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(organizer)
    rows = sorted(csv.DictReader(Path("sample.csv").open()), key=lambda row: row["filename"])
    if len(rows) != 10_000 or len({row["sha256"] for row in rows}) != len(rows):
        raise ValueError("Expected exactly 10,000 distinct image hashes.")
    logger = trt.Logger(trt.Logger.ERROR)
    runtime = trt.Runtime(logger)
    results = {"tensorrt": trt.__version__, "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
               "organizer_sha256": sha256(args.grouping_source.read_bytes()).hexdigest(),
               "split_sizes": dict(Counter(row["split"] for row in rows)), "engines": {}}
    for name, engine in (("comicbox", args.comicbox), ("meta", args.meta)):
        features, milliseconds = encode(name, engine, rows, args.comfy_url, runtime)
        results["engines"][name] = {"milliseconds_per_image": milliseconds,
                                    "nearest": nearest_neighbors(features, rows, args.comfy_url),
                                    **evaluate(name, features, rows, organizer.group_images)}
        Path("results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
