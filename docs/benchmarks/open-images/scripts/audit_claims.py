"""Challenge the pooling, fidelity, centering, and input-order claims."""

import argparse
import csv
import gc
import importlib.util
import json
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import tensorrt_bindings as trt
import torch
from transformers import AutoModel

from run_benchmark import assignment, evaluate, measure_engine, prepare, score


def normalized(vectors):
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grouping-source", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--meta", type=Path, required=True)
    parser.add_argument("--comicbox", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.grouping_source.resolve().parents[2]))
    spec = importlib.util.spec_from_file_location("theme_organizer", args.grouping_source)
    organizer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(organizer)
    with Path("sample.csv").open(newline="") as file:
        rows = sorted(csv.DictReader(file), key=lambda row: row["filename"])
    images = [prepare(Path("images") / row["filename"]) for row in rows]
    pixels = torch.from_numpy(np.stack(images)).to(device="cuda", dtype=torch.float32)
    pixels = pixels.permute(0, 3, 1, 2).contiguous().div_(255)
    pixels.sub_(pixels.new_tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1))
    pixels.div_(pixels.new_tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1))

    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    print("Loading the original FP32 reference into CPU RAM, then transferring it to the GPU.", flush=True)
    reference = AutoModel.from_pretrained(
        args.checkpoint, local_files_only=True, dtype=torch.float32,
        attn_implementation="eager", device_map={"": "cpu"},
    ).eval().to("cuda")
    patch_start = 1 + reference.config.num_register_tokens
    cls, patch = [], []
    with torch.inference_mode():
        for index, pixel in enumerate(pixels, 1):
            output = reference(pixel.unsqueeze(0))
            cls.append(output.pooler_output.cpu().numpy())
            patch.append(output.last_hidden_state[:, patch_start:].mean(1).cpu().numpy())
            if index % 24 == 0:
                print(f"FP32 reference {index}/{len(pixels)}", flush=True)
    del reference
    gc.collect()
    torch.cuda.empty_cache()
    heads = {
        "FP32 CLS": normalized(np.concatenate(cls)),
        "FP32 patch mean": normalized(np.concatenate(patch)),
    }
    heads["FP32 CLS + patch mean"] = normalized(
        np.concatenate((heads["FP32 CLS"], heads["FP32 patch mean"]), axis=1)
    )
    logger = trt.Logger(trt.Logger.ERROR)
    runtime = trt.Runtime(logger)
    engines = {name: measure_engine(path, pixels, runtime)[0]
               for name, path in (("ComicBox", args.comicbox), ("Meta-derived", args.meta))}
    validation = [i for i, row in enumerate(rows) if row["split"] == "validation"]
    test = [i for i, row in enumerate(rows) if row["split"] == "test"]
    cases = {**engines, **heads}
    for name, vectors in engines.items():
        cases[f"{name}, centered"] = normalized(vectors - vectors[validation].mean(axis=0))

    def cosine_stats(a, b):
        sims = np.einsum("ij,ij->i", a, b)
        return {"min": float(sims.min()), "mean": float(sims.mean()), "max": float(sims.max())}

    fidelity = {
        name: {head: cosine_stats(vectors, heads[head]) for head in ("FP32 CLS", "FP32 patch mean")}
        for name, vectors in engines.items()
    }
    print("Fidelity against each reference head:", fidelity, flush=True)

    comparisons = {}
    for name, vectors in cases.items():
        evaluation = evaluate(rows, vectors, organizer.group_images)
        tuned = evaluation["test_tuned"]
        extended = evaluate(rows, vectors, organizer.group_images, thresholds=range(0, 99))["test_tuned"]
        threshold = tuned["threshold"]
        rng = np.random.default_rng(826)
        scores = []
        for _ in range(32):
            order = rng.permutation(test)
            expected = [rows[index]["expected_group"] for index in order]
            encoded = [(rows[index]["filename"], None, vectors[index]) for index in order]
            groups = organizer.group_images(encoded, threshold)
            scores.append(score(expected, assignment(groups, len(order)))["f1"])
        expected = [rows[i]["expected_group"] for i in test]
        dot = vectors[test] @ vectors[test].T
        same = [dot[i, j] for i, j in combinations(range(len(test)), 2) if expected[i] == expected[j]]
        different = [dot[i, j] for i, j in combinations(range(len(test)), 2) if expected[i] != expected[j]]
        comparisons[name] = {
            "tuned": tuned, "extended_tuned": extended, "nearest_correct": evaluation["nearest_correct"],
            "nearest_queries": evaluation["nearest_queries"], "order_stress": {
                "min_f1": min(scores), "median_f1": float(np.median(scores)), "max_f1": max(scores),
            },
            "same_group_similarity_quartiles": np.percentile(same, [25, 50, 75]).tolist(),
            "different_group_similarity_quartiles": np.percentile(different, [25, 50, 75]).tolist(),
        }
    Path("claim-audit.json").write_text(json.dumps({"fidelity": fidelity, "comparisons": comparisons}, indent=2) + "\n")


if __name__ == "__main__":
    main()
