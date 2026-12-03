"""Compare a batch-one TensorRT plan with a batch-capable replacement plan."""

import argparse
import csv
import gc
from hashlib import sha256
import json
from mmap import ACCESS_READ, mmap
from pathlib import Path
from statistics import median

import numpy as np
import tensorrt_bindings as trt
import torch
import torch.nn.functional as F
from image_preprocess import preprocess


INPUT_NAME = "pixel_values"
OUTPUT_NAME = "embedding"
INPUT_SIZE = 256
EMBEDDING_SIZE = 4096


def normalized_pixels(sample):
    rows = sorted(csv.DictReader(sample.open()), key=lambda row: row["filename"])
    images = []
    for row in rows:
        path = sample.parent / "images" / row["filename"]
        if sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Changed input: {path}")
        images.append(preprocess(path))
    pixels = torch.from_numpy(np.stack(images)).to(dtype=torch.float32, device="cuda")
    pixels = pixels.permute(0, 3, 1, 2).contiguous().div_(255)
    pixels.sub_(pixels.new_tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1))
    return pixels.div_(pixels.new_tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1))


def load_engine(path, runtime):
    with path.open("rb") as file, mmap(file.fileno(), 0, access=ACCESS_READ) as mapping:
        engine = runtime.deserialize_cuda_engine(mapping)
    if engine is None:
        raise RuntimeError(f"TensorRT could not read {path}")
    if (
        engine.num_io_tensors != 2
        or engine.get_tensor_mode(INPUT_NAME) != trt.TensorIOMode.INPUT
        or engine.get_tensor_mode(OUTPUT_NAME) != trt.TensorIOMode.OUTPUT
        or engine.get_tensor_dtype(INPUT_NAME) != trt.float32
        or engine.get_tensor_dtype(OUTPUT_NAME) != trt.float32
    ):
        raise ValueError(f"{path} does not have the expected DINOv3 TensorRT interface")
    context = engine.create_execution_context()
    if context is None:
        raise RuntimeError(f"TensorRT could not create a context for {path}")
    minimum, _, maximum = engine.get_tensor_profile_shape(INPUT_NAME, 0)
    if tuple(minimum[1:]) != (3, INPUT_SIZE, INPUT_SIZE) or tuple(maximum[1:]) != (3, INPUT_SIZE, INPUT_SIZE):
        raise ValueError(f"{path} has an incompatible {INPUT_NAME} profile")
    return {"path": path, "engine": engine, "context": context, "minimum_batch": minimum[0],
            "maximum_batch": maximum[0]}


def release_engine(plan):
    """Release a plan before deserializing the next 13 GB engine."""
    del plan["context"]
    del plan["engine"]
    gc.collect()
    torch.cuda.empty_cache()


def encode(plan, pixels, batch_size, stream):
    if not plan["minimum_batch"] <= batch_size <= plan["maximum_batch"]:
        raise ValueError(f"{plan['path']} does not support batch size {batch_size}")
    outputs = torch.empty((len(pixels), EMBEDDING_SIZE), dtype=torch.float32, device="cuda")
    enqueues = 0
    with torch.cuda.stream(stream):
        for start in range(0, len(pixels), batch_size):
            images = pixels[start:start + batch_size]
            vectors = outputs[start:start + len(images)]
            shape = tuple(images.shape)
            if not plan["context"].set_input_shape(INPUT_NAME, shape):
                raise RuntimeError(f"TensorRT rejected {shape} for {plan['path']}")
            if tuple(plan["context"].get_tensor_shape(OUTPUT_NAME)) != tuple(vectors.shape):
                raise RuntimeError(f"TensorRT returned an unexpected output shape for {plan['path']}")
            if not (
                plan["context"].set_tensor_address(INPUT_NAME, images.data_ptr())
                and plan["context"].set_tensor_address(OUTPUT_NAME, vectors.data_ptr())
                and plan["context"].execute_async_v3(stream.cuda_stream)
            ):
                raise RuntimeError(f"TensorRT could not encode batch at index {start}")
            enqueues += 1
    return outputs, enqueues


def groups(embeddings, threshold):
    labels = []
    centroids = []
    sums = []
    for vector in embeddings:
        if centroids:
            scores = np.asarray(centroids) @ vector
            choice = int(scores.argmax())
            if scores[choice] >= threshold:
                labels.append(choice)
                sums[choice] += vector
                centroids[choice] = sums[choice] / np.linalg.norm(sums[choice])
                continue
        labels.append(len(centroids))
        centroids.append(vector.copy())
        sums.append(vector.copy())
    return np.asarray(labels)


def grouping_difference(reference, candidate, threshold):
    expected = groups(reference, threshold)
    observed = groups(candidate, threshold)
    expected_pairs = expected[:, None] == expected[None, :]
    observed_pairs = observed[:, None] == observed[None, :]
    return int(np.count_nonzero(np.triu(expected_pairs != observed_pairs, k=1)))


def benchmark(name, plan, pixels, batch_size, repetitions, stream, threshold, reference=None):
    print(f"Benchmarking {name}_batch_{batch_size}.", flush=True)
    warm_count = min(len(pixels), batch_size)
    encode(plan, pixels[:warm_count], batch_size, stream)[0]
    stream.synchronize()
    timings = []
    peak_memory = 0
    embeddings = None
    enqueues = 0
    for _ in range(repetitions):
        torch.cuda.reset_peak_memory_stats()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record(stream)
        outputs, enqueues = encode(plan, pixels, batch_size, stream)
        end.record(stream)
        end.synchronize()
        timings.append(start.elapsed_time(end) / len(pixels))
        peak_memory = max(peak_memory, torch.cuda.max_memory_allocated())
        embeddings = outputs.detach().float().cpu().numpy()
    norms = np.linalg.norm(embeddings, axis=1)
    if np.any(~np.isfinite(norms)) or np.any(norms == 0):
        raise ValueError(f"{name} returned non-finite or empty embeddings")
    embeddings /= norms[:, None]
    result = {"batch_size": batch_size, "enqueues": enqueues, "median_gpu_ms_per_image": median(timings),
              "all_gpu_ms_per_image": timings, "torch_cuda_allocator_peak_bytes": peak_memory}
    if reference is not None:
        cosine = F.cosine_similarity(torch.from_numpy(embeddings), torch.from_numpy(reference)).clamp(-1, 1)
        result.update({"ordered_cosine_mean": float(cosine.mean()), "ordered_cosine_min": float(cosine.min()),
                       "grouping_pair_disagreements": grouping_difference(reference, embeddings, threshold)})
    return embeddings, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-engine", type=Path, required=True, help="Existing batch-one TensorRT plan")
    parser.add_argument("--batch-engine", type=Path, required=True, help="Replacement TensorRT plan")
    parser.add_argument("--sample", type=Path, default=Path("96/sample.csv"))
    parser.add_argument("--output", type=Path, default=Path("batching.json"))
    parser.add_argument("--threshold", type=float, default=0.13)
    parser.add_argument("--repetitions", type=int, default=4)
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1 or args.repetitions < 1:
        parser.error("--threshold must be between 0 and 1 and --repetitions must be positive")

    pixels = normalized_pixels(args.sample)
    stream = torch.cuda.current_stream()
    runtime = trt.Runtime(trt.Logger(trt.Logger.ERROR))
    legacy = load_engine(args.legacy_engine, runtime)
    if legacy["minimum_batch"] > 1 or legacy["maximum_batch"] < 1:
        raise ValueError("The legacy engine must support batch size 1")
    legacy_embeddings, legacy_result = benchmark(
        "legacy", legacy, pixels, 1, args.repetitions, stream, args.threshold
    )
    results = {"legacy_batch_1": legacy_result}
    release_engine(legacy)
    replacement = load_engine(args.batch_engine, runtime)
    for batch_size in (1, 2, 4, 8):
        if not replacement["minimum_batch"] <= batch_size <= replacement["maximum_batch"]:
            raise ValueError(f"The replacement engine must support batch size {batch_size}")
        _, results[f"replacement_batch_{batch_size}"] = benchmark(
            "replacement", replacement, pixels, batch_size, args.repetitions, stream, args.threshold,
            legacy_embeddings,
        )
    release_engine(replacement)
    args.output.write_text(json.dumps({
        "input_count": len(pixels), "sample_sha256": sha256(args.sample.read_bytes()).hexdigest(),
        "threshold": args.threshold, "repetitions": args.repetitions, "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__, "tensorrt": trt.__version__,
        "plans": {"legacy": str(args.legacy_engine), "replacement": str(args.batch_engine)},
        "memory_note": "torch_cuda_allocator_peak_bytes excludes TensorRT allocations outside PyTorch's allocator.",
        "results": results,
    }, indent=2) + "\n")
    print(f"Saved {args.output}.")


if __name__ == "__main__":
    main()
