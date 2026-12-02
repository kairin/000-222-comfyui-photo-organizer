"""Compare a warmed TensorRT plan against the same FP16 model in PyTorch."""

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
from mmap import ACCESS_READ, mmap
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from PIL import Image, ImageOps
import tensorrt_bindings as trt
import torch
import torch.nn.functional as F
from transformers import AutoModel


def preprocess(path):
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    width, height = image.size
    short = min(width, height)
    image = image.resize((width * 256 // short, height * 256 // short), Image.Resampling.BICUBIC)
    left, top = round((image.width - 256) / 2), round((image.height - 256) / 2)
    return np.asarray(image.crop((left, top, left + 256, top + 256)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--sample", type=Path, default=Path("sample.csv"))
    parser.add_argument("--output", type=Path, default=Path("runtime.json"))
    args = parser.parse_args()
    rows = sorted(csv.DictReader(args.sample.open()), key=lambda row: row["filename"])
    photos = []
    for row in rows:
        path = args.sample.parent / "images" / row["filename"]
        assert sha256(path.read_bytes()).hexdigest() == row["sha256"], path
        photos.append(preprocess(path))
    pixels = torch.from_numpy(np.stack(photos)).to(dtype=torch.float32, device="cuda")
    pixels = pixels.permute(0, 3, 1, 2).contiguous().div_(255)
    pixels.sub_(pixels.new_tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1))
    pixels.div_(pixels.new_tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1))
    half = pixels.half()
    torch.set_num_threads(8)
    stream = torch.cuda.current_stream()
    logger = trt.Logger(trt.Logger.ERROR)
    runtime = trt.Runtime(logger)
    started = perf_counter()
    with args.engine.open("rb") as file, mmap(file.fileno(), 0, access=ACCESS_READ) as mapping:
        engine = runtime.deserialize_cuda_engine(mapping)
    assert engine is not None
    context = engine.create_execution_context()
    assert context.set_input_shape("pixel_values", (1, 3, 256, 256))
    assert tuple(context.get_tensor_shape("embedding")) == (1, 4096)
    stream.synchronize()
    engine_setup = perf_counter() - started
    print(f"TensorRT engine ready in {engine_setup:.2f}s.", flush=True)
    started = perf_counter()
    model = AutoModel.from_pretrained(args.checkpoint, local_files_only=True,
        dtype=torch.float16, device_map={"": "cpu"}, attn_implementation="eager").eval().cuda()
    stream.synchronize()
    torch_setup = perf_counter() - started
    print(f"PyTorch model ready in {torch_setup:.2f}s.", flush=True)
    outputs = torch.empty((len(pixels), 4096), device="cuda")

    @torch.inference_mode()
    def run(mode, count):
        with torch.cuda.stream(stream):
            if mode != "TensorRT":
                attention = "eager" if mode == "PyTorch eager, batch 1" else "sdpa"
                model.set_attn_implementation(attention)
                assert model.config._attn_implementation == attention
            batch = 8 if mode == "PyTorch SDPA, batch 8" else 1
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record(stream)
            if mode == "TensorRT":
                for image, output in zip(pixels[:count], outputs[:count], strict=True):
                    assert context.set_tensor_address("pixel_values", image.data_ptr())
                    assert context.set_tensor_address("embedding", output.data_ptr())
                    assert context.execute_async_v3(stream.cuda_stream)
            else:
                for index in range(0, count, batch):
                    vector = model(pixel_values=half[index:min(index+batch, count)]).pooler_output
                    outputs[index:min(index+batch, count)].copy_(vector)
            end.record(stream)
            end.synchronize()
            assert torch.isfinite(outputs[:count]).all()
            return start.elapsed_time(end) / count

    modes = ("TensorRT", "PyTorch eager, batch 1", "PyTorch SDPA, batch 1", "PyTorch SDPA, batch 8")
    for mode in modes:
        run(mode, 8)
    times, embeddings = defaultdict(list), {}
    for trial in range(4):
        order = modes[trial:] + modes[:trial]
        for mode in order:
            milliseconds = run(mode, len(pixels))
            times[mode].append(milliseconds)
            embeddings[mode] = outputs.clone()
            print(f"Pass {trial + 1} {mode}: {milliseconds:.2f} ms/image", flush=True)
    summary = {}
    for mode in modes:
        cosine = F.cosine_similarity(embeddings[mode], embeddings["PyTorch eager, batch 1"]).clamp(-1, 1)
        summary[mode] = {
            "median_ms_per_image": median(times[mode]), "all_ms_per_image": times[mode],
            "cosine_to_fp16_eager_mean": float(cosine.mean()), "cosine_to_fp16_eager_min": float(cosine.min()),
        }
    args.output.write_text(json.dumps({
        "input_count": len(pixels), "input_size": [256, 256], "repetitions": 4,
        "sample_sha256": sha256(args.sample.read_bytes()).hexdigest(),
        "gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "tensorrt": trt.__version__,
        "setup_seconds_uncontrolled_file_cache": {"TensorRT": engine_setup, "PyTorch": torch_setup},
        "modes": summary,
    }, indent=2) + "\n")
    print("Timing and accuracy comparison complete.", flush=True)


if __name__ == "__main__":
    main()
