import argparse
import os
import resource
import time
from pathlib import Path

import torch
from transformers import AutoModel


class ImageEmbedding(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, pixel_values):
        return self.model(pixel_values.to(dtype=torch.float16)).pooler_output.float()


def load_model(checkpoint, device):
    return ImageEmbedding(
        AutoModel.from_pretrained(
            checkpoint, local_files_only=True, dtype=torch.float16,
            attn_implementation="eager", device_map={"": device},
        ).eval()
    ).eval()


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("onnx", type=Path)
    args = cli.parse_args()
    if args.onnx.exists() or args.onnx.with_suffix(".onnx.data").exists():
        cli.error("The ONNX destination already contains a graph or weight file.")
    torch.set_num_threads(min(8, len(os.sched_getaffinity(0))))

    overall = time.perf_counter()
    model = load_model(args.checkpoint, "cpu")
    print(f"Load original checkpoint as FP16: {time.perf_counter() - overall:.2f}s", flush=True)
    dummy = torch.zeros((2, 3, 256, 256))
    start = time.perf_counter()
    with torch.no_grad():
        torch.onnx.export(
            model, (dummy,), args.onnx, dynamo=True, optimize=True, opset_version=18,
            input_names=["pixel_values"], output_names=["embedding"], external_data=True,
            dynamic_shapes=({0: torch.export.Dim("batch", min=1, max=4)},),
        )
    print(f"ONNX export including external weight write: {time.perf_counter() - start:.2f}s", flush=True)
    print(f"Checkpoint load and export total: {time.perf_counter() - overall:.2f}s", flush=True)
    print(f"Export peak process RSS: {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2:.2f} GiB", flush=True)
    for path in (args.onnx, args.onnx.with_suffix(".onnx.data")):
        print(f"{path.name}: {path.stat().st_size:,} bytes", flush=True)


if __name__ == "__main__":
    main()
