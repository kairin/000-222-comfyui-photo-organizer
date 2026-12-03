"""Build a TensorRT engine from the supported DINOv3 ViT-7B ONNX export."""

import argparse
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("onnx", type=Path, help="ONNX graph beside its external weights")
    cli.add_argument("engine", type=Path, help="Destination dinov3_vit7b16.plan")
    cli.add_argument(
        "--max-batch-size",
        choices=(1, 4, 8),
        default=1,
        type=int,
        help="Largest image batch supported by the engine, default: 1",
    )
    args = cli.parse_args()
    if not args.onnx.is_file():
        cli.error("The ONNX graph was not found.")
    if args.engine.exists():
        cli.error("The destination already exists. Choose a new path.")
    if not args.engine.parent.is_dir():
        cli.error("Create the engine's destination directory before building.")
    weights = args.onnx.with_suffix(".onnx.data")
    if not weights.is_file():
        cli.error("Keep the .onnx.data file beside its ONNX graph.")
    if shutil.disk_usage(args.engine.parent).free < weights.stat().st_size:
        cli.error("There is insufficient free space for the engine.")

    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(args.onnx.resolve())):
        for index in range(parser.num_errors):
            print(parser.get_error(index))
        raise SystemExit("TensorRT could not parse the ONNX model and its external weights.")
    if network.num_inputs != 1 or network.num_outputs != 1:
        raise SystemExit("Expected one image input and one embedding output.")
    image, result = network.get_input(0), network.get_output(0)
    if (
        image.name != "pixel_values"
        or tuple(image.shape) != (-1, 3, 256, 256)
        or image.dtype != trt.float32
        or result.name != "embedding"
        or tuple(result.shape) != (-1, 4096)
        or result.dtype != trt.float32
    ):
        raise SystemExit("The ONNX export does not match the supported DINOv3 ViT-7B signature.")
    config = builder.create_builder_config()
    config.builder_optimization_level = 0
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 * 1024**3)
    profile = builder.create_optimization_profile()
    minimum_shape = (1, 3, 256, 256)
    preferred_shape = (args.max_batch_size, 3, 256, 256)
    profile.set_shape(image.name, minimum_shape, preferred_shape, preferred_shape)
    if config.add_optimization_profile(profile) < 0:
        raise SystemExit("TensorRT rejected the batch size profile.")
    print(
        f"Building with TensorRT {trt.__version__} for batches 1 through {args.max_batch_size}.",
        flush=True,
    )
    engine = builder.build_serialized_network(network, config)
    if engine is None:
        raise SystemExit("TensorRT could not build the engine.")
    with NamedTemporaryFile(dir=args.engine.parent, delete=False) as temporary:
        path = Path(temporary.name)
        try:
            temporary.write(engine)
            temporary.close()
            args.engine.hardlink_to(path)
        finally:
            path.unlink(missing_ok=True)
    print(f"Saved {args.engine}.")


if __name__ == "__main__":
    main()
