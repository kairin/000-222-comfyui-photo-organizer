"""Run legacy and batch-eight DINOv3 plans through the ComfyUI Preview node."""

import argparse
import csv
import importlib.util
import json
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import comfy.model_management
import folder_paths
import numpy as np
from aiohttp import web
from server import PromptServer

LEGACY = "dinov3_vit7b16.plan"
BATCH8 = "dinov3_vit7b16_batch8.plan"


def load_package(path, name="photo_organizer_preview_driver", server=None):
    PromptServer.instance = server or SimpleNamespace(
        routes=web.RouteTableDef(), client_id=None, send_sync=lambda *a, **k: None
    )
    spec = importlib.util.spec_from_file_location(name, path / "__init__.py")
    package = importlib.util.module_from_spec(spec)
    sys.modules[name] = package
    spec.loader.exec_module(package)
    return package


def images(sample):
    if sample.is_file():
        with sample.open(newline="") as file:
            paths = [
                sample.parent / "images" / row["filename"]
                for row in csv.DictReader(file)
            ]
    else:
        paths = list(sample.iterdir())
    return sorted(
        (path for path in paths if path.is_file()),
        key=lambda p: (p.name.casefold(), p.name),
    )


def stage(paths, folder):
    folder.mkdir(parents=True)
    if len({path.name for path in paths}) != len(paths):
        raise ValueError("Sample has duplicate filenames")
    for path in paths:
        shutil.copy2(path, folder / path.name)


def report_summary(report):
    lines = report.splitlines()
    return {
        "images": next(x for x in lines if x.startswith("Images evaluated: ")),
        "groups": next(x for x in lines if " images in " in x and " unmatched" in x),
        "skipped": next(
            (x for x in lines if x.startswith("Skipped or failed: ")), None
        ),
    }


def preview(package, folder, engine, cap, threshold):
    """Cap production profile batching and spy on real execute_async_v3 calls."""
    dino = sys.modules[package.__name__ + ".dinov3"]
    org = sys.modules[package.__name__ + ".organizer"]
    import tensorrt as trt

    old_profile, old_group = dino.profile_batch_size, org.group_images
    enqueues, captured = [], {}

    def profile(value):
        actual = old_profile(value)
        if cap > actual:
            raise ValueError(f"{engine} maximum batch is {actual}, requested {cap}")
        return cap

    def grouped(encoded, *args, **kwargs):
        result = old_group(encoded, *args, **kwargs)
        captured["vectors"] = (
            np.stack([item[2] for item in encoded]) if encoded else np.empty((0, 0))
        )
        captured["order"] = [item[0].name for item in encoded]
        captured["groups"] = {
            label: [encoded[i][0].name for i in members] for label, members in result
        }
        return result

    original_execute = trt.IExecutionContext.execute_async_v3

    def execute(context, stream):
        enqueues.append(int(context.get_tensor_shape("pixel_values")[0]))
        return original_execute(context, stream)

    with (
        patch.object(dino, "profile_batch_size", profile),
        patch.object(org, "group_images", grouped),
        patch.object(trt.IExecutionContext, "execute_async_v3", execute),
    ):
        started = perf_counter()
        report, _ = package.PhotoFolderOrganizer().organize(
            folder=str(folder),
            similarity=threshold,
            action="Preview",
            vision_backend=package.PhotoFolderOrganizer.DINO,
            dinov3_vision=package.DinoTensorRT(engine),
        )
    if (folder / "By Theme").exists():
        raise AssertionError("Preview created By Theme")
    return {
        "elapsed_seconds": perf_counter() - started,
        "report": report_summary(report),
        "actual_enqueue_batches": enqueues,
        "output_order": captured.get("order", []),
        "group_memberships": captured.get("groups", {}),
        "vectors": captured.get("vectors"),
    }


def evidence(reference, candidate):
    expected, observed = reference["vectors"], candidate["vectors"]
    if expected.shape != observed.shape:
        raise AssertionError("Replacement plan changed embedding dimensions")
    if candidate["output_order"] != reference["output_order"]:
        raise AssertionError("Replacement plan changed photo order")
    cosine = np.einsum("ij,ij->i", expected, observed).clip(-1, 1)
    before = reference["group_memberships"]
    after = candidate["group_memberships"]
    changed = {
        label: after.get(label, [])
        for label in sorted(before.keys() | after.keys())
        if before.get(label) != after.get(label)
    }
    return {
        "shape_matches": True,
        "order_matches": True,
        "ordered_cosine_mean": float(cosine.mean()),
        "ordered_cosine_min": float(cosine.min()),
        "group_memberships_match": not changed,
        "changed_group_memberships": changed,
    }


def interrupted(package, folder, engine, threshold):
    old, calls = comfy.model_management.throw_exception_if_processing_interrupted, 0

    def check():
        nonlocal calls
        calls += 1
        if calls == 4:
            raise KeyboardInterrupt(
                "preview driver interruption before final TensorRT chunk"
            )
        return old()

    with patch.object(
        comfy.model_management, "throw_exception_if_processing_interrupted", check
    ):
        try:
            preview(package, folder, engine, 8, threshold)
        except KeyboardInterrupt as error:
            return {
                "raised": type(error).__name__,
                "message": str(error),
                "production_check_calls": calls,
            }
    raise AssertionError("Interruption was not raised at production check")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--node-dir", type=Path, required=True)
    parser.add_argument("--sample", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--legacy-engine", default=LEGACY)
    parser.add_argument("--batch-engine", default=BATCH8)
    parser.add_argument("--similarity", type=float, default=0.13)
    args = parser.parse_args()
    source = images(args.sample)
    if (
        not args.node_dir.is_dir()
        or len(source) < 96
        or not 0 <= args.similarity <= 0.98
    ):
        parser.error("Need node source, 96 images, and similarity from 0 through .98")
    package = load_package(args.node_dir.resolve())
    with TemporaryDirectory(prefix="photo-organizer-preview-") as temp:
        root = Path(temp)
        folder_paths.set_input_directory(str(root))
        full = root / "full-96"
        stage(source[:96], full)
        legacy = preview(package, full, args.legacy_engine, 1, args.similarity)
        results = {
            str(size): preview(package, full, args.batch_engine, size, args.similarity)
            for size in (1, 2, 4, 8)
        }
        empty = root / "empty"
        empty.mkdir()
        empty_result = preview(package, empty, args.batch_engine, 8, args.similarity)
        partial = root / "seven-middle-bad"
        stage(source[:7], partial)
        bad = partial / f"{source[3].name}.unreadable.png"
        bad.write_bytes(b"not an image")
        if sorted(partial.iterdir(), key=lambda p: (p.name.casefold(), p.name)).index(
            bad
        ) not in range(1, 7):
            raise AssertionError("Unreadable file was not staged in sorted middle")
        partial_result = preview(
            package, partial, args.batch_engine, 8, args.similarity
        )
        one = root / "one"
        stage(source[:1], one)
        one_result = preview(package, one, args.batch_engine, 8, args.similarity)
        nine = root / "nine-interrupt"
        stage(source[:9], nine)
        interruption = interrupted(package, nine, args.batch_engine, args.similarity)
    comparisons = {size: evidence(legacy, result) for size, result in results.items()}
    if not comparisons["8"].get("group_memberships_match"):
        raise AssertionError("Full batch-eight Preview changed group memberships")
    expected = {"1": [1] * 96, "2": [2] * 48, "4": [4] * 24, "8": [8] * 12}
    if any(
        results[size]["actual_enqueue_batches"] != batches
        for size, batches in expected.items()
    ):
        raise AssertionError(
            "Observed TensorRT enqueue sizes did not match requested profile caps"
        )
    if (
        partial_result["actual_enqueue_batches"] != [7]
        or partial_result["report"]["images"] != "Images evaluated: 7"
    ):
        raise AssertionError("Partial Preview did not retain seven readable photos")
    if (
        empty_result["report"]["images"] != "Images evaluated: 0"
        or empty_result["output_order"]
    ):
        raise AssertionError("Empty Preview returned photos")
    if one_result["actual_enqueue_batches"] != [1] or one_result["output_order"] != [
        source[0].name
    ]:
        raise AssertionError("One-photo Preview did not retain its photo")
    if legacy["output_order"] != [path.name for path in source[:96]]:
        raise AssertionError("96-photo Preview changed input order")
    if partial_result["output_order"] != [path.name for path in source[:7]]:
        raise AssertionError("Unreadable input changed valid-photo membership or order")
    if partial_result["report"]["skipped"] != "Skipped or failed: 1":
        raise AssertionError("Unreadable input was not reported as skipped")
    reference = {
        "output_order": legacy["output_order"],
        "group_memberships": legacy["group_memberships"],
    }
    for result in [legacy, empty_result, one_result, partial_result, *results.values()]:
        result.pop("vectors", None)
        result.pop("output_order", None)
        result.pop("group_memberships", None)
        batches = result.pop("actual_enqueue_batches")
        result["enqueue_shape_histogram"] = {
            str(size): batches.count(size) for size in sorted(set(batches))
        }
    summary = {
        "sample": str(args.sample),
        "input_count": 96,
        "similarity": args.similarity,
        "reference_preview": reference,
        "legacy_batch_1": legacy,
        "replacement_batches": results,
        "comparison_to_legacy": comparisons,
        "edge_cases": {
            "empty": empty_result,
            "one_readable": one_result,
            "seven_readable_one_unreadable": partial_result,
            "interruption": interruption,
        },
        "verification": {
            "preview_only": True,
            "legacy_engine": args.legacy_engine,
            "batch_engine": args.batch_engine,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
