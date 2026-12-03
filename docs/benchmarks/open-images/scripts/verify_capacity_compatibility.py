"""Validate collected real compatibility evidence before publishing it.

The producer is deliberately separate from this gate: browser Apply/stale
checks need a connected ComfyUI client, while Preview and upload checks run in
the isolated Spark process.  This script refuses to create the canonical JSON
until all independently recorded checks have passed.
"""

import argparse
import asyncio
import csv
import json
import re
import secrets
import sys
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch


def move_plan(organizer, folder, groups, encoded):
    return [
        {"from": source.relative_to(folder).as_posix(), "to": target.as_posix()}
        for source, target, _ in organizer.plan_groups(Path(), groups, encoded)
    ]


def sample_paths(sample, count):
    with sample.open(newline="") as source:
        rows = list(csv.DictReader(source))[:count]
    paths = [sample.parent / "images" / row["filename"] for row in rows]
    if len(paths) != count or any(not path.is_file() for path in paths):
        raise ValueError(f"Need {count} readable files from the verified sample")
    return paths


def encoder_runtime(package):
    adapter = sys.modules[f"{package.__name__}.dinov3"]
    resolve = getattr(adapter, "tensorrt_runtime", None)
    if resolve is not None:
        return resolve()
    # A pre-feature baseline can lack the runtime resolver.
    try:
        import tensorrt
    except ImportError:
        from custom_nodes.spark_tensorrt_vision import load_tensorrt

        return load_tensorrt()
    return tensorrt


def preview_baseline_and_candidate(baseline_dir, node_dir, sample):
    """Execute independent pre-feature and candidate batch-eight Previews.

    This imports the installed baseline and staged candidate under separate
    module names.  It is not a comparison of the candidate with itself.
    """
    import folder_paths
    from compare_previews import load_package, stage

    def preview(package, folder):
        runtime = encoder_runtime(package)
        organizer = sys.modules[f"{package.__name__}.organizer"]
        calls, captured = [], {}
        original_group = organizer.group_images
        original_enqueue = runtime.IExecutionContext.execute_async_v3

        def grouped(encoded, *args, **kwargs):
            result = original_group(encoded, *args, **kwargs)
            names = [item[0].name for item in encoded]
            captured["order"] = names
            captured["groups"] = {
                name: [names[index] for index in members] for name, members in result
            }
            captured["moves"] = move_plan(organizer, folder, result, encoded)
            return result

        def enqueue(context, *args, **kwargs):
            ok = original_enqueue(context, *args, **kwargs)
            if ok:
                calls.append(int(context.get_tensor_shape("pixel_values")[0]))
            return ok

        node = package.PhotoFolderOrganizer()
        with (
            patch.object(organizer, "group_images", grouped),
            patch.object(runtime.IExecutionContext, "execute_async_v3", enqueue),
        ):
            _, sheet = node.organize(
                str(folder),
                0.13,
                "Preview",
                vision_backend=node.DINO,
                dinov3_vision=package.DinoTensorRT("dinov3_vit7b16_batch8.plan"),
            )
        return {
            "calls": calls,
            "order": captured["order"],
            "groups": captured["groups"],
            "sheet_sha256": sha256(sheet.detach().cpu().numpy().tobytes()).hexdigest(),
            "moves": captured["moves"],
        }

    if baseline_dir.resolve() == node_dir.resolve():
        raise ValueError(
            "Baseline and candidate must be distinct installed directories"
        )
    paths = sample_paths(sample, 33)
    with TemporaryDirectory(prefix="organizer-compat-") as temporary:
        root = Path(temporary)
        folder_paths.set_input_directory(str(root))
        baseline_folder, candidate_folder = root / "baseline", root / "candidate"
        stage(paths, baseline_folder)
        stage(paths, candidate_folder)
        baseline = load_package(
            baseline_dir.resolve(), "photo_organizer_compat_baseline"
        )
        if (
            Path(sys.modules[f"{baseline.__name__}.organizer"].__file__).parent
            != baseline_dir.resolve()
        ):
            raise AssertionError(
                "Baseline organizer was not imported from the requested pre-feature directory"
            )
        baseline_result = preview(baseline, baseline_folder)
        candidate = load_package(node_dir.resolve(), "photo_organizer_compat_candidate")
        if (
            Path(sys.modules[f"{candidate.__name__}.organizer"].__file__).parent
            != node_dir.resolve()
        ):
            raise AssertionError(
                "Candidate organizer was not imported from the requested staged directory"
            )
        candidate_result = preview(candidate, candidate_folder)
    return {
        "source": str(baseline_dir),
        "explicit_eight_calls": candidate_result["calls"],
        "baseline_explicit_eight_calls": baseline_result["calls"],
        "ordered_paths_match": len(candidate_result["order"]) == len(paths)
        and candidate_result["order"] == baseline_result["order"],
        "group_memberships_match": candidate_result["groups"]
        == baseline_result["groups"],
        "contact_sheet_match": candidate_result["sheet_sha256"]
        == baseline_result["sheet_sha256"],
        "move_plan_match": candidate_result["moves"] == baseline_result["moves"],
        "move_count": len(candidate_result["moves"]),
        "explicit_eight_contact_sheet_sha256": candidate_result["sheet_sha256"],
    }


def expect_failure(action, error_types, message):
    try:
        action()
    except error_types as error:
        if message not in str(error):
            raise
        return str(error)
    raise AssertionError(f"Expected failure containing {message!r}")


def file_inventory(root):
    return {
        path.relative_to(root).as_posix(): sha256(path.read_bytes()).hexdigest()
        for path in root.rglob("*")
        if path.is_file()
    }


async def validate_routes(package, server, root, paths, clip):
    from aiohttp import FormData
    from aiohttp.test_utils import TestClient, TestServer

    node = package.PhotoFolderOrganizer()
    before = {path.name: sha256(path.read_bytes()).hexdigest() for path in paths}
    async with TestClient(TestServer(server.app)) as client:
        response = await client.post(
            "/photo-organizer/uploads",
            headers={"X-Photo-Organizer-Client": "browser"},
        )
        assert response.status == 200
        upload = await response.json()
        folder = root / upload["folder"]
        for path in paths:
            form = FormData()
            form.add_field(
                "image",
                path.read_bytes(),
                filename=path.name,
                content_type="application/octet-stream",
            )
            form.add_field("type", "input")
            form.add_field("subfolder", upload["folder"])
            response = await client.post("/upload/image", data=form)
            assert response.status == 200
            assert (await response.json())["name"] == path.name

        result = node.organize(upload["folder"], 0.13, "Preview", clip_vision=clip)
        (envelope,) = result["ui"]["photo_organizer_plan"]
        report, sheet = result["result"]
        moves = envelope["moves"]
        preview_envelope = (
            set(result) == {"ui", "result"}
            and set(envelope)
            == {
                "upload",
                "similarity",
                "vision_backend",
                "vision_engine",
                "resolved_vision_engine",
                "moves",
            }
            and envelope["upload"] == upload["id"]
            and envelope["similarity"] == 0.13
            and envelope["vision_backend"] == node.CLIP
            and envelope["vision_engine"] is None
            and envelope["resolved_vision_engine"] is None
            and "Use Apply groups on this computer" in report
            and sheet.ndim == 4
            and {move["from"] for move in moves} == set(before)
            and len({move["to"] for move in moves}) == len(before)
            and file_inventory(folder) == before
        )
        response = await client.delete(
            f"/photo-organizer/uploads/{upload['id']}",
            headers={"X-Photo-Organizer-Cleanup": upload["cleanup_token"]},
        )
        await response.read()
        return {
            "preview_envelope": preview_envelope,
            "planned_upload_move_count": len(moves),
            "cleanup_status": response.status,
            "cleanup_complete": response.status == 204
            and not any(folder.parent.parent.iterdir()),
        }


def produce_backend(baseline_dir, node_dir, sample, clip_name):
    result = {
        "baseline": preview_baseline_and_candidate(baseline_dir, node_dir, sample)
    }
    result.update(asyncio.run(check_candidate(node_dir, sample, clip_name)))
    return result


async def check_candidate(node_dir, sample, clip_name):
    import comfy.clip_vision
    import comfy.model_management
    import folder_paths
    from app.assets.manager import NoAssets
    from comfy.cli_args import args
    from compare_previews import load_package, stage
    from server import PromptServer

    paths = sample_paths(sample, 3)
    with TemporaryDirectory(prefix="organizer-compat-") as temporary:
        root = Path(temporary)
        folder_paths.set_input_directory(str(root))
        folder_paths.set_output_directory(str(root / "output"))
        folder_paths.set_temp_directory(str(root / "temp"))
        folder_paths.set_user_directory(str(root / "user"))
        server = PromptServer(asyncio.get_running_loop(), NoAssets(args))
        package = load_package(
            node_dir.resolve(), "photo_organizer_compat_routes", server
        )
        trt = encoder_runtime(package)
        server.add_routes()
        organizer = sys.modules[f"{package.__name__}.organizer"]
        node = package.PhotoFolderOrganizer()
        folder = root / "server-folder"
        stage(paths, folder)
        original_paths = file_inventory(folder)
        unrelated = folder / "keep.txt"
        unrelated.write_text("outside the reviewed photo set", encoding="utf-8")
        original_files = file_inventory(folder)
        missing = package.DinoTensorRT(f"compat-missing-{secrets.token_hex(12)}.plan")
        manual_failure = expect_failure(
            lambda: node.organize(
                str(folder),
                0.13,
                "Preview",
                vision_backend=node.DINO,
                dinov3_vision=missing,
            ),
            (FileNotFoundError, ValueError, RuntimeError),
            missing.engine,
        )
        auto_failure = expect_failure(
            lambda: node.organize(
                str(folder),
                0.13,
                "Preview",
                vision_backend=node.AUTO,
                dinov3_vision=missing,
            ),
            (ValueError,),
            "select an installed CLIP Vision model for fallback",
        )

        empty = root / "empty"
        empty.mkdir()
        with patch.object(trt.IExecutionContext, "execute_async_v3") as enqueue:
            empty_report, _ = node.organize(
                str(empty),
                0.13,
                "Move into theme folders",
                vision_backend=node.DINO,
                dinov3_vision=package.DinoTensorRT("dinov3_vit7b16_batch8.plan"),
            )
            zero_calls = enqueue.call_count == 0
        assert (
            "Images evaluated: 0" in empty_report
            and "No images to move." in empty_report
        )

        assert "Capacity: 8" in empty_report and "GPU memory: No inference measurement" in empty_report
        expect_failure(
            lambda: node.organize(
                str(empty), 0.13, "Preview", vision_backend=node.DINO, dinov3_vision=missing
            ),
            (RuntimeError,),
            missing.engine,
        )

        clip_path = folder_paths.get_full_path_or_raise("clip_vision", clip_name)
        clip = comfy.clip_vision.load(clip_path)
        if clip is None:
            raise RuntimeError(f"ComfyUI could not load CLIP Vision model {clip_path}")
        auto_report, _ = node.organize(
            str(folder),
            0.13,
            "Preview",
            clip_vision=clip,
            vision_backend=node.AUTO,
            dinov3_vision=missing,
        )
        original_group = organizer.group_images
        reviewed = []

        def grouped(encoded, *args, **kwargs):
            groups = original_group(encoded, *args, **kwargs)
            reviewed.extend(move_plan(organizer, folder, groups, encoded))
            return groups

        with patch.object(organizer, "group_images", grouped):
            forced_report, _ = node.organize(
                str(folder),
                0.13,
                "Preview",
                clip_vision=clip,
                vision_backend=node.CLIP,
                dinov3_vision=missing,
            )
        assert file_inventory(folder) == original_files
        move_report, _ = node.organize(
            str(folder),
            0.13,
            "Move into theme folders",
            clip_vision=clip,
            vision_backend=node.CLIP,
        )
        (manifest,) = folder.glob("By Theme/*/move-plan.json")
        actual = json.loads(manifest.read_text(encoding="utf-8"))
        normalized = [
            {
                "from": move["from"],
                "to": Path(move["to"])
                .relative_to(manifest.parent.relative_to(folder))
                .as_posix(),
            }
            for move in actual
        ]
        expected_files = {"keep.txt": original_files["keep.txt"]}
        expected_files[manifest.relative_to(folder).as_posix()] = sha256(
            manifest.read_bytes()
        ).hexdigest()
        expected_files.update(
            {move["to"]: original_paths[move["from"]] for move in actual}
        )
        upload = await validate_routes(package, server, root, paths, clip)
        return {
            "backends": {
                "manual_missing_fails": missing.engine in manual_failure,
                "manual_missing_error": manual_failure,
                "auto_fallback_clip": "Auto used CLIP" in auto_report
                and f"Vision backend: {node.CLIP}" in auto_report
                and f"Images evaluated: {len(paths)}" in auto_report,
                "auto_without_fallback_fails": "select an installed CLIP Vision model for fallback"
                in auto_failure,
                "auto_without_fallback_error": auto_failure,
                "forced_clip": f"Vision backend: {node.CLIP}" in forced_report
                and f"Images evaluated: {len(paths)}" in forced_report
                and "Auto used CLIP" not in forced_report,
                "clip_model": str(clip_path),
            },
            "empty": {
                "zero_calls": zero_calls,
                "no_moves": not any(empty.iterdir()),
                "report": empty_report.replace(str(empty), "<empty input>"),
            },
            "server_move": {
                "reviewed_moves_match": normalized == reviewed
                and len(reviewed) == len(paths),
                "source_changes_only_reviewed": file_inventory(folder) == expected_files
                and f"Images moved: {len(paths)}" in move_report,
                "moved_count": len(actual),
                "reviewed_moves": reviewed,
                "actual_moves": normalized,
                "source_sha256": original_paths,
            },
            "upload": upload,
        }


REQUIRED = {
    "baseline": (
        "source",
        "explicit_eight_calls",
        "ordered_paths_match",
        "group_memberships_match",
        "contact_sheet_match",
        "move_plan_match",
    ),
    "backends": (
        "manual_missing_fails",
        "auto_fallback_clip",
        "auto_without_fallback_fails",
        "forced_clip",
    ),
    "empty": ("zero_calls", "no_moves", "report"),
    "upload": ("preview_envelope", "apply_moves_match", "cleanup_complete"),
    "server_move": ("reviewed_moves_match", "source_changes_only_reviewed"),
    "browser": (
        "apply_uses_previewed_plan",
        "stale_preview_rejected",
        "upload_cleaned",
        "bytes_match",
        "move_manifest_matches",
        "shared_loader_links_preserved",
        "preview_without_report_viewer",
        "viewer_replaces_report",
    ),
}


def read_evidence(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Cannot read evidence {path}: {error}") from error
    if not isinstance(data, dict):
        raise TypeError(f"Evidence {path} must be a JSON object")
    return data


def check(data):
    missing = []
    for section, fields in REQUIRED.items():
        actual = data.get(section)
        if not isinstance(actual, dict):
            missing.append(f"{section} section")
            continue
        for field in fields:
            if field not in actual:
                missing.append(f"{section}.{field}")
            elif field in {"source", "report"}:
                if not isinstance(actual[field], str) or not actual[field].strip():
                    missing.append(f"{section}.{field} is empty")
            elif field != "explicit_eight_calls" and actual[field] is not True:
                missing.append(f"{section}.{field} did not pass")
    browser = data.get("browser")
    if isinstance(browser, dict):
        if browser.get("backend_modes") != {
            "DINOv3 TensorRT": [4, 0],
            "CLIP ViT-H/14": [0, 4],
            "Auto (prefer TensorRT)": [0, 0],
        }:
            missing.append("browser.backend_modes")
        if browser.get("viewer_batches") != [[32, 1], [1]]:
            missing.append("browser.viewer_batches")
        reports = browser.get("viewer_reports")
        if not isinstance(reports, list) or len(reports) != 2:
            missing.append("browser.viewer_reports")
        else:
            for index, (report, sizes) in enumerate(zip(reports, ("32×1, 1×1", "1×1"))):
                lines = report.splitlines() if isinstance(report, str) else []
                memory = next((line for line in lines if line.startswith("GPU memory: ")), "")
                if f"Batch sizes: {sizes}" not in lines or not (
                    re.match(r"GPU memory: peak sampled process GPU memory: [0-9]+(?:\.[0-9]+)? MiB\b", memory)
                    or re.match(r"GPU memory: unavailable(?:\s|$)", memory, re.IGNORECASE)
                ):
                    missing.append(f"browser.viewer_reports[{index}]")
    baseline = data.get("baseline")
    if not isinstance(baseline, dict):
        return missing
    if baseline.get("source") == "current":
        missing.append(
            "baseline.source must identify the pre-feature installed node, not current"
        )
    for field in ("explicit_eight_calls", "baseline_explicit_eight_calls"):
        if baseline.get(field) != [8, 8, 8, 8, 1]:
            missing.append(f"baseline.{field} must be [8, 8, 8, 8, 1]")
    return missing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backend-evidence", type=Path, help="results of an independent Spark run"
    )
    parser.add_argument(
        "--browser-evidence",
        type=Path,
        help="results of an independent connected browser run",
    )
    parser.add_argument(
        "--baseline-dir", type=Path, help="pre-feature installed node directory"
    )
    parser.add_argument(
        "--node-dir", type=Path, help="isolated staged candidate node directory"
    )
    parser.add_argument("--sample", type=Path, help="verified sample manifest")
    parser.add_argument(
        "--clip-model", default="By Use/CLIP Vision/ViT-H-14/model.safetensors"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refuse to overwrite compatibility evidence")
    if args.backend_evidence and args.browser_evidence:
        data = read_evidence(args.backend_evidence)
        browser = read_evidence(args.browser_evidence)
        data["browser"] = browser.get("browser", browser)
        data["upload"]["apply_moves_match"] = data["browser"].get(
            "apply_uses_previewed_plan"
        )
        failures = check(data)
        if failures:
            raise SystemExit(
                "Compatibility evidence is incomplete: " + "; ".join(failures)
            )
        output = {
            "method": "Real isolated Spark Preview, upload and server Move checks plus connected browser evidence.",
            "verified": True,
            **data,
        }
    elif args.baseline_dir and args.node_dir and args.sample:
        output = produce_backend(
            args.baseline_dir, args.node_dir, args.sample, args.clip_model
        )
    else:
        parser.error("Provide both evidence files or all Spark producer inputs")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(output, file, indent=2)
        file.write("\n")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
