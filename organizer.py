from contextlib import nullcontext
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageOps
import torch

import comfy.model_management
import comfy.utils

from .uploads import UPLOADS


DESTINATION = "By Theme"
ENCODE_BATCH = 8
MAX_PREVIEW_GROUPS = 12
PHOTO_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".avif", ".heic", ".heif", ".gif"}


def scan_images(root, status=None):
    paths = []
    errors = []
    for directory, folders, files in os.walk(root, onerror=errors.append):
        parent = Path(directory)
        folders[:] = [
            name for name in folders
            if not name.startswith(".")
            and name != UPLOADS
            and parent / name != root / DESTINATION
            and not (parent / name).is_symlink()
        ]
        for name in files:
            path = parent / name
            if path.suffix.lower() in PHOTO_EXTENSIONS and not name.startswith(".") and not path.is_symlink():
                if path.is_file():
                    paths.append(path)
                    if status is not None and len(paths) % 64 == 0:
                        status("scanning", found=len(paths))
    return sorted(paths, key=lambda path: (str(path).casefold(), str(path))), [str(error) for error in errors]


def signature(path):
    info = path.stat(follow_symlinks=False)
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def encode_images(paths, root, clip_vision, status=None):
    encoded = []
    errors = []
    progress = comfy.utils.ProgressBar(len(paths))
    size = clip_vision.image_size
    prepare_image = getattr(clip_vision, "prepare_image", None)
    for start in range(0, len(paths), ENCODE_BATCH):
        comfy.model_management.throw_exception_if_processing_interrupted()
        images = []
        batch = []
        for path in paths[start:start + ENCODE_BATCH]:
            try:
                before = signature(path)
                with Image.open(path) as source:
                    image = ImageOps.exif_transpose(source).convert("RGB")
                    if prepare_image is not None:
                        square = prepare_image(image)
                    else:
                        square = ImageOps.pad(image, (size, size), Image.Resampling.LANCZOS, color="#727272")
                if before != signature(path):
                    raise OSError("image changed while it was being read")
                batch.append((path, before))
                images.append(np.asarray(square))
            except (OSError, ValueError, Image.DecompressionBombError) as error:
                errors.append(f"{path.relative_to(root)} — {error}")
        if images:
            pixels = torch.from_numpy(np.stack(images)).float().div_(255)
            result = clip_vision.encode_image(pixels, crop=False).image_embeds
            if result is None or result.ndim != 2:
                raise ValueError("Choose a vision model that provides one image embedding per photo.")
            features = result.detach().float().cpu().numpy()
            for (path, before), vector in zip(batch, features, strict=True):
                norm = np.linalg.norm(vector)
                if not np.isfinite(norm) or norm <= 0:
                    errors.append(f"{path.relative_to(root)} — no usable visual embedding")
                    continue
                encoded.append((path, before, vector / norm))
        done = min(start + ENCODE_BATCH, len(paths))
        progress.update_absolute(done, len(paths))
        if status is not None:
            status("preparing", done=done, total=len(paths), prepared=len(encoded), skipped=len(errors))
    return encoded, errors


def group_images(encoded, threshold, status=None):
    if not encoded:
        return []
    vectors = np.stack([item[2] for item in encoded])
    centroids = np.empty_like(vectors)
    sums = np.empty_like(vectors)
    groups = []
    for i, vector in enumerate(vectors):
        if i % 64 == 0:
            comfy.model_management.throw_exception_if_processing_interrupted()
            if status is not None:
                status("grouping", done=i, total=len(encoded))
        if groups:
            scores = np.einsum("ij,j->i", centroids[:len(groups)], vector)
            best = int(scores.argmax())
            if scores[best] >= threshold:
                groups[best].append(i)
                sums[best] += vector
                centroids[best] = sums[best] / np.linalg.norm(sums[best])
                continue
        next_group = len(groups)
        centroids[next_group] = sums[next_group] = vector
        groups.append([i])
    clusters = sorted((group for group in groups if len(group) > 1), key=lambda group: (-len(group), group[0]))
    result = [(f"Theme {i:02d}", members) for i, members in enumerate(clusters, 1)]
    isolated = [group[0] for group in groups if len(group) == 1]
    if isolated:
        result.append(("Unmatched", isolated))
    return result


def make_preview(groups, encoded):
    shown = groups[:MAX_PREVIEW_GROUPS]
    sheet = Image.new("RGB", (560, max(len(shown), 1) * 108 + 16), "#151b24")
    draw = ImageDraw.Draw(sheet)
    if not shown:
        draw.text((16, 18), "No unorganized images found", fill="#f5f7fb")
    for row, (label, members) in enumerate(shown):
        y = 12 + row * 108
        draw.text((15, y + 24), label, fill="#f5f7fb")
        draw.text((15, y + 44), f"{len(members)} images", fill="#a9b5c7")
        for index, member in enumerate(members[:3]):
            x = 142 + 136 * index
            try:
                with Image.open(encoded[member][0]) as image:
                    thumb = ImageOps.pad(
                        ImageOps.exif_transpose(image).convert("RGB"),
                        (128, 92),
                        Image.Resampling.LANCZOS,
                        color="#202733",
                    )
                sheet.paste(thumb, (x, y))
            except (OSError, ValueError, Image.DecompressionBombError):
                draw.text((x, y + 28), "Preview unavailable", fill="#a9b5c7")
    return torch.from_numpy(np.array(sheet)).unsqueeze(0).float().div_(255)


def plan_groups(run, groups, encoded):
    plan = []
    for label, members in groups:
        used_names = set()
        for member in members:
            source, original_signature, _ = encoded[member]
            name = source.name
            index = 2
            while name.casefold() in used_names:
                name = f"{source.stem} ({index}){source.suffix}"
                index += 1
            used_names.add(name.casefold())
            plan.append((source, run / label / name, original_signature))
    return plan


def move_groups(root, out, groups, encoded):
    out.mkdir(exist_ok=True)
    if out.is_symlink() or not out.is_dir():
        raise ValueError(f"{DESTINATION} must be a regular folder inside the source.")
    stamp = datetime.now().strftime("%Y-%m-%d %H%M%S")
    run = Path(tempfile.mkdtemp(prefix=f"{stamp} ", dir=out))
    plan = plan_groups(run, groups, encoded)
    manifest = run / "move-plan.json"
    manifest.write_text(json.dumps([
        {"from": str(source.relative_to(root)), "to": str(target.relative_to(root))}
        for source, target, _ in plan
    ], indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    errors = []
    moved = 0
    progress = comfy.utils.ProgressBar(len(plan))
    for source, target, original_signature in plan:
        comfy.model_management.throw_exception_if_processing_interrupted()
        try:
            if source.is_symlink() or not source.resolve(strict=True).is_relative_to(root):
                raise OSError("source is no longer inside the selected folder")
            if signature(source) != original_signature:
                raise OSError("image changed after it was evaluated")
            target.parent.mkdir(exist_ok=True)
            target.touch(exist_ok=False)
            try:
                shutil.move(str(source), str(target))
            except BaseException:
                if source.exists():
                    target.unlink(missing_ok=True)
                raise
            moved += 1
        except OSError as error:
            errors.append(f"{source.relative_to(root)} — {error}")
        finally:
            progress.update(1)
    return run, moved, errors


def organize_images(
    root, clip_vision, similarity, action, local_upload=None, vision_backend="CLIP ViT-H/14",
    requested_backend=None, engine_selection=None, status=None,
):
    out = root / DESTINATION
    if out.is_symlink() or (out.exists() and not out.is_dir()):
        raise ValueError(f"{DESTINATION} must be a regular folder inside the source.")

    if status is not None:
        status("scanning", found=0)
    photos, errors = scan_images(root, status)
    if status is not None:
        status("preparing", done=0, total=len(photos), prepared=0, skipped=0)
    if photos:
        open_encoder = getattr(clip_vision, "open_encoder", None)
        with (open_encoder() if open_encoder else nullcontext(clip_vision)) as encoder:
            encoded, more_errors = encode_images(photos, root, encoder, status)
            del encoder
        errors.extend(more_errors)
    else:
        encoded = []
    groups = group_images(encoded, similarity, status)
    if status is not None:
        status("contact_sheet", prepared=len(encoded))
    preview = make_preview(groups, encoded)
    report = [str(root), f"Similarity threshold: {similarity:.2f}", f"Images evaluated: {len(encoded)}"]
    unmatched = next((len(members) for label, members in groups if label == "Unmatched"), 0)
    group_count = sum(label != "Unmatched" for label, _ in groups)
    engine_filename = getattr(clip_vision, "engine_filename", None)
    report.extend([
        f"Vision backend: {vision_backend}",
        f"{len(encoded) - unmatched} images in {group_count} groups · {unmatched} unmatched",
    ])
    if engine_filename is not None:
        report.append(f"TensorRT engine: {engine_filename}")
    if requested_backend is not None and requested_backend != vision_backend:
        report.append("Auto used CLIP because it could not open the configured TensorRT engine.")
    if local_upload:
        report.append("Preview only. Use Apply groups on this computer to move the originals.")
    elif action == "Move into theme folders" and groups:
        run, moved, move_errors = move_groups(root, out, groups, encoded)
        errors.extend(move_errors)
        report.extend([f"Destination: {run}", f"Images moved: {moved}", f"Move plan: {run / 'move-plan.json'}"])
    elif action == "Preview":
        report.extend([f"Destination on move: {out}", "Preview only."])
    else:
        report.append("No images to move.")
    if len(groups) > MAX_PREVIEW_GROUPS:
        report.append(f"Contact sheet shows the first {MAX_PREVIEW_GROUPS} groups.")
    for label, members in groups:
        examples = ", ".join(str(encoded[i][0].relative_to(root)) for i in members[:3])
        report.append(f"{label} — {len(members)} images · {examples}")
    if errors:
        report.extend([f"Skipped or failed: {len(errors)}", *errors[:20]])
    result = ("\n".join(report), preview)
    if local_upload:
        plan = [
            {"from": source.relative_to(root).as_posix(), "to": target.as_posix()}
            for source, target, _ in plan_groups(Path(), groups, encoded)
        ]
        result = {"ui": {"photo_organizer_plan": [{
            "upload": local_upload, "similarity": similarity, "vision_backend": requested_backend or vision_backend,
            "vision_engine": engine_selection, "moves": plan,
        }]}, "result": result}
    if status is not None:
        status("ready", prepared=len(encoded), skipped=len(photos) - len(encoded))
    return result
