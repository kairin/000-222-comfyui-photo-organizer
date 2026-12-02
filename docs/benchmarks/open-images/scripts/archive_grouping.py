"""Preserve source images and both engines' grouping results as physical copies."""

import argparse
from collections import Counter
import csv
from hashlib import file_digest
import importlib.util
import json
from pathlib import Path
import shutil
import sys


NAMES = {"ComicBox": "ComicBox", "Meta-derived": "Meta-derived",
         "comicbox": "ComicBox", "meta": "Meta-derived"}


def verified_copy(source, destination, digest=None):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        temporary = destination.with_suffix(destination.suffix + ".part")
        shutil.copy2(source, temporary)
        temporary.replace(destination)
    if digest:
        with destination.open("rb") as file:
            if file_digest(file, "sha256").hexdigest() != digest:
                raise ValueError(f"Checksum mismatch in {destination}.")


def load_grouper(source):
    sys.path.insert(0, str(source.resolve().parents[2]))
    spec = importlib.util.spec_from_file_location("theme_organizer", source)
    organizer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(organizer)
    return organizer.group_images


def assignments(rows, key, result, group_images):
    if group_images is None:
        return {"validation": result["calibration"]["assignments"], "test": result["test_tuned"]["assignments"]}
    import numpy as np
    features = np.load(f"{key}-embeddings.npy", mmap_mode="r")
    cutoff = result["test_ui"]["threshold"]
    outputs = {}
    for split in ("validation", "test"):
        positions = [i for i, row in enumerate(rows) if row["split"] == split]
        encoded = [(rows[i]["filename"], None, features[i]) for i in positions]
        outputs[split] = {
            rows[positions[index]]["image_id"]: group
            for group, indexes in group_images(encoded, cutoff)
            for index in indexes
        }
    assert outputs["test"] == result["test_ui"]["assignments"]
    return outputs


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--grouping-source", type=Path, help="Installed organizer source for the 10,000-photo run")
    cli.add_argument("--before-only", action="store_true", help="Preserve inputs before grouping has completed")
    args = cli.parse_args()
    rows = sorted(csv.DictReader(Path("sample.csv").open()), key=lambda row: row["filename"])
    root = Path("evidence")
    before = root / "before-grouping"
    original_ids = {row["filename"]: row for row in rows}
    for source in sorted(Path("images").glob("*.jpg")):
        if source.name in original_ids:
            row = original_ids[source.name]
            verified_copy(source, before / row["split"] / source.name, row["sha256"])
        else:
            verified_copy(source, before / "excluded-downloads" / source.name)
    for name in ("classes.csv", "labels.csv", "validation-boxes.csv", "test-boxes.csv"):
        source = Path(name)
        if source.is_file():
            verified_copy(source, before / "annotations" / name)
    verified_copy(Path("sample.csv"), before / "sample.csv")

    input_count = sum(1 for split in ("validation", "test") for _ in (before / split).glob("*.jpg"))
    assert input_count == len(rows), (input_count, len(rows))
    print(f"Archived {input_count:,} benchmark inputs before grouping.", flush=True)
    if args.before_only:
        return

    results = json.loads(Path("results.json").read_text())["engines"]
    group_images = load_grouper(args.grouping_source) if args.grouping_source else None
    by_engine = {
        NAMES[key]: assignments(rows, key, result, group_images)
        for key, result in results.items()
    }
    totals = Counter((row["split"], row["expected_group"]) for row in rows)
    counts = {}
    for engine, partition in by_engine.items():
        labels = Counter()
        groups = Counter()
        for row in rows:
            split, image, label = row["split"], row["image_id"], row["expected_group"]
            group = partition[split][image]
            scoring_group = image if group == "Unmatched" else group
            labels[(split, scoring_group, label)] += 1
            groups[(split, scoring_group)] += 1
        counts[engine] = labels, groups

    order = ("ComicBox", "Meta-derived")
    with (root / "comparison-misses.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("split", "image_id", "label", "same_label_peers",
                         "comicbox_group", "comicbox_copied_file", "comicbox_missed_peers", "comicbox_wrong_joins",
                         "meta_group", "meta_copied_file", "meta_missed_peers", "meta_wrong_joins"))
        for row in rows:
            split, image, label = row["split"], row["image_id"], row["expected_group"]
            expected = totals[(split, label)]
            entry = [split, image, row["label"], expected - 1]
            for engine in order:
                group = by_engine[engine][split][image]
                scoring_group = image if group == "Unmatched" else group
                labels, groups = counts[engine]
                correct = labels[(split, scoring_group, label)]
                target = root / "after-grouping" / engine / split / group / row["filename"]
                verified_copy(Path("images") / row["filename"], target, row["sha256"])
                entry.extend((group, str(target.relative_to(root)), expected-correct,
                              groups[(split, scoring_group)]-correct))
            writer.writerow(entry)
    for engine in order:
        count = sum(1 for _ in (root / "after-grouping" / engine).rglob("*.jpg"))
        assert count == len(rows), (engine, count)
    print(f"Archived {len(rows):,} images in each of the two grouped outputs.", flush=True)


if __name__ == "__main__":
    main()
