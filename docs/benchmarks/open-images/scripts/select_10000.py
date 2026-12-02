"""Build a 10,000-image manifest from labeled Open Images box annotations."""

import csv
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import time
from urllib.error import HTTPError

import select_sample as sample


SINGLETONS = ("Giraffe", "Elephant", "Coffee cup", "Pineapple")
ADDITIONAL = sample.DISTRACTORS
sample.DISTRACTORS = ADDITIONAL + SINGLETONS


def retrieve(split, image):
    url = f"{sample.CDN}/{split}/{image}.jpg"
    destination = Path("images") / f"{image}.jpg"
    for attempt in range(3):
        try:
            data = destination.read_bytes() if destination.exists() else sample.fetch(url)
            if not data.startswith(b"\xff\xd8") or not data.endswith(b"\xff\xd9"):
                return None
            if not destination.exists():
                temporary = destination.with_suffix(".part")
                temporary.write_bytes(data)
                temporary.replace(destination)
            return url, sha256(data).hexdigest()
        except HTTPError as error:
            if error.code in (403, 404):
                return None
            if attempt == 2:
                return None
        except (OSError, TimeoutError):
            if attempt == 2:
                return None
        time.sleep(attempt + 1)
    return None


def main():
    Path("images").mkdir(exist_ok=True)
    codes = {row["LabelName"]: row["DisplayName"] for row in csv.DictReader(Path("classes.csv").open())
             if row["DisplayName"] in sample.TARGETS + sample.DISTRACTORS}
    with Path("pilot-manifest.csv").open(newline="") as pilot:
        pilot_rows = list(csv.DictReader(pilot))
    excluded_ids = {row["image_id"] for row in pilot_rows}
    selected, used_ids = [], set()
    used_hashes = {row["sha256"] for row in pilot_rows}
    with ThreadPoolExecutor(max_workers=24) as pool:
        for split, target_count in (("validation", 2500), ("test", 7500)):
            options = sample.candidates(Path(f"{split}-boxes.csv"), split, codes)
            options = {label: [entry for entry in entries if entry[0] not in excluded_ids]
                       for label, entries in options.items()}
            extras = target_count - sum(len(options[label]) for label in sample.TARGETS) - len(SINGLETONS)
            per_label, remainder = divmod(extras, len(ADDITIONAL))
            quotas = {name:len(options[name]) for name in sample.TARGETS}
            extras_quota = {name: min(len(options[name]), per_label + (i < remainder))
                            for i, name in enumerate(ADDITIONAL)}
            deficit = extras - sum(extras_quota.values())
            for name in ("Cat", "Flower"):
                added = min(deficit, len(options[name]) - extras_quota[name])
                extras_quota[name] += added
                deficit -= added
            if deficit:
                raise RuntimeError(f"Not enough additional candidates in {split}.")
            quotas.update(extras_quota)
            quotas.update(dict.fromkeys(SINGLETONS, 1))
            replacements = 0
            order = [label for label in options if label != "Flower"] + ["Flower"]
            for label in order:
                entries = options[label]
                goal = quotas[label]
                count = 0
                index = 0
                while count < goal and index < len(entries):
                    block = entries[index:index+min(120, goal-count)]
                    index += len(block)
                    for (image, area), payload in zip(
                        block, pool.map(lambda entry:retrieve(split, entry[0]), block), strict=True
                    ):
                        if payload is None or image in used_ids or payload[1] in used_hashes:
                            continue
                        url, digest = payload
                        group = f"Unmatched/{label}" if label in SINGLETONS else label
                        selected.append((split, image, f"{image}.jpg", label, group, f"{area:.6f}", url, digest))
                        used_ids.add(image)
                        used_hashes.add(digest)
                        count += 1
                    if count % 500 == 0 or count == goal:
                        print(f"{split} {label} {count}/{goal}", flush=True)
                if count < goal and label in sample.TARGETS:
                    replacements += goal-count
                    print(f"{split}: {goal-count} unavailable or duplicate {label} entries; reallocating to Cat", flush=True)
                if count < goal and label in ADDITIONAL and label != "Flower":
                    quotas["Flower"] += goal-count
                    print(f"{split}: {goal-count} unavailable or duplicate {label} entries; reallocating to Flower", flush=True)
                elif count < goal and label not in sample.TARGETS:
                    raise RuntimeError(f"Cannot meet quota for {split} {label}: {count}/{goal}")
                if label == sample.TARGETS[-1] and replacements:
                    quotas["Cat"] += replacements
            actual = sum(row[0] == split for row in selected)
            if actual != target_count:
                raise RuntimeError(f"{split} selected {actual}/{target_count}.")
    with Path("sample.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("split", "image_id", "filename", "label", "expected_group", "box_area", "url", "sha256"))
        writer.writerows(sorted(selected, key=lambda row: (row[0], row[2])))
    print("Manifest complete: 10,000 distinct photos.", flush=True)


if __name__ == "__main__":
    main()
