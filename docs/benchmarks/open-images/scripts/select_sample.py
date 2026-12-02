"""Select and fetch the labeled Open Images sample without downloading the full dataset."""

import argparse
import csv
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import urllib.request

TARGETS = ("Bicycle", "Dog", "Boat", "Guitar")
DISTRACTORS = ("Motorcycle", "Cat", "Violin", "Helicopter", "Flower", "Laptop", "Pizza", "Fire hydrant")
SPLITS = ("validation", "test")
SEED = "open-images-dinov3-01"
CDN = "https://open-images-dataset.s3.amazonaws.com"
NAMES_URL = "https://storage.googleapis.com/openimages/v7/oidv7-class-descriptions.csv"
BOXES_URL = "https://storage.googleapis.com/openimages/v5/{split}-annotations-bbox.csv"


def fetch(url):
    with urllib.request.urlopen(url, timeout=20) as response:
        return response.read()


def candidates(annotations, split, codes):
    labels = defaultdict(set)
    areas = defaultdict(dict)
    with annotations.open(newline="") as source:
        for row in csv.DictReader(source):
            label = codes.get(row["LabelName"])
            if label is None:
                continue
            image = row["ImageID"]
            labels[image].add(label)
            xmin, ymin, xmax, ymax = (float(row[k]) for k in ("XMin", "YMin", "XMax", "YMax"))
            area = (xmax - xmin) * (ymax - ymin)
            if row["IsDepiction"] == "0" and area >= .12 and all(
                .2 <= center <= .8 for center in ((xmin+xmax)/2, (ymin+ymax)/2)
            ):
                areas[image][label] = max(area, areas[image].get(label, 0.0))
    return {
        label: sorted(
            ((image, values[label]) for image, values in areas.items() if label in values and labels[image] == {label}),
            key=lambda item: sha256(f"{SEED}/{split}/{item[0]}".encode()).digest(),
        )
        for label in TARGETS + DISTRACTORS
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", required=True, type=Path, help="Directory for Open Images annotation CSVs")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    (args.output / "images").mkdir(parents=True, exist_ok=True)
    args.annotations.mkdir(parents=True, exist_ok=True)
    classes = args.annotations / "classes.csv"
    if not classes.exists():
        classes.write_bytes(fetch(NAMES_URL))
    codes = {
        row["LabelName"]: row["DisplayName"] for row in csv.DictReader(classes.open())
        if row["DisplayName"] in TARGETS + DISTRACTORS
    }
    selected, seen = [], set()

    def download(entry):
        split, label, image, area = entry
        url = f"{CDN}/{split}/{image}.jpg"
        data = fetch(url)
        if not data.startswith(b"\xff\xd8"):
            raise ValueError(f"Invalid JPEG at {url}")
        return split, label, image, area, url, data, sha256(data).hexdigest()

    with ThreadPoolExecutor(max_workers=12) as pool:
        for split in SPLITS:
            boxes = args.annotations / f"{split}-boxes.csv"
            if not boxes.exists():
                boxes.write_bytes(fetch(BOXES_URL.format(split=split)))
            options = candidates(boxes, split, codes)
            for label, entries in options.items():
                goal = 10 if label in TARGETS else 1
                entries = [(split, label, image, area) for image, area in entries[:goal + 3]]
                count = 0
                for _, _, image, area, url, data, digest in pool.map(download, entries):
                    if digest in seen:
                        continue
                    seen.add(digest)
                    path = f"{image}.jpg"
                    (args.output / "images" / path).write_bytes(data)
                    group = label if label in TARGETS else f"Unmatched/{label}"
                    selected.append((split, image, path, label, group, f"{area:.6f}", url, digest))
                    count += 1
                    if count == goal:
                        break
                if count != goal:
                    raise RuntimeError(f"Selected {count} of {goal} images for {split} {label}.")

    with (args.output / "sample.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("split", "image_id", "filename", "label", "expected_group", "box_area", "url", "sha256"))
        writer.writerows(sorted(selected, key=lambda row: (row[0], row[2])))
    print(f"Selected {len(selected)} distinct Open Images photos.")


if __name__ == "__main__":
    main()
