"""Download the exact benchmark inputs and verify each image checksum."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import sleep
from urllib.error import URLError
from urllib.request import urlopen


def fetch(row, output):
    name = Path(row["filename"])
    if name.name != row["filename"]:
        raise ValueError(f"Expected an image filename, got {name}.")
    destination = output / name
    digest = row["sha256"]
    if destination.is_file() and sha256(destination.read_bytes()).hexdigest() == digest:
        return
    for attempt in range(3):
        try:
            with urlopen(row["url"], timeout=30) as response:
                data = response.read()
                break
        except (URLError, TimeoutError):
            if attempt == 2:
                raise
            sleep(attempt + 1)
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"Source bytes changed for {name}.")
    with NamedTemporaryFile(dir=output, delete=False) as file:
        temporary = Path(file.name)
        file.write(data)
    try:
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    output = args.manifest.parent / "images"
    output.mkdir(exist_ok=True)
    with args.manifest.open(newline="") as file:
        rows = list(csv.DictReader(file))
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for index, _ in enumerate(pool.map(lambda row: fetch(row, output), rows), 1):
            if index % 500 == 0 or index == len(rows):
                print(f"{index:,}/{len(rows):,} source photos verified.", flush=True)


if __name__ == "__main__":
    main()
