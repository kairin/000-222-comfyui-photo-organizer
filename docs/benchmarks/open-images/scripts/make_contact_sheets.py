"""Save every benchmark input as a numbered thumbnail in a contact-sheet PDF."""

import csv
from hashlib import sha256
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps


SIZE = (1500, 1450)
PAGE_SIZE = 100


def main():
    with Path("sample.csv").open(newline="") as file:
        rows = sorted(csv.DictReader(file), key=lambda row: (row["split"] != "validation", row["filename"]))
    assert len(rows) == 10_000
    title = ImageFont.load_default(size=28)
    subtitle = ImageFont.load_default(size=18)
    label = ImageFont.load_default(size=14)
    identifier = ImageFont.load_default(size=12)
    pages = []
    index_path = Path("contact-sheet-index.csv")
    with index_path.open("w", newline="") as index:
        writer = csv.writer(index)
        writer.writerow(("page", "position", "split", "label", "image_id", "source"))
        for start in range(0, len(rows), PAGE_SIZE):
            page_number = start // PAGE_SIZE + 1
            sheet = Image.new("RGB", SIZE, "#f2f4ef")
            draw = ImageDraw.Draw(sheet)
            draw.text((28, 16), "Open Images DINOv3 benchmark · input photos", fill="#142b33", font=title)
            batch = rows[start:start+PAGE_SIZE]
            draw.text((29, 50), f"{batch[0]['split'].title()} · page {page_number}/100 · "
                      f"images {start+1}–{start+PAGE_SIZE}", fill="#355662", font=subtitle)
            for offset, row in enumerate(batch):
                x = 26 + (offset % 10) * 145
                y = 90 + (offset // 10) * 133
                source = Path("images") / row["filename"]
                data = source.read_bytes()
                assert sha256(data).hexdigest() == row["sha256"], source
                with Image.open(source) as raw:
                    photo = ImageOps.exif_transpose(raw).convert("RGB")
                photo.thumbnail((138, 96), Image.Resampling.LANCZOS)
                draw.rectangle((x, y, x+137, y+95), fill="#e6ece8")
                sheet.paste(photo, (x+(138-photo.width)//2, y+(96-photo.height)//2))
                draw.text((x, y+96), row["label"], fill="#142b33", font=label)
                draw.text((x, y+114), row["image_id"], fill="#355662", font=identifier)
                writer.writerow((page_number, offset+1, row["split"], row["label"], row["image_id"], row["url"]))
            pages.append(sheet)
            if page_number % 10 == 0:
                print(f"Evidence sheets {page_number}/100", flush=True)
    pages[0].save("open-images-inputs.pdf", "PDF", save_all=True, append_images=pages[1:],
                  resolution=144, title="10,000 Open Images benchmark inputs", author="Benchmark")
    print("Evidence complete: 100 pages, 10,000 verified thumbnails.", flush=True)


if __name__ == "__main__":
    main()
