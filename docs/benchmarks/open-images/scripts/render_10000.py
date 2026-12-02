"""Render the full benchmark metrics as a side-by-side HTML report."""

from collections import Counter
import csv
from hashlib import sha256
from html import escape
import json
from pathlib import Path


def table(headers, rows):
    head = "".join(f"<th scope='col'>{escape(str(value))}</th>" for value in headers)
    body = []
    for row in rows:
        cells = [f"<th scope='row'>{escape(str(row[0]))}</th>"]
        cells.extend(f"<td>{escape(str(value))}</td>" for value in row[1:])
        body.append(f"<tr>{''.join(cells)}</tr>")
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"


def pct(value):
    return f"{100 * value:.2f}%"


def main():
    results = json.loads(Path("results.json").read_text())
    comic, meta = (results["engines"][name] for name in ("comicbox", "meta"))
    sample = list(csv.DictReader(Path("sample.csv").open()))
    pilot = list(csv.DictReader(Path("pilot-manifest.csv").open()))
    ids = {row["image_id"] for row in sample}
    digests = {row["sha256"] for row in sample}
    assert len(ids) == len(digests) == len(sample) == 10_000
    assert not ids.intersection(row["image_id"] for row in pilot)
    assert not digests.intersection(row["sha256"] for row in pilot)
    split_counts = Counter(row["split"] for row in sample)
    expected_classes = Counter(row["expected_group"] for row in sample if row["split"] == "test")
    headings = ("Metric", "ComicBox", "Meta-derived")
    scored = []
    for key, label in (("test_080", "Shared workflow default"),
                       ("test_ui", "Cutoff calibrated within the workflow range"),
                       ("test_extended", "Cutoff calibrated with lower values allowed")):
        left, right = comic[key], meta[key]
        rows = [("Cutoff", f"{left['threshold']:.2f}", f"{right['threshold']:.2f}")]
        rows.extend((title, pct(left[field]), pct(right[field])) for field, title in (
            ("pair_f1", "Pairwise F1"), ("macro_b_cubed_f1", "Class-balanced B³ F1"),
            ("pair_precision", "Pairwise precision"), ("pair_recall", "Pairwise recall")))
        rows.extend((title, f"{left[field]:,}", f"{right[field]:,}") for field, title in (
            ("correct_joins", "Correct joins"), ("false_joins", "False joins"), ("missed_pairs", "Missed pairs")))
        scored.append(f"<h2>{label}</h2>{table(headings, rows)}")
    query_sets = [entry["nearest"]["queries"] for entry in (comic, meta)]
    assert query_sets[0].keys() == query_sets[1].keys()
    tally = Counter((value, query_sets[1][image]) for image, value in query_sets[0].items())
    overall = tuple((entry["nearest"]["correct"], entry["nearest"]["total"]) for entry in (comic, meta))
    left_ui, right_ui = comic["test_ui"], meta["test_ui"]
    per_class = []
    for label, class_size in sorted(expected_classes.items()):
        if label.startswith("Unmatched/"):
            continue
        variants = []
        for model, ui in ((comic, left_ui), (meta, right_ui)):
            group_score = ui["per_class"][label]["b_cubed_f1"]
            nearest = model["nearest"]["per_class"][label]
            variants.extend([pct(group_score), pct(nearest["correct"] / nearest["total"])])
        per_class.append((label, class_size, *variants))
    header = (
        "Expected label", "Test photos", "ComicBox B³ F1", "ComicBox nearest",
        "Meta-derived B³ F1", "Meta-derived nearest",
    )
    ranking = table(headings, [
        ("Overall nearest-neighbor match", *(f"{hit:,}/{n:,} ({pct(hit/n)})" for hit, n in overall)),
        ("Queries where only this engine matched", f"{tally[(True,False)]:,}", f"{tally[(False,True)]:,}"),
        ("Measured GPU time per image", f"{comic['milliseconds_per_image']:.2f} ms",
         f"{meta['milliseconds_per_image']:.2f} ms"),
    ])
    digest = sha256(Path("sample.csv").read_bytes()).hexdigest()
    description = (
        f"{split_counts['validation']:,} Open Images validation photos for tuning and "
        f"{split_counts['test']:,} held-out photos for scoring. The 96 pilot photos are excluded by ID and SHA-256."
    )
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>10,000-photo Open Images DINOv3 comparison</title>
<style>
:root {{font-family:system-ui,sans-serif;color:#203238;background:#f6f8f6}}
body {{max-width:1150px;margin:auto;padding:28px;line-height:1.5}}
a {{color:#225a6d}} table {{border-collapse:collapse;width:100%;margin:1em 0 1.5em;background:white}}
th,td {{padding:.45em .8em;text-align:left;border-bottom:1px solid #d5e0dd}} thead{{background:#e9efee}}
code {{overflow-wrap:anywhere}} @media(max-width:720px){{body{{padding:12px}} th,td{{padding:.3em}}}}
</style>
<h1>Open Images DINOv3 comparison</h1>
<p>{description}</p>
<h2>Nearest-neighbor ranking</h2>
{ranking}
<p>Each query searches the same test gallery. A match is a nearest image with the same reference label. Designated singletons remain in the gallery and are excluded as queries.</p>
{"".join(scored)}
<h2>Per-class results</h2>
{table(header, per_class)}
<h2>Preserved outputs and misses</h2>
<p><a href="evidence/before-grouping/">Before grouping</a> ·
<a href="evidence/after-grouping/ComicBox/">ComicBox groups</a> ·
<a href="evidence/after-grouping/Meta-derived/">Meta-derived groups</a> ·
<a href="evidence/comparison-misses.csv">Per-image misses and wrong joins</a></p>
<h2>Method and evidence</h2>
<p>Both engines use the same 256 × 256 organizer preprocessing and the installed greedy centroid grouping algorithm. Cutoffs are selected on validation by class-balanced B³ F1 with pairwise F1 breaking ties. The calibration sweeps in steps of 0.05 and refines in steps of 0.01 around the best coarse result. Pairwise F1 gives larger categories greater weight. Class-balanced B³ gives each label equal weight and excludes the designated singletons. The classes are object annotations and cannot measure event, identity, style, or edit grouping.</p>
<p>Runtime {escape(results["gpu"])} · TensorRT {escape(results["tensorrt"])} · PyTorch {escape(results["torch"])}<br>
Manifest SHA-256 <code>{digest}</code><br>
Organizer SHA-256 <code>{escape(results["organizer_sha256"])}</code></p>
<p><a href="open-images-inputs.pdf">All 10,000 photographed inputs · 100 pages</a> ·
<a href="contact-sheet-index.csv">Page, image ID, and source index</a> ·
<a href="sample.csv">Manifest and image checksums</a> ·
<a href="results.json">Raw metrics and group assignments</a></p>
<p>The 96-image pilot has the claim audit and FP32 reference check for <cite>DINOv3 ViT-7B/16 on TensorRT (DGX Spark) — Fidelity, Build Recipe, and Better Photo Grouping</cite>.</p>
<p><a href="https://storage.googleapis.com/openimages/web/download_v7.html">Open Images annotations</a> · <a href="https://github.com/cvdfoundation/open-images-dataset">CVDF image mirror</a> · <a href="https://huggingface.co/comicbox/dinov3-vit7b16-onnx">ComicBox export</a> · <a href="https://huggingface.co/facebook/dinov3-vit7b16-pretrain-lvd1689m">Original Meta checkpoint</a></p></html>"""
    Path("comparison.html").write_text(page)
    print("10,000-image comparison rendered.", flush=True)


if __name__ == "__main__":
    main()
