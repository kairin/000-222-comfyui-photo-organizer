# DINOv3 TensorRT benchmarks on NVIDIA DGX Spark

The TensorRT engine built from the original Meta checkpoint reproduced its
standard whole-image embedding. In the 96-image audit, the Meta-derived
engine averaged 0.999986 cosine similarity against Meta's FP32 CLS output,
with a minimum of 0.999688. The ComicBox engine averaged 0.999996 against
the original FP32 mean of the patch embeddings. The two engines share the
same backbone and use different pooling. [Meta model card](https://huggingface.co/facebook/dinov3-vit7b16-pretrain-lvd1689m) · [ComicBox export](https://huggingface.co/comicbox/dinov3-vit7b16-onnx)

The held-out Open Images test showed similar nearest-neighbor accuracy.
Grouping outcomes depended more on the cutoff and on how classes were
weighted. Both engines processed every one of the 10,000 benchmark photos
with finite embeddings at 256 × 256.

## 1. Engine fidelity and build

The ONNX graph generated from Meta's original checkpoint selects token 0
after the final layer normalization. The ComicBox graph averages tokens
starting at index 5, skipping CLS and the four register tokens. The audit
recomputed both heads from the same FP32 checkpoint.

| Engine | Mean cosine to FP32 CLS | Minimum to CLS | Mean cosine to FP32 patch mean | Minimum to patch mean |
| --- | ---: | ---: | ---: | ---: |
| ComicBox | 0.373864 | 0.147125 | 0.999996 | 0.999927 |
| Meta-derived | 0.999986 | 0.999688 | 0.373832 | 0.147364 |

The audit checked the pooling, fidelity, cutoff, centering, and input-order
claims in *DINOv3 ViT-7B/16 on TensorRT (DGX Spark), Fidelity, Build Recipe,
and Better Photo Grouping*. Mean-centering improved ComicBox's pairwise F1
in the wider-cutoff pilot, from 38.1% to 62.4%. It reduced the Meta-derived
engine's score from 66.5% to 41.8%. The pilot agreement against FP32
supports the 256 px FP16 conversion on these inputs. BF16, higher
resolutions, and whitening are outside these runs.

| Stage | Elapsed | Evidence |
| --- | ---: | --- |
| Download all six original Meta shards with `hf` | 4 min 11 sec across two attempts | <a href="build/01-hugging-face-download.png"><img src="build/01-hugging-face-download.png" alt="Hugging Face download timing output" width="480"></a> |
| Load in FP16 and export to ONNX | 115.92 sec | <a href="build/02-onnx-export.png"><img src="build/02-onnx-export.png" alt="ONNX export timing and memory output" width="480"></a> |
| Build the strongly typed TensorRT engine | 38.27 sec | <a href="build/03-tensorrt-build.png"><img src="build/03-tensorrt-build.png" alt="TensorRT build timing and embedding verification" width="480"></a> |

Click a capture to open it at full size. The images show the recorded
outputs from the run.
The build used TensorRT 10.13.3.9 and produced a 13,447,283,868-byte plan.
The [export script](scripts/export_original.py) and [engine builder](../../../tools/build_dinov3_engine.py)
reproduce the build with your checkpoint and output paths.

## 2. The 96-image pilot

Each split has 48 images, including 10 bicycles, 10 dogs, 10 boats, 10 guitars,
and eight distractors. The calibration split selected the cutoff by pairwise
F1. The test split scored the chosen cutoff without further tuning.

| Held-out measure | ComicBox | Meta-derived |
| --- | ---: | ---: |
| Nearest-neighbor label matches | 36 / 40 | 37 / 40 |
| Pairwise F1 in the workflow range | **38.1%** at 0.77 | 3.3% at 0.52 |
| Pairwise F1 with lower cutoffs allowed | 38.1% at 0.77 | **66.5%** at 0.11 |
| Pairwise F1 at the shared 0.80 cutoff | 35.4% | 0.0% |

[Pilot manifest](96/sample.csv) · [Metrics and assignments](96/results.json) ·
[FP32, pooling, centering and order tests](96/claim-audit.json) ·
[Per-image misses and false joins](96/comparison-misses.csv)

## 3. The independent 10,000-image run

The larger run used 2,500 validation photos for tuning and 7,500 held-out
photos for scoring. It excluded the pilot inputs by Open Images ID and
SHA-256. Label candidates were selected from the published box annotations.
Cutoffs for the larger run were selected on validation by class-balanced
B³ F1, with pairwise F1 breaking ties. Nearest-neighbor accuracy uses the
same held-out gallery for both engines and omits the four designated
singleton photos as queries.

| Held-out measure | ComicBox | Meta-derived |
| --- | ---: | ---: |
| Nearest-neighbor label matches | 7,419 / 7,496 (98.97%) | 7,441 / 7,496 (99.27%) |
| Queries where only this engine matched | 34 | 56 |
| Class-balanced grouping F1 in the workflow range | **52.6%** at 0.80 | 31.1% at 0.50 |
| Class-balanced grouping F1 with lower cutoffs allowed | 52.6% at 0.80 | **66.6%** at 0.13 |
| Pairwise F1 at those wider-range cutoffs | **32.3%** | 17.7% |
| Warm GPU time per image in the 10,000-image run | 98.69 ms | 95.10 ms |

> [!IMPORTANT]
> The nearest-neighbor gap was **0.29 percentage points**. At workflow
> cutoffs, ComicBox recovered more same-label pairs. When the lower
> **0.13 cutoff** was available, the Meta-derived engine led on
> class-balanced F1. ComicBox still recovered more same-label pairs overall.

The ratings measure object-label grouping on this dataset.
Same-event groups, person identity, style, and near-duplicates require
their own labeled test.

### Grouping errors by cutoff

Parentheses show the ComicBox and Meta-derived cutoffs in that order.
Each count is a pair of test images.

| Cutoff setting | Pairwise error | ComicBox | Meta-derived |
| --- | --- | ---: | ---: |
| Shared 0.80 (0.80 / 0.80) | Same-label pairs missed | 9,065,202 | 11,245,259 |
| Shared 0.80 (0.80 / 0.80) | Different-label pairs joined | 119,713 | 14 |
| Workflow range (0.80 / 0.50) | Same-label pairs missed | 9,065,202 | 11,171,610 |
| Workflow range (0.80 / 0.50) | Different-label pairs joined | 119,713 | 53 |
| Wider search (0.80 / 0.13) | Same-label pairs missed | **9,065,202** | 10,160,842 |
| Wider search (0.80 / 0.13) | Different-label pairs joined | 119,713 | **30,556** |

[10,000-image manifest](10000/sample.csv) · [Metrics, per-class results and assignments](10000/results.json) ·
[Per-image misses and false joins](10000/comparison-misses.csv) ·
[100-page contact sheet index](10000/contact-sheet-index.csv) ·
[Run log](10000/benchmark.log) · [Archive verification log](10000/archive.log)

## 4. TensorRT versus PyTorch speed

On the same DGX Spark, both runtimes processed the same 96 photos at
256 × 256 with the original Meta checkpoint and CLS pooling. The test
used FP16 weights, a warm-up run, and four timed passes per mode. The
order changed between passes. CUDA events measured GPU time after
preprocessing.

| Runtime | Batch size | Median GPU time / image | Images / second | Estimated GPU time for 10,000 |
| --- | ---: | ---: | ---: | ---: |
| TensorRT | 1 | **94.25 ms** | 10.61 | 15 min 42 sec |
| PyTorch eager | 1 | 131.63 ms | 7.60 | 21 min 56 sec |
| PyTorch SDPA | 1 | 127.54 ms | 7.84 | 21 min 15 sec |
| PyTorch SDPA | 8 | **68.94 ms** | 14.51 | 11 min 29 sec |

> [!NOTE]
> At **batch 1**, TensorRT used **26.1% less GPU time per image** than
> PyTorch SDPA, or **1.35× the throughput** at the same batch size.
> **PyTorch SDPA at batch 8** delivered the highest throughput tested.
> The TensorRT plan processes one image per enqueue.

The 10,000-image column projects the measured throughput over 10,000 images.

Per-image timing divides a full pass by the number of images. The
values exclude decoding, uploads, model initialization, grouping, and
file moves. The [raw timing record](build/runtime.json) contains the
four passes, output agreement, and observed setup times. The file cache
was uncontrolled during setup. Use [compare_runtime.py](scripts/compare_runtime.py)
with the pilot manifest, original checkpoint, and Meta-derived plan
to repeat the GPU timing.

## Reproduce and inspect the evidence

The manifests record source URLs, expected groups, split membership, and
SHA-256 for every image. The per-image CSVs record both assignments and
the number of missed same-label peers and wrong joins. The archived
comparison uses the calibrated cutoff within the workflow range. The
results JSON also records assignments for the shared 0.80 cutoff and the
wider search.

The benchmark archived all inputs and both engines' grouped copies on
the test host. The public files link to the source photographs. Fetch the
exact inputs into the directory beside a manifest, then generate the
contact sheets from the verified files. Open Images annotations are
distributed under CC BY 4.0. Photo licenses apply per source image.
[Open Images annotations and downloads](https://storage.googleapis.com/openimages/web/download_v7.html) · [License terms](https://storage.googleapis.com/openimages/web/factsfigures_v7.html#licenses) · [CVDF image mirror](https://github.com/cvdfoundation/open-images-dataset)

### Steps to reproduce the 10,000-image run

Start in this benchmark directory. Use ComfyUI's Python with CUDA-enabled
PyTorch, NumPy, Pillow, and the TensorRT bindings and native libraries.

1. **Create a work directory.** Replace the example paths with paths on the
   computer that runs ComfyUI. Use this benchmark directory's `scripts/`
   folder for `/path/to/scripts`.

   ```bash
   mkdir -p /path/to/work
   ```

2. **Copy the manifests and download the photos.** The full manifest fixes
   the sample. The pilot manifest records the images excluded from it.

   ```bash
   cp 96/sample.csv /path/to/work/pilot-manifest.csv
   cp 10000/sample.csv /path/to/work/sample.csv
   python scripts/fetch_manifest.py /path/to/work/sample.csv
   ```

3. **Run both TensorRT engines.** Use the actual ComfyUI base URL for the
   queue check. Keep the work directory open for the remaining steps.

   ```bash
   cd /path/to/work
   python /path/to/scripts/run_10000.py \
       --grouping-source /path/to/scripts/grouping_snapshot.py \
       --comicbox /path/to/comicbox.plan --meta /path/to/meta.plan \
       --comfy-url http://127.0.0.1:8188
   ```

4. **Generate the contact sheets.**

   ```bash
   python /path/to/scripts/make_contact_sheets.py
   ```

5. **Archive the original photos, grouped copies, and per-image misses.**

   ```bash
   python /path/to/scripts/archive_grouping.py \
       --grouping-source /path/to/scripts/grouping_snapshot.py
   ```

6. **Render the side-by-side report.**

   ```bash
   python /path/to/scripts/render_10000.py
   ```

The bundled grouping
snapshot uses the same grouping calculations as the installed organizer.
The original grouping source and engine fingerprints are recorded with
the run results where available. For the pilot, use [run_benchmark.py](scripts/run_benchmark.py)
with its manifest and [audit_claims.py](scripts/audit_claims.py) with the
original checkpoint.

Dataset citation. Alina Kuznetsova et al., *The Open Images Dataset V4*,
IJCV, 2020. [Paper](https://arxiv.org/abs/1811.00982)
