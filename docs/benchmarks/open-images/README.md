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

### TensorRT batch-size experiments

The direct TensorRT experiments use the Meta CLS DINOv3 ViT-7B/16 ONNX graph
and external weights at 256 px on a GB10 with TensorRT 10.13.3.9 and PyTorch
2.13.0+cu130. Every run reads the same 96 hash-verified images sorted by manifest filename and
measures four CUDA-event passes after warm-up. The 16- and 32-photo experiments
warmed each plan with a full pass over the pilot.
Process GPU memory is `nvidia-smi` sampling during those timed passes. It is a
whole-process sampled measurement, so it can miss brief peaks. The PyTorch
allocator value in the raw records excludes TensorRT allocations.

The 1, 8, and 16 comparison ran in one controlled cohort. The 1, 8, and 32
comparison repeated the same method in fresh processes. Compare values within
each cohort. The two eight-photo results are close but are independent runs.

| Cohort | Plan profile and runtime batch | Calls for 96 | Median GPU ms/photo | Photos/s | Observed peak MiB | Photos/s per observed GiB | Pair changes at 0.13 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1/8/16 | Original 1, batch 1 | 96 | 95.79 | 10.44 | 13,191 | 0.810 | Reference |
| 1/8/16 | New 1–8, batch 8 | 12 | 79.57 | 12.57 | 13,320 | **0.966** | 0 |
| 1/8/16 | New 1–16, batch 16 | 6 | 84.13 | 11.89 | 13,467 | 0.904 | 0 |
| 1/8/32 | Original 1, batch 1 | 96 | 95.59 | 10.46 | 13,191 | 0.812 | Reference |
| 1/8/32 | New 1–8, batch 8 | 12 | 79.37 | 12.60 | 13,320 | **0.968** | 0 |
| 1/8/32 | New 1–32, batch 32 | 3 | 82.54 | 12.12 | 13,760 | 0.902 | 0 |

In both cohorts, batch 8 has the highest observed throughput per GiB. Batch
32 preserves embedding order and grouping at this cutoff, but used 440 MiB
more observed memory and delivered 3.8% fewer photos per second than batch 8
in its cohort. This makes batch 8 the current recommendation for this target
and workload. [1/8/16 raw record](build/batch16.json) · [1/8/32 raw record](build/batch32.json)

The earlier batch-8 plan sweep set the runtime batch to 1, 2, 4, and 8 inside
one 1–8 plan. The original batch-one plan provided the reference in this run.

| Engine | Runtime batch | Calls for 96 | Median GPU ms/photo | Grouping pairs changed vs original |
| --- | ---: | ---: | ---: | ---: |
| Original | 1 | 96 | 95.20 | 0 |
| Optimized for eight | 1 | 96 | 97.24 | 11 |
| Optimized for eight | 2 | 48 | 79.14 | 11 |
| Optimized for eight | 4 | 24 | 78.15 | 11 |
| Optimized for eight | 8 | 12 | 79.43 | 0 |

Four photos per call gave the lowest GPU time in this sweep. At the 0.13 cutoff,
11 same-group pair decisions changed among the 4,560 possible photo pairs.
Full batches of eight preserved all pair decisions with a minimum ordered cosine
of 0.9999995. These rows describe runtime caps on the eight-optimized engine;
the separately installed four-optimized plan has its own profile.
[Plan-cap sweep](build/batching.json)

On the same 96 images, the ComfyUI organizer's Preview call took 11.51 seconds
with the original engine and 9.64 seconds with the new engine at batch eight
(one elapsed-time observation per mode, including engine load). Both returned
the same photo order, 14 groups and 13 unmatched photos. With one unreadable
file among eight inputs, Preview skipped that file and submitted the remaining
seven together. [Preview results](build/batch-previews.json) ·
[Preview measurement script](scripts/compare_previews.py)

To repeat the comparison, use the Spark's TensorRT Python environment. Set
`--sample` to the pilot manifest with the verified photos in a sibling
`images/` directory. The public comparison script currently covers the 1–8
plan. The 16 and 32 experiments used a temporary copy of the same builder with
the allowed maximum extended, separate `1–B` plans, and a focused fresh-process
runner. Their method and all four raw timing passes are retained in the linked
records.

```text
python scripts/compare_batching.py --legacy-engine /path/to/dinov3_vit7b16.plan --batch-engine /path/to/dinov3_vit7b16_batch8.plan --sample /path/to/pilot/sample.csv --output build/batching.json
```

The report measures warmed GPU time, TensorRT enqueue counts, normalized
embedding cosine in manifest order, and greedy grouping pair disagreements at
the selected threshold. It requires results for batch sizes 1, 2, 4, and 8.
`torch_cuda_allocator_peak_bytes` measures PyTorch
allocator memory. TensorRT allocations outside that allocator are excluded.

The related [TensorRT batching research](tensorrt-research.md) gives external
context and keeps those studies distinct from this DINOv3 measurement. The
[multi-batch organizer review](multibatch-workflow-review.md) describes how
the maximum-capacity selection keeps saved workflows unchanged.

### Evidence scope

The records above cover direct-engine tests and earlier Previews. The following
sections cover a production folder and the fixed organizer pilot.

### Production Preview of 17,340 photos

On 2026-12-03, **Photo Organizer - Multi-Branch** processed all 17,340 uploaded
photos on the Spark. **Largest compatible engine** selected
`dinov3_vit7b16_batch32.plan`. The engine made 541 calls of 32 photos and one
call of 28. The organizer skipped zero photos and rejected zero embeddings.
At cutoff 0.89, it placed 10,638 photos in 1,091 groups and left 6,702 unmatched.
The Preview plan contained 17,340 distinct sources and 17,340 distinct destinations.

The ComfyUI prompt took 32 min 17.775 s, or 8.95 photos/s. Peak sampled process
GPU memory was 13,791 MiB across 7,713 samples at a 0.25 s interval. Upload
occurred before the prompt. The first and last server file writes were
52 min 41.482 s apart. Applying the plan is a separate browser action.
This folder had one measured engine configuration. [Production Preview record](build/maximum-capacity/field-2026-12-03-90a9ec26.json)

### Live step timing check

A 13-photo Multi-Branch Preview at cutoff 0.94 used one call on the
batch-32 engine. The server measured 13.4 s. Engine selection took 10.0 s,
encoder loading took 1.4 s, and encoding took 1.1 s. Browser upload took
0.5 s and Apply took 0.4 s. The browser measured 1.0 s in total and confirmed
that all 13 photos moved and that cleanup completed.
[Workflow screenshots](../../../README.md#photos-on-your-computer)

### Maximum-capacity organizer pilot

The organizer ran one local Preview for each case on a GB10. Each case used
fresh crops and embeddings. Wall time includes selection, inference, grouping,
and contact-sheet work. Source staging is outside the measured window. The
selector was **Largest compatible engine**. TensorRT selected
`dinov3_vit7b16_batch32.plan` with capacity 32. The five-plan inventory did
not change during the pilot.

| Case | Readable | Skipped | Calls and batch sizes | Preview s | Selection s | Result |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| Full | 96 | 0 | 3: 32×3 | 23.902 | 12.167 | Reference groups and order match |
| Tail | 33 | 0 | 2: 32×1, 1×1 | 8.533 | 2.397 | Ordered result recorded |
| One | 1 | 0 | 1: 1×1 | 8.855 | 4.209 | Ordered result recorded |
| Mixed | 33 | 1 | 2: 32×1, 1×1 | 15.058 | 4.320 | One unreadable file skipped |
| Empty | 0 | 0 | 0: none | 4.348 | 4.312 | No inference measurement |

The full case used 13,734.8 MiB sampled process GPU memory. The tail used
13,784.8 MiB. The mixed case used 13,836.8 MiB. These samples use 0.25 s
intervals and include process-resident allocations. They can miss short peaks.
The empty case reports no inference measurement.

The pilot establishes the 32-photo full batch and the one-photo tail in a real
organizer Preview. It does not establish 10,000-photo scale behavior.
[Maximum-capacity pilot record](build/maximum-capacity/pilot.json)

### Maximum-capacity compatibility record

The isolated Spark checks preserve a saved batch-eight workflow. It submitted
33 photos as 8, 8, 8, 8, and 1. Its ordered paths, group memberships, contact
sheet, and 33 planned moves matched the baseline. The checks also covered a
missing manual plan, Auto fallback to CLIP, Auto without a fallback, forced
CLIP, empty input, server moves, and uploaded Preview and Apply cleanup.

The connected browser graph preserved shared loader links. It switched all
three backend modes, rejected a stale Preview, and retained a Preview without
a report viewer. The viewer replaced its report between runs. It showed batch
sizes 32 and 1, then 1. Apply used the Previewed move plan. Uploaded copies
returned HTTP 404 after Apply cleanup. [Compatibility record](build/maximum-capacity/compatibility.json)

### Original batch-one comparison with PyTorch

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
> The original TensorRT plan processes one image per enqueue.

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

The 10,000-image organizer scale record is pending. The steps below reproduce
the historical benchmark. They do not certify the maximum-capacity workflow.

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
