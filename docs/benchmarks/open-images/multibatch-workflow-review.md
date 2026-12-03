# Multi-Batch Photo Organizer Review

## Decision

Keep saved engine selections unchanged. Add **Largest compatible engine** as an
opt-in selection. It selects one approved Meta CLS plan for one run. It fills
that plan up to its validated capacity, up to 32. CLIP and manual plans retain
their existing preparation, progress, and enqueue behavior.

## Current behavior

For manual and CLIP selections, `organizer.encode_images` keeps its existing
preparation boundary. For **Largest compatible engine**, it reads readable
photos in sorted order until the resolved capacity is full. It then submits
that buffer and sends one final short buffer. It maps encoder rows back with a
strict zip.

The node selects **Auto**, **DINOv3 TensorRT**, or **CLIP ViT-H/14**. The
historical `use_tensorrt` input remains for saved workflows. The browser maps
that Boolean to the matching backend mode. The loader saves a filename or the
largest-mode selection. It lists installed `.plan` and `.engine` files and
keeps the default filename first when it exists.

Preview progress reports examined paths, skipped paths, and totals. Preview,
local-upload move plans, server moves, Auto fallback, legacy migration, and
contact-sheet generation consume the ordered normalized embedding list.

## Implementation contract

1. Select **Largest compatible engine** only for a new maximum-capacity run.
2. Keep the saved filename, Boolean migration, and manual list behavior.
3. Read the approved engine digest before TensorRT probes the candidate.
4. Keep the resolved filename and capacity for the entire run.
5. Fill only maximum-capacity buffers to the resolved capacity.
6. Keep manual and CLIP preparation boundaries unchanged.
7. Keep `DinoTensorRT.encode_image` profile chunking for direct callers.
8. Do not add a batch-size widget. The selected plan is the source of truth.

A manual batch-one plan still enqueues one photo at a time. Largest mode uses
the resolved capacity. Its final partial batch uses its actual readable count.

## Compatibility and edge cases

| Situation | Required behavior |
| --- | --- |
| Existing saved workflow | Its selected filename and legacy boolean migration continue unchanged. No new required input is introduced. |
| Missing or incompatible engine in Auto | Existing compatibility probe selects CLIP. |
| Explicit DINO with missing engine | Existing loader error remains visible. |
| CLIP backend | Uses the current eight-photo preparation batch. |
| One, empty, or short folder | Returns one row per readable photo, including zero for an empty folder. A short DINO tail receives its actual shape. |
| Bad image inside a batch | Records one path error and encodes the remaining valid photos in their sorted order. |
| Cancellation | Add an interruption check between source decodes for larger preparation windows. Retain the existing check before each enqueue and allow submitted GPU work to finish. |
| Preview and local upload | Preserve progress totals, Preview-only output, selection metadata, and cleanup rules. |
| Server move | Preserve signature revalidation and per-file move recovery because moves occur after embeddings are built. |
| Memory pressure | A larger preparation batch retains more resized arrays and a larger float32 tensor. On the current 256px input, a 32-photo float32 NHWC tensor is about 24 MiB before the adapter's CUDA transfer. Benchmark each profile on the target GPU before making it available as a recommended choice. |

## Evidence and selection

The production Multi-Branch Preview processes all 17,340 photos on the batch-32
plan. It makes 541 calls of 32 and one call of 28. The prompt takes 32 min 18 s
at cutoff 0.89. This time includes preparation, inference, grouping, and output
creation. The upload write span is 52 min 41 s. Browser Apply has no measured
duration in this record. [Production Preview record](build/maximum-capacity/field-2026-12-03-90a9ec26.json)

In the matched direct-engine test, batch eight processes 12.60 photos/s and
batch 32 processes 12.12 photos/s. Batch 32 uses 440 MiB more peak sampled
process GPU memory. Both runs preserve the grouping pairs at cutoff 0.13.
[Matched direct-engine record](build/batch32.json)

In the organizer pilot, batch 32 processes 96 photos in three calls. The
grouping pairs and path order match the reference. The 33-photo case uses one
full batch and one single-photo tail. The pilot also covers one photo, a
folder with an unreadable file, and empty input.
[Organizer pilot record](build/maximum-capacity/pilot.json)

The saved batch-eight workflow preserves the original order, groups, contact
sheet, and move plan. The fixed 10,000-photo acceptance run is pending.
[Compatibility record](build/maximum-capacity/compatibility.json)

## Test plan

1. Add organizer unit tests with an encoder session advertising 1, 4, 8, 16,
   and 32. Assert source slices, tensor row order, output-to-path mapping, and
   final partial sizes for 0, 1, 7, 8, 15, 16, 31, 32, and 33 readable photos.
2. Add a bad image in the middle of a 32-path list. Assert its error is
   recorded and the remaining 31 names and embeddings stay aligned.
3. Add cancellation tests during preparation and before the second TensorRT
   chunk. Assert no move action starts after interruption.
4. Retain the current profile validation tests and add 16 and 32 dynamic
   profile cases. Keep static batch-one coverage.
5. Exercise explicit DINO, Auto with a valid plan, Auto with a missing plan,
   CLIP, Preview, local upload, and server move using a saved legacy workflow.
6. On the Spark, run the real Preview driver against each new plan at its
   profile maximum and a short tail. Record actual enqueue shapes, ordered
   cosine, grouping agreement, elapsed Preview time, GPU timing, and sampled
   process memory.

## Rollout

Keep all existing plan files. Keep saved selections unchanged. Use largest mode
only in the updated example. Publish a new plan only with its benchmark record.
Change the documented recommendation only after matched organizer Preview
evidence exists for the same target host and manifest.
