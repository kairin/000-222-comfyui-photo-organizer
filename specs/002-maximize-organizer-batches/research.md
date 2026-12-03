# Research decisions

## Select the largest usable batch

**Decision.** Add the choice `Largest compatible engine` to the existing loader. Only the updated TensorRT example selects it automatically. Keep the default filename first for all other workflows.

**Rationale.** The operator values fewer calls. In the matched Spark run, batch 32 used three calls for 96 photos. Batch eight used twelve. Batch eight delivered 12.60 photos/s and batch 32 delivered 12.12. Both preserved grouping at cutoff 0.13. These are direct engine results. [Spark measurements](../../docs/benchmarks/open-images/build/batch32.json)

**Alternative.** A speed policy would select eight on this pilot. Changing plans for the final photo adds load time. The verified profile accepts batches of one to 32.

## Establish model identity before using capacity

**Decision.** Seed an approved Meta CLS inventory with the five SHA-256 digests below. Each digest identifies the exact serialized plan. Size can filter candidates cheaply. Read and validate the actual input profile and output contract before use.

| Verified Spark plan | SHA-256 |
| --- | --- |
| dinov3_vit7b16.plan | `8280849e34328ba0be647df84a552b5578cbd6ee68562a7ea93fcd1263d23750` |
| dinov3_vit7b16_batch4.plan | `9ba415489c98c36c037e1b26703cc16158527a6ac2630277e630c94169588225` |
| dinov3_vit7b16_batch8.plan | `1fe69bd257aa0fc20bfed44350f5305c51251ec6662c48e4d2fd2aad5b19c356` |
| dinov3_vit7b16_batch16.plan | `3ff19ec3a23637dbdcefb5a1313ee6948eb8a5748613cc50407133ca5ce27ff3` |
| dinov3_vit7b16_batch32.plan | `36e3bdfd6a24fe1c5c51fa88906d925ba9d5b5cb0f181eea459bc568ee85ec3c` |

**Rationale.** The Meta CLS and ComicBox exports can share the same tensor dimensions. The existing project documents different pooling and grouping cutoffs. These digests came from a read-only check of the Spark models directory. The benchmark record supplies sizes and verified batch ranges.

**Alternative.** Filenames and tensor dimensions alone cannot identify the embedding method. A different local build stays available via manual selection. To enroll another build, verify its source model, pooling and profile, then add its digest to the inventory.

## Fill batches with readable photos

**Decision.** Use a bounded buffer across source files in maximum-capacity mode. Flush on capacity or end of input. Keep the legacy eight-path window in manual and CLIP runs.

**Rationale.** The current organizer slices paths before decoding. A corrupt file can leave an interior batch short. Changing grouping boundaries for an existing plan can affect scores near the cutoff. [Workflow review](../../docs/benchmarks/open-images/multibatch-workflow-review.md)

**Alternative.** Increasing the global window to 32 changes existing workflows and still permits short interior batches.

## Measure a run across lazy evaluation

**Decision.** Start one observation before the first organizer lazy decision. Sample the current process on the inference device every 250 ms. Use optional NVIDIA process telemetry. Append the result to the existing report shown by PreviewAny.

**Rationale.** Auto can open a plan in `check_lazy_status` before `organize`. A read-only Spark probe found one GPU process with a valid memory reading through `pynvml`. The process reading includes other resident models. Actual successful enqueues supply the batch counts.

**Alternatives.** Starting after encoder loading misses part of the requested window. PyTorch allocator counters omit allocations made by TensorRT. A separate report node would duplicate the existing text viewer.
