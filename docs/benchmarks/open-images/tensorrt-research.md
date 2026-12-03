# TensorRT batching research and local evidence

## What TensorRT documents

TensorRT optimization profiles define the permitted minimum and maximum input
shapes. The `opt` shape directs tactic selection, so a plan that accepts a
range does not promise that every permitted batch has identical throughput.
NVIDIA’s TensorRT benchmarking guide demonstrates a ViT-Large plan with a
batch range of 1–1024, optimized at 128, then benchmarked at batch 16. It also
recommends measuring inference with `trtexec` or equivalent timed runs. [NVIDIA
TensorRT performance benchmarking](https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/benchmarking.html)

NVIDIA separately cautions that the first enqueue after a shape change can
carry shape-recomputation overhead. Warm each representative shape before
timing or serving latency-sensitive work. [NVIDIA TensorRT performance
optimization](https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/optimization.html)

These rules explain why this project builds one engine for each preferred
maximum and records warm measurements. They do not predict which maximum will
be best for DINOv3 on the GB10.

## Comparable measured vision work

NVIDIA’s FasterTransformer ViT guide reports TensorRT-plugin FP16 latency for
ViT-B/16 at 384 px on T4 and A100. Its T4 measurements rise from 9.25 ms at
batch 1 to 66.51 ms at 8, 134.87 ms at 16, and 263.54 ms at 32. The A100
numbers are 2.33, 11.59, 22.00, and 44.65 ms. Dividing each figure by batch
size shows that throughput does not necessarily improve monotonically at every
larger batch. The guide identifies the hardware, CUDA 11.4, model, resolution,
and precision. [NVIDIA FasterTransformer ViT measurements](https://github.com/NVIDIA/FasterTransformer/blob/main/docs/vit_guide.md?plain=1)

NVIDIA NeMo reports end-to-end FP16 ViT-B/16 inference on one A100 80 GB,
including the CPU-to-output interval. TensorRT latency is 6, 8, 11, and 18 ms
for batches 1, 2, 4, and 8. This is a different model, GPU, input size and
measurement boundary from this project, so it serves as a methodology example
rather than a performance comparator. [NVIDIA NeMo ViT performance](https://docs.nvidia.com/nemo-framework/user-guide/24.07/multimodalmodels/visionlanguagefoundation/vit/perf.html)

An independently published ViTPose++-L benchmark on an NVIDIA L4 is a useful
empirical analogue because it checks each distinct image slot against a
single-image reference. Its TensorRT FP16 sweep measured 197.6, 267.5, 295.2,
290.2, and 310.8 FPS for batches 1, 2, 4, 8, and 16. It measured VRAM growing
from 2,849 to 2,949 MB between 1 and 16, and explicitly reports a non-monotonic
throughput curve. The model, GPU, TensorRT version, precision and task differ
from DINOv3, so the curve must not be generalized to this engine. [ViTPose
batch-size sweep and methodology](https://github.com/Raghaverma/vitpose-inference-bench)

A 2026 ACM Transactions on Embedded Computing Systems paper measured default
TensorRT inference across batches 1–128 on a Jetson Xavier NX. Table 4 reports total time to process the ViT-Tiny
Mini-ImageNet test set: 214.17 **seconds** at batch 1, 72.88 at 8, and 76.00 at 16. The authors also report that some
larger batches could not convert because of device memory limits. This demonstrates a build-time memory limit on that device. The paper uses a different model, runtime schedule and device, so its
absolute results do not compare with ours. [Chen et al., ACM TECS, 2026](https://cs.newpaltz.edu/~lik/publications/Yijie-Chen-ACM-TECS-2026.pdf#page=18)

## Our DINOv3 ViT-7B/16 GB10 result

The local comparison uses the Meta-derived float32-input DINOv3 ViT-7B/16
engine, TensorRT 10.13.3.9, PyTorch 2.13.0+cu130, 96 hash-verified Open Images
photos at 256 px, one warm-up, and four CUDA-event timing passes. The process
GPU memory is sampled with `nvidia-smi` every 0.25 seconds. It is a sampled
whole-process measure, so short spikes can be missed. The PyTorch allocator
measure excludes TensorRT allocations.

| Plan and runtime batch | Enqueues | Median ms/photo | Photos/s | Observed peak MiB | Photos/s per observed GiB | Pair changes at 0.13 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original plan, 1 | 96 | 95.79 | 10.44 | 13,191 | 0.810 | Reference |
| Rebuilt 1–8 plan, 8 | 12 | 79.57 | 12.57 | 13,320 | 0.966 | 0 |
| Rebuilt 1–16 plan, 16 | 6 | 84.13 | 11.89 | 13,467 | 0.904 | 0 |

Batch 8 processed 20.4% more photos per second than batch 1 and 5.7% more than batch
16. Batch 16 used 147 MiB more observed process memory than batch 8 and
delivered 6.5% less throughput per observed GiB. Both rebuilt plans had a
minimum ordered cosine of 0.9999995 against the original and no grouping-pair
changes at the tested cutoff.

The evidence supports batch 8 as the preferred maximum for this exact
workload. It does not establish that batch 8 is optimal for another model,
input resolution, TensorRT build, GPU, precision, or photo population.

In a separate run on the same pilot, batch 32 delivered 12.12 photos/s at
13,760 MiB, compared with 12.60 photos/s at 13,320 MiB for batch 8. Batch 32
used three calls instead of twelve and preserved all grouping pairs. Like the
ViTPose sweep, this illustrates why measuring each shape matters even when
the larger shape fits comfortably in memory. [Batch-32 measurements](build/batch32.json)

## Evidence links and gaps

- [Batch 1 versus batch 8 raw record](build/batching.json)
- [Batch 1, 8, and 16 controlled comparison](build/batch16.json)
- [ComfyUI Preview behavior](build/batch-previews.json)
- [Batching benchmark script](scripts/compare_batching.py)

The raw records separate direct TensorRT measurements from organizer Preview
measurements. The NVIDIA and third-party links give external context only.
They do not support a claim about this DINOv3 engine. The batch-size records
support the 96-photo pilot only. They do not support a 10,000-photo
maximum-capacity workflow claim.

The maximum-capacity feature needs a separate organizer record. That record
must identify the resolved plan, each actual enqueue size, photo order, and
the process-memory observation scope. Do not update the result paragraph
until that record exists.

The organizer pilot now supplies that record for 96, 33, one, mixed, and empty
cases. It selected the approved batch-32 plan and recorded 32×3 for 96 photos.
The 33-photo and mixed cases recorded 32×1 and 1×1. This is workflow evidence,
not a new throughput comparison. Read the [pilot record](build/maximum-capacity/pilot.json)
for its wall-time scope, selection time, and sampled process-memory values.

The separate compatibility record preserves the saved batch-eight result and
its 33 planned moves. It also records backend fallback, browser viewer, stale
Preview, upload cleanup, and reviewed server moves. It does not measure scale
throughput. [Compatibility record](build/maximum-capacity/compatibility.json)

These pilots measure one job at a time. They leave sustained thermal behavior,
concurrent jobs and electrical energy per photo unmeasured. Photos/s per GiB
describes memory efficiency. Measuring energy efficiency would require power data.
