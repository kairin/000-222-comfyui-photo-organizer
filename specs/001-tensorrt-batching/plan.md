# Implementation Plan: TensorRT Batch Inference

**Branch**: `main` | **Date**: 2026-12-03 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `specs/001-tensorrt-batching/spec.md`

## Summary

Enable profile-driven TensorRT batching for DINOv3 image embeddings. Build plans with a selectable maximum batch size of one, four, or eight, preserve existing batch-one plans, then benchmark fidelity and throughput on the DGX Spark.

## Technical Context

**Language/Version**: Python 3.10+

**Primary Dependencies**: ComfyUI, PyTorch, TensorRT 10.13+

**Storage**: TensorRT plan files and existing benchmark JSON artifacts

**Testing**: Python unittest profile and CLI tests, real TensorRT inference and ComfyUI Preview on the Spark

**Target Platform**: ComfyUI on Linux with NVIDIA CUDA. DGX Spark is the acceptance host.

**Project Type**: ComfyUI custom node and engine-builder utility

**Performance Goals**: Reduce enqueues from eight to one for eight photos with the eight-photo plan. Measure target-host per-photo GPU time.

**Constraints**: DINOv3 input remains float32 `N×3×256×256`, output remains float32 `N×4096`, no reordering, preserve valid batch-one plans, limit newly built plans to max batch 1, 4, or 8.

**Scale/Scope**: Photo folders including partial final batches. One adapter, one builder, focused tests, benchmark evidence, and documentation.

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

The project constitution is an uncustomized template and establishes no active gate. Existing repository behavior, workflow compatibility, and focused verification are the gates for this feature.

## Project Structure

### Documentation (this feature)

```text
specs/001-tensorrt-batching/
├── plan.md              # This file ($speckit-plan command output)
├── research.md          # Phase 0 output ($speckit-plan command)
├── data-model.md        # Phase 1 output ($speckit-plan command)
├── quickstart.md        # Phase 1 output ($speckit-plan command)
├── contracts/           # Phase 1 output ($speckit-plan command)
└── tasks.md             # Phase 2 output ($speckit-tasks command - NOT created by $speckit-plan)
```

### Source Code (repository root)
```text
dinov3.py                         # TensorRT loader and execution adapter
organizer.py                       # existing source of prepared photo tensors
tools/build_dinov3_engine.py       # DINOv3 TensorRT plan builder
tests/                             # focused adapter and builder tests
docs/benchmarks/open-images/       # target-host benchmark evidence
```

**Structure Decision**: Extend the existing adapter and builder. Do not introduce a new runtime service or workflow setting.
