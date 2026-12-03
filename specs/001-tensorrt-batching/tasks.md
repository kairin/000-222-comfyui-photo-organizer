# Tasks: TensorRT Batch Inference

**Input**: Design documents from `specs/001-tensorrt-batching/`

**Prerequisites**: plan.md, spec.md, research.md, data-model.md, contracts/

**Tests**: Focused tests are required because batching changes an existing runtime contract.

## Phase 1: Setup

- [x] T001 Add focused TensorRT adapter test helpers in `tests/test_dinov3_profile.py`

## Phase 2: Foundational

- [x] T002 Define profile validation and batch-chunk expectations from `specs/001-tensorrt-batching/data-model.md` in `tests/test_dinov3_profile.py`
- [x] T003 [P] Define builder CLI and profile-shape tests from `specs/001-tensorrt-batching/contracts/engine-builder.md` in `tests/test_build_dinov3_engine.py`

## Phase 3: User Story 1 - Process photos in larger TensorRT calls (Priority: P1)

**Goal**: Return ordered DINOv3 embeddings using each selected plan's valid batch size.

**Independent Test**: Use unit tests for profile handling, then observe actual enqueues in Preview on the Spark. Check input order, complete and partial batches, cancellation, and the original engine.

- [x] T004 [US1] Add batch-one, full-batch, partial-batch, output-order, and interruption test cases in `tests/test_dinov3_profile.py` and `docs/benchmarks/open-images/scripts/compare_previews.py`
- [x] T005 [US1] Implement profile discovery, validation, chunk shaping, output allocation, and one enqueue per chunk using `EngineProfile.minimum_batch_size`, `maximum_batch_size`, `input_shape`, and `output_shape` from `specs/001-tensorrt-batching/data-model.md` in `dinov3.py`
- [x] T006 [US1] Run focused adapter tests and resolve compatibility regressions in `tests/test_dinov3_profile.py` and `dinov3.py`

## Phase 4: User Story 2 - Build a selectable batched engine (Priority: P2)

**Goal**: Build a batch-one, batch-four, or batch-eight plan while preserving current command behavior.

**Independent Test**: Mock TensorRT's builder profile and assert defaults choose one and options choose min 1 with opt/max 4 or 8.

- [x] T007 [US2] Add builder CLI default, allowed-value, profile-shape, and existing-destination tests in `tests/test_build_dinov3_engine.py`
- [x] T008 [US2] Implement `--max-batch-size {1,4,8}` and profile construction following `specs/001-tensorrt-batching/contracts/engine-builder.md` in `tools/build_dinov3_engine.py`
- [x] T009 [US2] Update the batch-plan build and selection instructions in `README.md`

## Phase 5: User Story 3 - Choose an evidence-based batch plan (Priority: P3)

**Goal**: Record target-host fidelity and performance evidence for batch one, two, four, and eight.

**Independent Test**: Run the comparison on the Spark and inspect a record for each requested batch size.

- [x] T010 [US3] Extend the direct TensorRT comparison to benchmark requested batch sizes one, two, four, and eight and write `BatchComparisonRecord` fields from `specs/001-tensorrt-batching/data-model.md` in `docs/benchmarks/open-images/scripts/compare_batching.py`
- [x] T011 [P] [US3] Add the ComfyUI Preview driver for 96-photo, partial, unreadable, empty, and interrupted cases in `docs/benchmarks/open-images/scripts/compare_previews.py`
- [x] T012 [US3] Run the documented Spark direct and Preview comparison scenarios and store reviewed evidence in `docs/benchmarks/open-images/build/batching.json` and `docs/benchmarks/open-images/build/batch-previews.json`
- [x] T013 [US3] Update the benchmark narrative with measured TensorRT batch results in `docs/benchmarks/open-images/README.md`

## Phase 6: Polish and validation

- [x] T014 Run the project quality baseline, focused tests, and the scenarios in `specs/001-tensorrt-batching/quickstart.md`
- [x] T015 Mark completed implementation tasks and record any unavailable Spark checks in `specs/001-tensorrt-batching/tasks.md`

## Dependencies and execution order

- T001 through T003 establish test coverage.
- T004 through T006 implement and validate the runtime path.
- T007 through T009 implement the independent builder path and may proceed in parallel with T004 through T006.
- T010 and T011 depend on T005. T012 and T013 depend on T008, T010, and T011.
- T014 and T015 complete after the requested implementation and target-host checks.

## Parallel opportunities

`T003` can run with `T002`. The builder stream `T007` through `T009` can run with the adapter stream `T004` through `T006` because their owned source files do not overlap.
