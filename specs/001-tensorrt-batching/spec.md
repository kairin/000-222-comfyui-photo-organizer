# Feature Specification: TensorRT Batch Inference

**Feature Branch**: `main`

**Created**: 2026-12-03

**Status**: Implemented and verified on the DGX Spark

**Input**: User description: "Process multiple photos per TensorRT inference call in the existing DINOv3 photo organizer. Automatically use the selected engine’s supported batch range, preserve batch-1 compatibility and photo ordering, and verify embedding agreement, grouping behavior, and throughput on the DGX Spark."

## User Scenarios & Testing

### User Story 1 - Process photos in larger TensorRT calls (Priority: P1)

As a photo organizer user, I can select a TensorRT engine that supports more than one photo and organize a folder with fewer inference calls while receiving the same ordered result for every readable photo.

**Why this priority**: Reducing per-photo inference overhead is the requested outcome and must preserve the current organizer workflow.

**Independent Test**: Run Preview with a multi-photo engine against a folder containing a full batch and a final partial batch, then compare the ordered embeddings and group assignments with batch-one processing.

**Acceptance Scenarios**:

1. **Given** a selected engine supporting batches through eight photos, **When** Preview processes eight readable photos, **Then** the adapter issues one eight-photo inference call and returns eight embeddings in input order.
2. **Given** that engine and seven readable photos, **When** Preview runs, **Then** it processes seven photos in one valid partial batch and returns one embedding for every readable photo.
3. **Given** a current batch-one engine, **When** Preview runs, **Then** the workflow completes with its existing one-photo behavior.

---

### User Story 2 - Build a selectable batched engine (Priority: P2)

As an operator, I can create a separately named DINOv3 TensorRT plan configured for existing single-photo operation or batched operation through four or eight photos from the supported ONNX export.

**Why this priority**: Operators need a reproducible way to make an engine compatible with batched execution without replacing an existing plan.

**Independent Test**: Build each option from a valid supported export and inspect the resulting profile to confirm the requested maximum batch size.

**Acceptance Scenarios**:

1. **Given** a supported ONNX graph and external weights, **When** the builder is run without a batch option, **Then** the resulting plan accepts one photo only.
2. **Given** the same export, **When** the builder is run with the eight-photo option, **Then** the resulting plan accepts one through eight photos and is written only to the requested new destination.

---

### User Story 3 - Choose an evidence-based batch plan (Priority: P3)

As an operator, I can compare batch-one and batched plans on the DGX Spark and retain evidence that the batched plan preserves grouping quality and improves measured processing time.

**Why this priority**: A larger plan is only valuable when it remains faithful to the established results and improves the actual target workflow.

**Independent Test**: Run the documented sample at batch sizes one, two, four, and eight on the Spark and inspect the recorded agreement, ordering, memory, enqueue counts, and timing.

**Acceptance Scenarios**:

1. **Given** the selected test images, **When** the comparison runs, **Then** it records metrics for every requested batch size and flags agreement or execution failures.
2. **Given** a batched result, **When** its embeddings are compared with batch-one output, **Then** the report demonstrates agreement sufficient to preserve the resulting group assignments.

### Edge Cases

- An engine that reports only a batch-one profile continues to process one photo per call.
- A final partial batch is shaped to its actual number of valid photos.
- A photo that fails decode or validation is skipped without changing the ordering of later valid photos.
- Interrupted processing stops before the next inference call and preserves existing interruption behavior.
- An engine whose tensors, data types, or output shape do not match the DINOv3 contract fails with a clear error.

## Requirements

### Functional Requirements

- **FR-001**: The organizer MUST return one ordered embedding for every readable input photo when the selected TensorRT engine accepts the relevant batch size.
- **FR-002**: The adapter MUST determine and respect the selected engine's supported input batch range at runtime.
- **FR-003**: The adapter MUST split prepared photos into valid full and partial batches without reordering them.
- **FR-004**: The adapter MUST retain batch-one compatibility for existing valid plans.
- **FR-005**: The engine builder MUST expose only maximum batch sizes one, four, and eight, defaulting to one.
- **FR-006**: Each batched builder option MUST create a plan that accepts every batch size from one through its selected maximum.
- **FR-007**: Building a new plan MUST require a distinct destination and leave existing plans untouched.
- **FR-008**: The project MUST provide repeatable GPU evidence for batch-one and batch-eight operation covering embedding agreement, group assignments, timing, memory, and inference-call count.

### Key Entities

- **TensorRT engine profile**: The permitted input batch range and preferred processing size for a selected plan.
- **Prepared photo batch**: An ordered, contiguous set of readable photos sent together for one inference call.
- **Batch comparison record**: Measurements and fidelity results for one engine and one requested batch size.

## Success Criteria

### Measurable Outcomes

- **SC-001**: An eight-photo-capable plan processes an eight-photo input in exactly one inference call and a seven-photo input in exactly one call.
- **SC-002**: Batch-one plans continue to process each photo successfully through the existing Preview workflow.
- **SC-003**: Every readable photo has one embedding in the same input order under batch-one and batched processing.
- **SC-004**: The Spark comparison records results for batch sizes one, two, four, and eight, including per-photo timing, peak memory, inference-call count, embedding agreement, and grouping agreement.

## Assumptions

- The target Spark has the supported DINOv3 ONNX graph and its external weights available beside each other.
- The operator selects a new destination for every rebuilt plan and retains existing plans for rollback and comparison.
- The supported DINOv3 image size remains 256 by 256 and each embedding remains a 4,096-number vector.
- A maximum batch size of eight is the initial optimization target. Larger sizes are outside this feature.
