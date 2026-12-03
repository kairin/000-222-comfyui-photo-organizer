# Feature Specification: Maximum-capacity photo batches and GPU memory reporting

**Feature branch**: `main`
**Created**: 2026-12-03
**Status**: Ready for planning
**Input**: Organize thousands of photos using the largest supported batches, preserve existing workflows, and show observed GPU memory use in the workflow.

## User Scenarios & Testing

### User Story 1 — Fill the largest compatible batch (Priority: P1)

An operator opens the updated TensorRT organizer workflow and selects a folder. The workflow offers **Largest compatible engine**, selected in the new workflow example. It chooses one installed engine for the run, fills it with readable photos in the existing order, and uses the same engine for the remainder.

**Why this priority**: The operator wants to use all 32 slots on the Spark without counting photos, splitting folders, or managing a chain of engines.

**Independent test**: Preview 1,003 readable photos with the batch-1, -4, -8, -16 and -32 variants of the same model installed. Observe 31 full batches of 32 and one batch of 11, all on the batch-32 engine.

**Acceptance scenarios**

1. With the compatible 1–32 engine available, folders of 1, 31 or 32 readable photos each take one inference call. A folder of 33 takes two calls of 32 and 1.
2. With the 32-capable variant missing or incompatible and a compatible 1–16 variant available, a 33-photo folder takes three calls of 16, 16 and 1 on that engine.
3. With 34 source files, one unreadable file in the middle and 33 readable photos, the workflow reports the skipped file, fills the first batch with 32 readable photos and processes the last readable photo once.

### User Story 2 — Reopen an existing workflow (Priority: P1)

An operator reopens a saved workflow that selects a particular engine or uses CLIP. Installing a larger engine must respect that choice.

**Why this priority**: Operators depend on saved engine choices and Preview results when deciding which files to move.

**Independent test**: Reopen a saved batch-eight workflow with the 32-capable engine installed. Preview 33 photos and verify four batches of eight and one of one, using the saved engine. Reopen a legacy CLIP workflow and verify the backend and existing connections.

**Acceptance scenarios**

1. A saved filename, legacy default-engine selection, backend toggle and existing Auto fallback retain their meanings. An explicit TensorRT request with no usable engine still reports the failure. An Auto workflow with a working CLIP fallback can still finish.
2. On a fixed fixture with the same saved engine and settings, photo order, group membership, contact sheet contents and planned source-to-destination moves match the previous workflow. Preview leaves originals in place. Existing workflows run with their original inputs and outputs and without connecting a report viewer.

### User Story 3 — Inspect the completed run (Priority: P2)

An operator can see which engine ran, the batches it actually processed and the observed peak GPU memory in a workflow-visible run report. The updated example exposes the report alongside the grouping results.

**Why this priority**: The operator wants to see actual usage while keeping batch selection based on capacity.

**Independent test**: Run two consecutive Previews, first on 33 readable photos and then on one. Each report identifies its own engine, photo totals, actual batch sizes and observed GPU memory or measurement status.

**Acceptance scenarios**

1. For the 33-photo run, the report shows the selected engine filename, capacity 32, 33 processed photos, skipped count, two calls, and one batch each of sizes 32 and 1.
2. When measurement is available, the report identifies the highest observed GPU memory used by the ComfyUI process during this run, in MiB, and labels it as sampled process memory. Other models already resident in the same process may contribute to the reading.
3. If process-level GPU measurement is unavailable, the report says so and organization completes. A subsequent empty run reports zero processed photos, zero inference calls and no inference measurement.

### Edge Cases

- An empty folder or a folder with only unreadable files produces zero inference calls. Skips remain visible.
- Files that change during reading retain the existing handling. Cancellation remains available while preparing large batches and between inference calls. A cancelled Preview must not produce a completed move plan.
- Engine variants can share input and output dimensions while producing different embeddings. Capacity selection considers only compatible variants of the intended model and embedding method.
- A failure after encoding starts follows the current run-error behavior. A single grouping run must never mix embeddings from different engines.

## Requirements

### Functional Requirements

- **FR-001**: The updated TensorRT workflow MUST offer automatic maximum-capacity selection and retain manual engine selection. Only the new selection mode opts a workflow into choosing among installed variants.
- **FR-002**: Before the first inference, maximum-capacity mode MUST select an available compatible variant supporting single-photo tails and the highest usable batch size up to 32. Use the actual supported capacity. A filename alone is insufficient. If multiple equivalent variants tie, selection must be repeatable across runs with the same inventory.
- **FR-003**: For capacity B and N readable photos, the organizer MUST process full batches of B followed by one batch of the remaining photos when needed. Keep one engine throughout, without padding, duplicating photos or loading the whole folder's decoded images at once.
- **FR-004**: The organizer MUST preserve sorted input order, per-photo error accounting, progress, cancellation, backend fallback, Preview, uploads and move safeguards. Saved workflows MUST retain their engine preferences, results and existing connections. All installed engine files MUST be preserved.
- **FR-005**: The workflow MUST make a run-specific report available without requiring existing workflows to connect a new node. Show the actual backend, TensorRT engine and usable capacity when applicable, processed and skipped totals, actual inference-call count and batch-size breakdown for TensorRT, and observed peak process GPU memory or its availability status.
- **FR-006**: The memory observation MUST cover the organizer run from engine selection/loading through completion and identify its scope and units. Reporting MUST be observational: a missing measurement or higher observed peak alone must not reduce batch size or prevent completion. Report only measurements attributable to the current run window.

### Key Entities

- **Engine variant** — An installed engine for the intended model and embedding method, with a verified usable range and an identifiable filename.
- **Run report** — The engine selection, observed execution counts and memory measurement status for one organizer execution.

## Success Criteria

### Measurable Outcomes

- **SC-001**: A 10,000-readable-photo run using capacity 32 processes all 10,000 photos in 313 calls: 312 batches of 32 and one batch of 16. Every readable photo appears exactly once in the original sorted order.
- **SC-002**: The 96-photo reference pilot at cutoff 0.13 completes through organizer Preview in three full batches of 32. Its grouping pairs match the recorded full-batch reference. The 33-photo fixture exercises a short tail with 33 correctly associated results. [Reference measurements](../../docs/benchmarks/open-images/build/batch32.json)
- **SC-003**: The compatibility cases in Story 2 pass with existing saved workflows and all five installed engine files retained.
- **SC-004**: For each reporting case in Story 3, batch totals reconcile with processed photos. A user can read the memory value or its explicit status in the workflow without opening a terminal.

## Assumptions

- The initial supported maximum is 32. Capacity is the selection objective. The matched pilot measured 12.60 photos/s at eight and 12.12 at 32; faster throughput is not an acceptance condition.
- On the Spark, the five installed Meta CLS variants are the intended family. Other embedding methods remain separate choices.
- A dedicated report viewer is an acceptable presentation. Its layout and connection mechanism are planning decisions. Existing saved workflows retain their selections; users can opt into largest-capacity selection explicitly.
