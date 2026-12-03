# Implementation tasks for maximum-capacity batching

Use the owner letters from [the plan](plan.md). Give implementation and test tasks to Terra workers. Give evidence consolidation to a documentation worker. Every item has a pass condition.
A worker owns only the listed files. Share the contract, prerequisites and expected evidence when assigning a task.
The coordinator updates these checkboxes after checking the result. Use the dispatch table below for dependencies.

## Phase 1. Setup

- [X] T001 Record the starting revision, local tests and Spark engine inventory in the implementation handoff. Compare file identities with `docs/benchmarks/open-images/build/batch32.json`. Pass when all five plans are present and existing work is accounted for.

## Phase 2. Foundation

- [X] T002 Freeze the handoff in `contracts/workflow.md` and `contracts/observation.md`. Check the current graph slots, loader migration, upload envelope and lazy callback order. Pass when A through F can use the same interfaces without editing another owner's files.

## Phase 3. US1: Fill the largest compatible engine (P1)

Independent acceptance: 1,003 readable photos produce 31 batches of 32 and one of 11 on the same engine.

- [X] T003 [P] [US1] A: Write `tests/test_engine_inventory.py` with fixture digests. Cover renamed copies, aliases, a wrong model with the same name, replacement at the same path, incompatible profiles, deterministic ties and no candidates. Each case must identify one winner or an explicit failure.
- [X] T004 [US1] A: Implement [data-model.md](data-model.md) `Variant.identity` in `engine_inventory.py`. Use the verified sizes and digests. Pass the identity and file-change cases from T003, including a same-size replacement.
- [X] T005 [US1] A: Resolve [data-model.md](data-model.md) `Variant.capacity` and `Selection.resolved` in `dinov3.py`. Retain the selected file identity. Pass the fake 32-to-16 fallback and changed-file cases. Hold at most one loaded candidate at a time.
- [X] T006 [US1] A: Expose the maximum-mode session capacity in `dinov3.py`. Retain adapter chunking for direct callers. Pass profile tests for static one, dynamic 1 to 32, an invalid lower bound and invalid output shape.
- [X] T007 [P] [US1] B: Write `tests/test_organizer_batches.py` with distinguishable images and a recording encoder. Cover 0, 1, 31, 32, 33, 1,003 and 10,000 inputs. Check the exact call sequence and row-to-path mapping. Include unreadable files across consecutive windows.
- [X] T008 [US1] B: Implement maximum-mode filling and [data-model.md](data-model.md) `Run.counts` in `organizer.py`. Pass T007 with bounded decoded buffers. Count skipped paths once. Preserve valid row order across skips. Progress reaches all examined paths.
- [X] T009 [US1] B: Check cancellation during preparation in `organizer.py`. Extend `tests/test_organizer_batches.py` for cancellation before a full buffer and between calls. Pass when later calls, completed upload plans and moves do not occur.
- [X] T010 [US1] D: Resolve the mode once per run in `__init__.py`. Connect lazy and direct calls to the same selected engine. In `tests/test_backend_selection.py`, assert that no candidate switch occurs after an inference error.

## Phase 4. US2: Preserve saved workflow behavior (P1)

Independent acceptance: a saved batch-eight selection processes 33 photos in five calls after installation of batch 32. Its planned moves match the baseline.

- [X] T011 [P] [US2] E: Capture the existing graph links and widget values in `tests/test_workflow_compatibility.py`. Cover saved filenames, legacy Boolean choices and the CLIP example. Pass when the fixtures distinguish each selection.
- [X] T012 [US2] A: Add [data-model.md](data-model.md) `Selection.request` to the choices in `dinov3.py`. Keep the old first choice, empty value, Boolean and manual list behavior. Pass loader tests for all four forms and the new choice.
- [X] T013 [US2] D: Integrate availability and fallback in `uploads.py` and `__init__.py`. Test explicit DINO failure, Auto with connected CLIP, Auto without fallback and forced CLIP in `tests/test_backend_selection.py`. The availability request must not load an engine.
- [X] T014 [US2] B: Preserve requested and resolved identity in the local Preview payload in `organizer.py`. Test duplicate basenames, a changed source and an invalid vector in `tests/test_organizer_batches.py`. Match previous explicit-engine membership, contact-sheet contents and move list.
- [X] T015 [US2] E: Update `web/organizer.js` and `workflows/Organize Photos (DINOv3 TensorRT).json`. Select the new choice only in that example. Pass saved graph round-trips and a browser check of backend switching, stale Preview detection and shared loader connections.

## Phase 5. US3: Show the current run (P2)

Independent acceptance: a 33-photo run shows two calls and a peak or status. A subsequent one-photo run shows one call and its own observation.

- [X] T016 [P] [US3] C: Write `tests/test_run_report.py` with a fake reader and clock. Cover process/device filtering, invalid readings, missing telemetry, overlapping runs and abandoned lazy checks. Pass when each case has an independent expected outcome.
- [X] T017 [US3] C: Implement [data-model.md](data-model.md) `Run.key` and `Run.memory` in `run_report.py`. Pass T016. Check peak conversion, entry and exit samples, nonblocking cleanup, and unavailable status without a numeric zero.
- [X] T018 [US3] A: Count [data-model.md](data-model.md) `Run.batches` at successful enqueue in `dinov3.py`. Test full, short, failed and repeated sessions in `tests/test_dinov3_profile.py`. Sum actual calls only and reset the histogram between sessions.
- [X] T019 [US3] C: Format the snapshot in `run_report.py`. Pass snapshot tests for a 32+1 run, CLIP, unavailable memory, rejected vectors, and zero inference. Include filename, units, scope and actual counts.
- [X] T020 [US3] D: Attach and close observation across lazy and direct entry in `__init__.py`. Test repeated lazy checks, selection failure, fallback load, cancellation and a failed upstream dependency. Pass when a later execution cannot inherit the earlier reading or worker thread.
- [X] T021 [US3] B: Finish observation and append the snapshot in `organizer.py`. Pass tests for server and upload results, including the existing two outputs. A failed measurement must yield the same accepted photos and move list.
- [X] T022 [US3] E: Check the connected report viewer in `workflows/Organize Photos (DINOv3 TensorRT).json`. Run two successive Previews. Verify that the second report replaces the first and old graphs work without a new connection.

## Phase 6. Integration, evidence and documentation

- [X] T023 [P] F: Add `docs/benchmarks/open-images/scripts/verify_capacity_workflow.py` as specified in [quickstart.md](quickstart.md). Reuse manifest and Preview checks. Fail on a hash mismatch, missing photo, duplicate result or overwritten evidence path. Trace real enqueues independently of the displayed histogram.
- [X] T024 F: Run the pilot and short-tail cases through real organizer Preview. Save `docs/benchmarks/open-images/build/maximum-capacity/pilot.json`. Require three calls for 96, exact reference grouping pairs, ordered results and the 32+1 tail. Capture the UI report, timing window and memory status.
- [ ] T025 **Deferred to the owner on 2026-12-03.** Run the complete 10,000-photo case through the organizer. Save `docs/benchmarks/open-images/build/maximum-capacity/scale.json`. Verify 313 calls, 10,000 distinct input paths, output order and a final batch of 16. Compare model inventory before and after. A mock or resumed embedding cache cannot pass this task.
- [X] T026 F: Exercise installed workflows on disposable folders and uploads. Save `docs/benchmarks/open-images/build/maximum-capacity/compatibility.json`. Record explicit-eight, CLIP, Auto, manual failures, empty inputs, Apply after Preview, stale Preview rejection and upload cleanup. Compare actual move destinations with the reviewed list.
- [X] T027 [P] G: Audit existing claims in `docs/benchmarks/open-images/README.md`, `tensorrt-research.md` and `multibatch-workflow-review.md` in that directory. Prepare a claim-to-record list for handoff. Identify direct, end-to-end and external findings separately.
- [X] T028 G: Consolidate verified measurements in `docs/benchmarks/open-images/README.md`. Use one table for each matched comparison. Link raw samples, full and partial results, versions, cutoff, timing scope and memory scope. Check every number against its source. Record what the experiment establishes and its limits.
- [X] T029 G: Update the operating procedure in `README.md` and the two related benchmark notes from T027. Give prerequisites, numbered actions, expected report and fallback behavior. Explain capacity versus throughput once. Link to the canonical measurements. Pass the documentation check below.
- [X] T030 Integrator: Run [quickstart.md](quickstart.md) and the local baseline. Review source links, report examples, retained plan identities and all acceptance records. Record pass, failure or unavailable evidence per requirement. For this handoff, verify SC-002 through SC-004. Track the owner’s SC-001 run separately under T025.

## Dispatch and dependencies

Each range below runs in the listed order for that owner. The prerequisites column names additional cross-owner dependencies.

| Owner | Tasks in order | Additional prerequisites |
| --- | --- | --- |
| Coordinator | T001, T002 | None |
| A | T003, T004, T005, T006, T012, T018 | T002 |
| B | T007, T008, T009, T014, T021 | T002. T021 also needs T018 and T019 |
| C | T016, T017, T019 | T002 |
| D | T010, T013, T020 | T010 needs T005 and T008. T013 needs T012. T020 needs T017 |
| E | T011, T015, T022 | T002. T015 needs T013 and T014. T022 needs T020 and T021 |
| F | T023, T024, T025, T026 | T023 needs T002. T024 needs T022 |
| G | T027, T028, T029 | T027 needs T002. T028 needs T024 through T026 |
| Integrator | T030 | T026 and T029 |

Start A, B and C after T002. Use a free slot for E's fixtures, F's driver or G's source audit.
Start D once selection and preparation exist. E and D must use the same frozen selector and upload contract.
Serialize Spark measurements. CPU and documentation work can continue during the GPU run.
The first demonstration is a direct organizer run with maximum selection. Release the example after compatibility and reporting pass.

## Documentation acceptance

Use strict ASD-STE100-style procedures and STE-style descriptive text. Keep one instruction per step. Use one term per concept.
Keep exact filenames, UI labels and units. Retain conditions and limits when shortening a sentence.
Run `python3 ~/.agents/skills/ste-writing/ste-lint.py --strict` on changed procedures. Use the default mode for explanatory text.
For mixed documents, check the edited sections separately. Record the mode, score and any unresolved findings.
Target fewer than 1.5 findings per 100 words for procedures and fewer than 2.5 for descriptions.
Check the meaning manually. A lint score cannot certify full conformance.

## Acceptance map

| Requirement | Evidence tasks |
| --- | --- |
| FR-001, FR-002 | T003 through T006, T010 through T013, T015, T024 |
| FR-003, SC-001 | T007 through T009, T018, T025 |
| FR-004, SC-003 | T009 through T015, T026 |
| FR-005, FR-006, SC-004 | T016 through T022, T024, T026 |
| SC-002 | T023, T024 |

## Implementation handoff

The starting revision was `fb46e8c`. All nine starting unit tests passed.
The existing local changes included the engine adapter, builder, comparison tools, reports, and feature specifications.
On the Spark, all five filenames and byte counts matched `build/batch32.json`. The batch-16 file had two hard links.
The loader, organizer, and browser use the selection and upload fields in [the workflow contract](contracts/workflow.md).
The two existing output sockets feed the report viewer and contact sheet. The first lazy callback starts process observation.

The pilot used the 96 verified source images. At cutoff 0.13, Preview matched every reference group and the full ordered path list.
Its three successful enqueues had 32 photos each. The tail and mixed cases each submitted 32 + 1.
The empty folder made zero calls. [Pilot evidence](../../docs/benchmarks/open-images/build/maximum-capacity/pilot.json)

The owner reserved the real 10,000-photo run for later. The coordinator stopped the isolated driver on 2026-12-03.
The scale manifest and input hashes passed preflight. There is no completed scale result.
At capacity 32, 312 full calls and one call of 16 are the expected counts for 10,000 readable photos.

| Acceptance check | Outcome | Evidence |
| --- | --- | --- |
| FR-001, FR-002 | Passed. New mode selects the approved plan. Manual selection, static profiles and short tails still work. | [Inventory tests](../../tests/test_engine_inventory.py), [adapter tests](../../tests/test_dinov3_profile.py), [pilot](../../docs/benchmarks/open-images/build/maximum-capacity/pilot.json) |
| FR-003, SC-001 | Batching and path association pass the 1,003- and 10,000-input fixture tests. The owner deferred SC-001 on real photos. | [Batch tests](../../tests/test_organizer_batches.py), T025 |
| SC-002 | Passed. No change in the 96-photo grouping or path order. | [Pilot](../../docs/benchmarks/open-images/build/maximum-capacity/pilot.json) |
| FR-004, SC-003 | Passed. The saved batch-eight selection matched all 33 paths, group membership, contact-sheet bytes and planned destinations. | [Compatibility evidence](../../docs/benchmarks/open-images/build/maximum-capacity/compatibility.json) |
| FR-005, FR-006, SC-004 | Passed. Two queued Previews have different run IDs, sample windows and actual batch counts. Missing telemetry preserves the plan and contact sheet. | [Browser reports](../../docs/benchmarks/open-images/build/maximum-capacity/compatibility.json), [observation tests](../../tests/test_run_report.py) |

A separate one-photo Preview used the Spark’s installed TensorRT runtime helper. It ran one call on the batch-32 plan.
All five installed engine files retained their original identities. The batch-16 scratch file and model entry still share one inode.
The strict check of the changed procedure returned 1.35 findings per 100 words. The four explanatory documents scored 1.44 to 1.91.

The final Spark suite passed all 57 tests. The local system Python passed 44 tests and skipped 13 that need ComfyUI dependencies.
The shared project check, Ruff, JavaScript syntax checks and relative documentation links passed.
The temporary validation server stopped after acceptance. The production server responded on port 8188.

## Phase 7: Convergence

- **T031 — Out of scope (owner decision).** The current workflow has one organizer. Shared-loader behavior across multiple organizers is outside this scope.
- **T032 — Out of scope (owner decision).** Late Preview cancellation during contact-sheet creation is outside the current workflow scope.
- **T033 — Out of scope (owner decision).** Memory sampler fault handling does not address GPU memory exhaustion or a system-wide hang.
- [X] T034 Verify an explicit or default TensorRT engine on empty input and report its validated capacity. Cover an empty folder with a valid manual batch-eight plan and with a missing explicit plan through the organizer entry point. Require capacity eight, zero enqueues and no inference measurement for the valid plan, and the explicit loader error for the missing plan. Preserve Auto and CLIP behavior per FR-005, US2/AC1, US3/AC3 (partial)
- [X] T035 Extend the selection and organizer regression tests through first inference after a rejected batch-32 probe. With 33 distinguishable inputs, verify one pinned batch-16 engine, calls of 16, 16 and 1, and every row in source order. In a separate case, replace the selected file after probing and verify failure before any enqueue on that file or another engine per US1/AC2, FR-002, T005 (partial)
- [X] T036 Strengthen the evidence check in `docs/benchmarks/open-images/scripts/verify_capacity_compatibility.py`. Require backend modes, shared loader links, Preview without the viewer, viewer replacement, and the two run reports with their expected batches and memory value or status. Test that removing or falsifying required evidence prevents publication and that the recorded passing evidence is accepted per SC-003, SC-004, T022, T026, T030 (partial)
- [X] T037 Use the organizer's supported TensorRT runtime resolution in both compatibility producer paths in `docs/benchmarks/open-images/scripts/verify_capacity_compatibility.py`. Verify that the enqueue trace attaches to the runtime used by the encoder when only the Spark helper is available, and retain coverage for a standard TensorRT import per T026, T030, plan Spark validation (partial)
- [X] T038 Update the evidence and selection section of `docs/benchmarks/open-images/multibatch-workflow-review.md`. Describe the implemented behavior in the present tense. Attribute the batch-eight throughput advantage to the matched direct-engine run and the batch-32 grouping and call counts to the organizer pilot. Link each result to its existing raw record and run the descriptive STE check per T028, T029, plan evidence and documentation (partial)
  - **Field outcome (2026-12-03).** The batch-32 engine processed all 17,340 photos in 542 calls. It filled 541 batches of 32 and used the same engine for the last 28. At cutoff 0.89, 10,638 photos formed 1,091 groups and 6,702 were unmatched. Preview skipped 0 photos. The prompt took 1,937.775 s (8.95 photos/s). Peak sampled process GPU memory was 13,791 MiB. The Preview plan contained 17,340 distinct sources and destinations. [Field run record](../../docs/benchmarks/open-images/build/maximum-capacity/field-2026-12-03-90a9ec26.json)
  - Lead the workflow review with this field result. Keep its timing separate from the matched direct-engine benchmark. T025 uses a different, fixed 10,000-photo sample. [Workflow screenshots](../../README.md#photos-on-your-computer)

## Phase 8. Future implementation

- [X] T039 Show elapsed time for each Photo Organizer step in the existing workflow. Display a running timer beside the active step. Keep the final duration for each completed step visible in a timing summary.
  - **Browser steps.** Time local folder scanning, upload, Apply or Resume, and temporary upload cleanup. Start each timer when the operation begins. Exclude the time the operator spends reviewing results or confirming a move.
  - **Server steps.** Time engine selection and loading, folder scanning, image preparation, encoding, grouping, contact-sheet creation, move-plan preparation, and server moves where applicable. Accumulate preparation and encoding time across batches. Label encoding as elapsed time measured by the organizer.
  - **Timing rules.** Use a monotonic clock on the side performing each step. Show units. Keep browser and server totals separate. Count each interval once within its total. Mark skipped steps explicitly. Stop timers on success, error, or cancellation and start fresh for the next operation.
  - **Acceptance.** Use a controlled clock to verify stage durations across two batches, cancellation, and consecutive runs. Check the visible timer and summary for a server-folder Preview and a browser upload followed by Preview and Apply. Existing workflows must retain their connections, outputs, and move behavior.


### Verification

- T034 passed on isolated Spark ComfyUI with a real manual batch-eight plan and a missing plan.
- T035 passed with 33 distinguishable images, a rejected batch-32 probe, and a replaced file.
- T036 accepted the recorded browser evidence and rejected missing checks and an incomplete memory report.
- T037 passed standard, Spark helper, and adapter-selected runtime checks.
- T038 scored 1.55 findings per 100 words in descriptive STE lint.
- T039 passed controlled-clock tests and isolated Chrome checks for Preview, upload, Apply, and cleanup. The 33-photo report showed two calls, followed by a fresh one-call report for the single-photo run.
