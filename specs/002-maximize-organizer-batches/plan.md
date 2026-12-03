# Maximum-capacity batching and run reporting

**Feature** `002-maximize-organizer-batches` · **Git branch** `main` · **Date** 2026-12-03 · [Specification](spec.md)

## Summary

Add an explicit loader choice that fills the largest verified Meta CLS engine, up to 32 readable photos per call.
Keep the selected engine for the entire run. Append an optional-to-view report to the existing groups output.
A 10,000-photo run at capacity 32 takes 313 calls. Throughput and memory remain observations.

## Technical context

The project uses Python 3.10 or later, ComfyUI, Pillow, NumPy, PyTorch, optional TensorRT and a JavaScript browser extension.
The acceptance host is the DGX Spark with GB10 and TensorRT 10.13.3.9. GPU telemetry is optional.
The encoder buffers one batch of decoded photos. Existing path and embedding lists still scale with folder size.
Stream plan hashes from disk. Reuse validated identities within the process. Measure cold selection time separately from warm inference.
Keep the project’s existing service, workflow formats and installed plans.

## Constitution check

The installed constitution contains template placeholders. It defines no ratified gates.
Before and after design, the checks are the approved requirements, saved workflow compatibility, plan preservation and local project quality policy.
The design meets these gates. Implementation must supply the acceptance evidence.

## Project structure and ownership

| Owner | Exclusive implementation files or responsibility |
| --- | --- |
| A. Engine selection | `dinov3.py`, new `engine_inventory.py`, selection/profile tests |
| B. Photo preparation | `organizer.py`, buffering, grouping and move regression tests |
| C. Observation | New `run_report.py`, memory reader, lifecycle and formatting tests |
| D. Node integration | `__init__.py`, `uploads.py`, backend and upload contract tests |
| E. Browser and example | `web/organizer.js`, TensorRT example JSON and browser fixtures |
| F. Acceptance | New acceptance driver, isolated Spark runs and new raw results |
| G. Documentation | Project README, benchmark index, related research and workflow notes |

## Delivery order

1. Freeze the interfaces in [the workflow contract](contracts/workflow.md), [the observation contract](contracts/observation.md) and [the data model](data-model.md).
2. Run A, B and C independently against small fakes. B consumes an opened encoder's capacity and per-run counters.
3. Run D after A, B and C. E can build against the frozen wire contract. F can prepare fixtures independently.
4. Run compatibility and failure checks after joining the backend and browser changes. Run one Spark acceptance job at a time.
5. Give the verified evidence to G. Publish the procedure and findings after the independent review.

Use up to three workers plus a coordinator. Release each file owner before assigning another agent to that file.
Each handoff includes task IDs, files, commands, results, evidence locations and remaining limits. The coordinator owns task status and integration.
Use [the task list](tasks.md) for dependencies and pass conditions. Use [the validation guide](quickstart.md) for end-to-end checks.

## Evidence and documentation

Store new results beside the existing benchmark records under a distinct feature directory. Keep historical records as reference data.
Separate direct engine timings, organizer Preview elapsed time, selection cost and sampled process memory.
Use strict ASD-STE100-style instructions for operating and reproducing the feature. Use short descriptive prose for research and results.
Use one name for each mode, one action per numbered step, and explicit units. Link each measured claim to its raw record.
Preserve sample identity, cutoff, pooling, hardware, precision, measurement interval and test limits. Do not compare timings from different cohorts as paired results.

## Rollout

Validate in a separate Spark process against the installed model folders. Use disposable input copies for all move tests.
Distribute the opt-in example after acceptance. Existing saved workflows continue through their original selection paths.
To return to a prior choice, select its filename or CLIP. No engine rebuild or deletion is required.
