# Workflow contract

## Selection

1. Append `Largest compatible engine` to the engine choices. Preserve the first choice and the historical Boolean migration. Set the choice explicitly in the distributed TensorRT example.
2. In this mode, enumerate registered plan paths. Deduplicate aliases and use the approved digests in [research.md](../research.md). Keep all existing files available for manual use.
3. Use the recorded size and capacity to order candidates. Resolve equal capacities by case-folded relative filename, then exact filename. Verify identity and file stability before probing. Cache only successful immutable file facts by resolved path, device, inode, size, mtime and ctime. Refresh the available inventory each run.
4. Verify the selected GPU, TensorRT input/output names and types, legal single-photo shape, largest usable input and corresponding output shape. Confirm the min/opt/max information against the approved record. Use the existing static batch-one path. Reject inconsistencies and continue with the next candidate.
5. Bind one compatible engine before inference. Release each rejected context before probing another. Reuse the selection across repeated lazy checks for the same run. A changed file invalidates the probe. A mid-inference error terminates the run.
6. Use the current Auto fallback if all candidates fail. Explicit DINO reports the failure. Preserve the loader's manual, default and CLIP paths.

The existing availability endpoint retains its Boolean response. For the new choice it reports whether a potential family candidate is installed. Keep GPU work in execution.
The backend decides runtime compatibility. Preserve the requested backend and legacy toggle rules when the browser initializes the example.

## Preparation and progress

Use the new fill policy only for maximum-capacity selection. Manual and CLIP runs retain their existing preparation boundaries.
Keep up to B decoded crops with their paths and signatures. Add each readable photo in scan order. Submit a full buffer immediately. Flush the remainder once.
Check cancellation between decodes and before each call. Update progress by examined paths, including skips, even before a full buffer is ready.
Keep the strict count and order check on returned rows. Preserve signature checks before moves and existing partial move error handling.

## Display and Apply

Append a run section to the existing groups string shown in PreviewAny. Use labels for backend, selection, resolved filename, capacity, accepted photos, skipped photos, submitted photos, calls, batch sizes and GPU memory.
Example: 33 readable photos yield two calls, one at 32 and one at 1. Show TensorRT fields as inapplicable for CLIP. Empty input has zero calls.
Keep output slots 0 and 1, their types, and all existing graph links. The example must visibly connect the report viewer.
For uploaded Preview, preserve the requested selector in `vision_engine` for the existing browser comparison. Carry the resolved filename separately.
Apply uses the reviewed move list. Changing the selector, backend, folder or cutoff requires a new Preview. Apply never chooses another engine.

## Worker handoff

The loader keeps the requested value in `engine`. Add a run-local resolution that returns a pinned manual encoder and usable capacity.
Keep the requested and resolved values distinct when passing them into `organize_images`.
Expose `fill_capacity` on the opened session only for the new mode. Expose a fresh `batch_counts` mapping on each TensorRT session.
The adapter increments that mapping after each successful enqueue. The organizer copies it before closing the session.
Use the additional upload-plan field `resolved_vision_engine` for the actual filename. Keep the existing `vision_engine` field for the saved selector.
Pass an optional run observer into the organizer. Existing direct callers can omit it.
Finish observation after the last organizer action. Append the formatted snapshot before returning the existing result tuple or upload envelope.
