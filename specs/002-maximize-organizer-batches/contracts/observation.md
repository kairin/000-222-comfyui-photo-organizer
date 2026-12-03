# GPU memory observation

Start observation at the first organizer lazy check, before requesting a loader or probing a plan. Direct calls start at organizer entry.
Keep one observer per run key. Repeated checks reuse it across the gap before execution.
Sample at entry, approximately every 250 ms, and before completion. Include selection, loading, inference, grouping, contact sheets and any requested server move.
Finish the sample window before formatting the final report. Release the observer in a finally block on success, failure and interruption.

Use optional NVIDIA Management Library process readings for the current PID and inference GPU. Match the GPU by UUID, including on a host with remapped CUDA devices.
Convert valid bytes to MiB. Missing bindings, unsupported counters, missing PID or invalid values yield an explicit status if no valid sample exists.
A single valid reading is an observation. Count it. Never display a missing reading as zero.
Report empty or all-invalid input as “No inference measurement” even if a probe occurred. On CLIP runs report the backend and the available process reading.
The reading includes other allocations held by the same process on that device. Sampling can miss a short peak. It does not control batch size.

For queued runs, stop abandoned observers when their prompt leaves the running queue. Use a weak prompt reference as a secondary cleanup guard.
Keep direct calls inside a bounded context. Close the sampler on error even if lazy resolution fails before organizer execution.
Do not retain photos, contexts or prompts inside sampling threads. Test repeated, cancelled, concurrent and abandoned scopes with a fake clock and reader.
