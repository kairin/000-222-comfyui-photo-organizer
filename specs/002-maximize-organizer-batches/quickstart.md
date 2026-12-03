# Validate maximum-capacity batching

Use these procedures to reproduce the acceptance results. The owner will run the 10,000-photo case separately.
Run the local checks from the repository root.

## Check the local implementation

1. Run the regression tests.

   ```bash
   python3 -m unittest discover -s tests
   ```

2. Check the browser extension.

   ```bash
   node --check web/organizer.js
   ```

3. Run the shared quality check.

   ```bash
   python3 ~/Apps/000-0-ai/local-bin/check-projects.py .
   ```

## Prepare the Spark

1. Wait for an idle GPU.
2. Use an isolated ComfyUI process with the target node and the five installed plans.
3. Use ComfyUI’s Python environment with its application directory on `PYTHONPATH`.
4. Set `PILOT` to the verified 96-photo manifest.
5. Set `SCALE` to the verified 10,000-photo manifest.
6. Set `EVIDENCE` to a new results directory.
7. Check each manifest against its repository copy.

   ```bash
   cmp "$PILOT" docs/benchmarks/open-images/96/sample.csv
   cmp "$SCALE" docs/benchmarks/open-images/10000/sample.csv
   ```

Each manifest needs a sibling `images/` directory. The driver checks every file hash.
If files are missing, copy the manifest into a separate work directory. Run `fetch_manifest.py` against that copy.
Use disposable copies for upload and Move tests. Keep the benchmark inputs and all engine files intact.

## Run the acceptance driver

1. Run the pilot through the actual organizer.

   ```bash
   python docs/benchmarks/open-images/scripts/verify_capacity_workflow.py --case pilot --sample "$PILOT" --node-dir . --output "$EVIDENCE/pilot.json"
   ```

2. Check the three 32-photo calls.
3. Check ordered filenames and group membership against the frozen reference at cutoff 0.13.
4. Check the 33-photo subset for one full batch and one single-photo call.
5. Check the mixed fixture for one skipped file and 33 accepted photos.
6. For the separate 10,000-photo check, run the scale case.

   ```bash
   python docs/benchmarks/open-images/scripts/verify_capacity_workflow.py --case scale --sample "$SCALE" --node-dir . --output "$EVIDENCE/scale.json"
   ```

7. Check the 313 actual calls and all 10,000 ordered results.
8. Compare the engine inventory before and after the run.

## Check the operator workflow

1. Open the updated TensorRT example.
2. Run Preview with 33 readable photos.
3. Read the engine filename and batch counts in the connected viewer.
4. Read the sampled process memory in MiB or its availability status.
5. Run an empty folder.
6. Check for zero calls and the empty-run memory status.
7. Open a saved batch-eight workflow.
8. Check for four batches of eight and one single-photo batch on the 33-photo fixture.
9. Open the saved CLIP example.
10. Check the original backend and links.
11. Use a disposable upload to check Preview and Apply.
12. Compare the completed move plan with the reviewed list.
13. Check cleanup of the completed upload.

Record each outcome. Keep failed results with their causes. Use the [workflow contract](contracts/workflow.md) for fallback and cancellation checks.

## Reproduce the compatibility record

Use the pre-feature node as `BASELINE`. Run the Spark check with its ComfyUI Python environment.
The browser check needs a disposable ComfyUI instance and two input folders named `fixture-33` and `fixture-1`.
Put the specified number of readable photos in each folder. Set `UI_URL` to its loopback URL.

1. Record the saved-engine, CLIP, server move, and upload checks.

   ```bash
   python docs/benchmarks/open-images/scripts/verify_capacity_compatibility.py \
     --baseline-dir "$BASELINE" --node-dir . --sample "$PILOT" --output "$EVIDENCE/backend.json"
   ```

2. Record the report viewer and browser Apply checks with Chrome.

   ```bash
   node docs/benchmarks/open-images/scripts/verify_capacity_browser.mjs \
     --url "$UI_URL" --output "$EVIDENCE/browser.json"
   ```

3. Combine the two records.

   ```bash
   python docs/benchmarks/open-images/scripts/verify_capacity_compatibility.py \
     --backend-evidence "$EVIDENCE/backend.json" --browser-evidence "$EVIDENCE/browser.json" \
     --output "$EVIDENCE/compatibility.json"
   ```
