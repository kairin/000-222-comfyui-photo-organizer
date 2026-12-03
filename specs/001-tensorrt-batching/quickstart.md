# Validation Quickstart

## Build plans on the DGX Spark

Use the supported DINOv3 ONNX graph and its `.onnx.data` file in the same directory. Build each plan to a new destination.

```bash
python tools/build_dinov3_engine.py /path/to/dinov3_vit7b16.onnx /path/to/models/photo_organizer/dinov3_vit7b16.plan
python tools/build_dinov3_engine.py --max-batch-size 4 /path/to/dinov3_vit7b16.onnx /path/to/models/photo_organizer/dinov3_vit7b16_batch4.plan
python tools/build_dinov3_engine.py --max-batch-size 8 /path/to/dinov3_vit7b16.onnx /path/to/models/photo_organizer/dinov3_vit7b16_batch8.plan
```

## Preview validation

1. Select each plan in the existing TensorRT loader and run Preview on the same folder containing at least eight readable photos plus one unreadable file.
2. Confirm batch-one completes as before.
3. Confirm the photo order is the same for each plan. Compare group membership at a fixed cutoff and record any differences.
4. Run the batch comparison at one, two, four, and eight photos per inference and retain the resulting metrics described in `data-model.md`.

From the repository root, run these checks with ComfyUI on the Python import path and the matching TensorRT bindings installed. The pilot manifest must have an adjacent `images/` directory.

```bash
python docs/benchmarks/open-images/scripts/compare_batching.py --legacy-engine /path/to/models/photo_organizer/dinov3_vit7b16.plan --batch-engine /path/to/models/photo_organizer/dinov3_vit7b16_batch8.plan --sample /path/to/pilot/sample.csv --output /tmp/batching.json
python docs/benchmarks/open-images/scripts/compare_previews.py --node-dir . --sample /path/to/pilot/sample.csv --output /tmp/batch-previews.json
```

## Expected results

- The eight-readable-photo input yields eight ordered embeddings under both plans.
- The eight-photo plan emits one inference call for eight photos and one call for seven photos.
- The comparison records agreement and timing for each requested batch size.
