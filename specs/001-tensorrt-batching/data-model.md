# Data Model: TensorRT Batch Inference

## EngineProfile

- `minimum_batch_size`: integer equal to 1.
- `maximum_batch_size`: integer equal to 1, 4, or 8 for plans created by this project.
- `optimum_batch_size`: integer equal to `maximum_batch_size`.
- `input_shape`: `(batch, 3, 256, 256)` float32.
- `output_shape`: `(batch, 4096)` float32.

## PreparedPhotoBatch

- `pixels`: an ordered contiguous input tensor with a batch dimension from 1 through `EngineProfile.maximum_batch_size`.
- `embeddings`: one output row per input photo in the same order.

## BatchComparisonRecord

- `requested_batch_size`: one of 1, 2, 4, or 8.
- `enqueue_count`: positive integer.
- `median_gpu_time_per_image_ms`: positive number.
- `peak_memory`: recorded target-platform memory observation.
- `minimum_embedding_cosine_similarity`: number in the inclusive range `[-1, 1]`.
- `grouping_agreement`: whether the resulting group assignments agree with batch-one processing.
