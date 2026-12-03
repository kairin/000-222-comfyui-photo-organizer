# Research: TensorRT Batch Inference

## Decision: Build a plan with a selectable maximum batch size

The builder exposes `--max-batch-size` with choices `1`, `4`, and `8`. The default remains `1`. An eight-photo plan uses TensorRT profile shapes `(1, 3, 256, 256)`, `(8, 3, 256, 256)`, and `(8, 3, 256, 256)` for minimum, optimum, and maximum. This accepts partial final batches and optimizes tactics for the requested throughput target.

**Rationale**: The installed Meta CLS ONNX graph and external weights on the DGX Spark were reused successfully. The original plan reported minimum, optimum, and maximum batch sizes of one. The new plan passed inference for every size from one through eight. TensorRT requires the build-time optimization profile to accept each runtime shape.

**Alternatives considered**: A dynamic range with a separate optimum was rejected because operators need only the established batch-one baseline and the four- and eight-photo targets.

## Decision: Discover the profile at runtime and chunk to its maximum batch

The adapter reads the profile after deserialization, verifies its fixed image dimensions and DINOv3 output contract, and uses the profile maximum batch size to partition the prepared tensor. It sets the input shape once per chunk, binds the corresponding slice of the output tensor, and performs a single enqueue for that chunk.

**Rationale**: The organizer already supplies a tensor of readable photos in deterministic order. This approach keeps legacy plans usable and handles a final partial chunk without padding.

**Alternatives considered**: Using a new organizer setting was rejected because profile-driven behavior avoids a setting that could exceed the selected engine. Padding a partial chunk was rejected because it adds meaningless inference and mapping complexity.

## Decision: Preserve compatibility and prove fidelity on the Spark

Existing batch-one plans remain valid. GPU evidence compares batch sizes one, two, four, and eight using the same photo order and records timing, peak memory, enqueue count, embedding cosine agreement, and grouping agreement.

**Rationale**: On the 96-photo pilot, full batches of eight gave identical grouping pairs at cutoff 0.13 and 1.20× the throughput of the original engine. Smaller batches on the same new plan changed 11 grouping pairs. See the [GPU measurements](../../docs/benchmarks/open-images/build/batching.json).

**Alternatives considered**: Treating prior PyTorch batch-eight measurements as TensorRT evidence was rejected because they use a different runtime.
