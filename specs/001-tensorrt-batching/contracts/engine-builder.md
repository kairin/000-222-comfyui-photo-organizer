# DINOv3 TensorRT builder contract

## Invocation

`python tools/build_dinov3_engine.py [--max-batch-size {1,4,8}] ONNX ENGINE`

## Behavior

- The optional flag defaults to `1`.
- The builder rejects values other than `1`, `4`, and `8` through argument validation.
- It continues to reject an existing destination, a missing parent directory, missing ONNX graph or external weights, and insufficient destination disk capacity.
- The batch profile uses minimum `1`, optimum equal to the selected maximum, and maximum equal to the selected maximum.
- The generated file is written atomically at the requested destination.
