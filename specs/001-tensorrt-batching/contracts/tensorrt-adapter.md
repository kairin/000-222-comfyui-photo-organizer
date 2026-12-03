# DINOv3 TensorRT adapter contract

## Accepted plan

The selected plan has one float32 input named `pixel_values` with shape `(batch, 3, 256, 256)` and one float32 output named `embedding` with shape `(batch, 4096)`. Its active profile accepts a minimum batch of one.

## Encoding behavior

- `encode_image(pixels, crop=False)` accepts one or more prepared images.
- It partitions input into chunks no larger than the plan's maximum supported batch size.
- It sets the actual input shape and performs one enqueue for each chunk.
- It returns a two-dimensional output whose row count equals the input row count and whose rows retain input order.
- It checks cancellation before every enqueue and synchronizes before returning.
- A plan with maximum batch size one follows the same path with one enqueue per image.
