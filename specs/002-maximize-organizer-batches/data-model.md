# Data model

| Field | Meaning and rules |
| --- | --- |
| `Variant.identity` | SHA-256 of an approved Meta CLS plan. The inventory records its byte count and known profile as search hints. |
| `Variant.capacity` | Largest usable batch for this run, up to 32. The live profile must accept every size from one to that value. |
| `Selection.request` | Saved filename, legacy default, or the literal choice `Largest compatible engine`. |
| `Selection.resolved` | Actual installed filename and file identity for this run. CLIP has no TensorRT selection. |
| `Run.counts` | Discovered photo paths, accepted embeddings, skipped photos, and separate file operation errors. Each discovered photo has one final disposition. |
| `Run.batches` | Counts of successful TensorRT calls by actual batch size. A fresh session starts with an empty histogram. |
| `Run.memory` | Highest valid observed process reading in MiB, sample count, interval and status. An unavailable value has no numeric peak. |
| `Run.key` | Prompt ID and organizer node ID. Direct calls outside a prompt use a fresh local scope. |

A selection starts unresolved. Before inference, it acquires one compatible engine or follows the existing backend fallback. After the first call it stays fixed.
A report moves from observation to completion or cancellation. Completion publishes one snapshot. Cancellation discards incomplete Apply data.

For a successful run, sum the histogram counts to get the call count. Multiply each size by its count to get images submitted.
A bad decode never enters the histogram. If an engine returns an unusable vector, count its submission and its rejection separately.
This distinguishes skipped inputs from rejected outputs and preserves the existing handling of invalid vectors.
