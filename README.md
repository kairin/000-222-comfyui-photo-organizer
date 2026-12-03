# ComfyUI Photo Organizer

Group photos by visual similarity and review a contact sheet before moving
the originals. The organizer accepts a folder on the ComfyUI server or a
folder selected in the browser.

![The organizer showing groups and a contact sheet for synthetic images](docs/preview.png)

## Install

1. Clone this repository into your ComfyUI `custom_nodes` directory.
2. Restart ComfyUI. The default workflow uses the PyTorch, Pillow, NumPy and
   aiohttp dependencies already installed with ComfyUI.
3. The [starter workflow](workflows/Organize%20Photos%20%28CLIP%29.json)
   uses OpenCLIP ViT-H/14. Download the
   [ViT-H/14 vision encoder weights hosted by IP-Adapter](https://huggingface.co/h94/IP-Adapter/blob/main/models/image_encoder/model.safetensors)
   and save them as `ComfyUI/models/clip_vision/clip_vision_h.safetensors`.
   If you already have a compatible vision encoder, select its existing
   filename in **Load CLIP Vision**.
4. Open the workflow in ComfyUI. The initial test environment used
   ComfyUI 0.47.0 and frontend 1.60.3.

## Use

### Photos on your computer

| Step | What to do | What to check |
| --- | --- | --- |
| 1. Upload | Open ComfyUI in Chrome or Edge on localhost or a trusted HTTPS address. Select **Choose local folder…** and pick your photo folder. | Wait for **Upload complete**. ComfyUI receives temporary copies of photos in the folder and its subfolders. |
| 2. Preview | Set **action** to **Preview**, then press **Run**. | The progress node shows scanning, preparation, grouping, and contact sheet creation. It also counts skipped photos. |
| 3. Review | Open the contact sheet and group list. Run Preview again after changing the similarity cutoff or switching engines. | The sheet shows examples near the cutoff. Lower values make it easier to join a group. **Unmatched** lists photos that ended up alone. |
| 4. Apply | Select **Apply groups on this computer** and confirm the move. | Photos go into a dated folder under `By Theme/` with a `move-plan.json`. The browser verifies each copy before removing its original and clears the server upload when all moves succeed. |

<details>
<summary>Upload, Preview, and Apply with step timings</summary>

**Upload complete.** The browser uploaded 13 photos in 0.5 s.

![Thirteen photos ready to preview, with browser timing](docs/upload-complete-13-photos.png)

**Engine selection.** After **Run**, the server progress panel shows the
elapsed time for the active step.

![Live TensorRT engine selection timer](docs/engine-selection-13-photos.png)

**Preview ready.** The batch-32 engine processed all 13 photos in one call.
At cutoff 0.94, 11 photos formed two groups and two were unmatched.
Measured server steps took 13.4 s, including 10.0 s for engine selection,
1.4 s for encoder loading, and 1.1 s for encoding.

![Completed Preview with server step timings](docs/preview-ready-13-photos.png)

The contact sheet shows the closest scores on either side of the 0.94 cutoff.
The photo that scored 0.967 joined its best group. The photo that scored 0.939
started a new group. The resulting groups contain seven and four photos, with
two unmatched.

![Contact sheet showing cutoff examples and group counts for the 13-photo run](docs/contact-sheet-13-photos.png)

**Apply complete.** The browser moved all 13 photos into `By Theme` and
removed the temporary server copies. Apply took 0.4 s. The browser measured
1.0 s across its steps. The measured totals exclude review and confirmation time.

![Completed Apply with the browser and server timing summaries](docs/apply-complete-13-photos.png)

</details>

<details>
<summary>Preview and Apply with 24 demo photos</summary>

**Preview** prepared 24 photos. The contact sheet shows examples from the
resulting groups.

![Completed Preview showing 24 photos prepared with DINOv3 TensorRT](docs/preview-progress-4060-photos.png)

**Apply** moved all 24 photos into `By Theme` and cleared the temporary
server upload.

![Completed Apply showing 24 photos moved and the server copies removed](docs/apply-progress-4060-photos.png)

</details>

#### Step timings

The progress panel shows the elapsed time for the active step. Completed steps
keep their durations in the panel. The browser measures folder scan, upload,
local moves, and cleanup. The server measures engine work, folder scan, photo
preparation, encoding, grouping, the contact sheet, and any move plan or server
moves. The browser and server display separate totals. Review and confirmation
time fall outside these totals.

#### Resume an interrupted move

| Step | What to do | What to check |
| --- | --- | --- |
| 1. Restore access | Reopen the workflow, select **Resume interrupted move…**, and choose the original folder containing `By Theme`. | Select the saved run if the browser lists more than one. |
| 2. Continue | Confirm the saved move plan. | The organizer counts photos already moved and keeps an original if its destination contains a different copy. Resume uses the saved groups without a fresh upload or Preview. |

If a move fails, the server keeps its temporary copies. After a browser
reload, abandoned uploads may need administrator cleanup in
`ComfyUI/input/photo-organizer-uploads/`. Confirm that no jobs use them before
removal. Use a ComfyUI instance you trust because it receives photo copies.

### Photos on the server

| Step | What to do |
| --- | --- |
| 1. Select | Enter a path relative to the ComfyUI input directory or an absolute path inside an allowed root. |
| 2. Preview | Set **action** to **Preview**, press **Run**, and review the proposed groups. |
| 3. Move | Select **Move into theme folders** and press **Run** again to organize the photos on the server. |

To allow additional roots, set `PHOTO_ORGANIZER_ROOTS` before starting
ComfyUI. Separate paths with `:` on Linux or `;` on Windows.

The scan skips hidden files, symbolic links and the selected folder's
existing `By Theme` output. Move plans cover image files. Sidecar files
remain in their original locations.

## Optional DINOv3 TensorRT

### 1. What to download

Meta publishes the original DINOv3 ViT-7B/16 checkpoint as Safetensors shards
for Transformers. Start there for the model card, architecture, and license.
[Original DINOv3 model](https://huggingface.co/facebook/dinov3-vit7b16-pretrain-lvd1689m)

The TensorRT builder uses a community ONNX export of that checkpoint. Download
both files below into the same directory and keep their original names. The
graph references the weights file by name. Review the model license before use.
[ONNX export and license](https://huggingface.co/comicbox/dinov3-vit7b16-onnx)

- [`dinov3_vit7b16.onnx`](https://huggingface.co/comicbox/dinov3-vit7b16-onnx/resolve/main/dinov3_vit7b16.onnx)
  defines the model graph and is about 4 MB.
- [`dinov3_vit7b16.onnx.data`](https://huggingface.co/comicbox/dinov3-vit7b16-onnx/resolve/main/dinov3_vit7b16.onnx.data)
  contains the model weights and is about 13 GB.

#### Requirements

| Component | Minimum or planning target | Tested NVIDIA DGX Spark |
| --- | --- | --- |
| GPU | NVIDIA CUDA GPU supported by your TensorRT build | GB10 Grace Blackwell |
| GPU-accessible memory | About 13 GB for weights plus runtime overhead. Plan for about 16 GiB free for inference or 24 GiB available for building the engine. | 128 GB unified memory, shared by CPU and GPU. Linux reported 121.6 GiB total. |
| Disk space | Plan for at least 30 GB free for the download and generated engine, plus space for the runtime if needed. | 1 TB NVMe SSD. The weights and engine together use about 27 GB. |
| CUDA and TensorRT | CUDA-enabled PyTorch and a matching TensorRT 10.x Python package, version 10.13 or newer | PyTorch 2.13 with CUDA 13.0, driver 580.196.07, TensorRT 10.13.3.9 |
| OS and ComfyUI | A platform supported by your TensorRT package and Python 3.10 or newer in the ComfyUI environment | Ubuntu 24.04 on ARM64, Python 3.13, ComfyUI 0.47.0 and frontend 1.60.3 |

The memory figures are planning estimates. The exact amount depends on the
GPU, TensorRT version, and other models in memory. Use the package that
matches your CUDA setup. [TensorRT 10.x support matrix](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/getting-started/support-matrix.html) · [DGX Spark hardware](https://docs.nvidia.com/dgx/dgx-spark/hardware.html)

### 2. What the builder does

TensorRT reads the ONNX graph and its external weights, then compiles them
into a `.plan` engine for the GPU and TensorRT version you build with.
ComfyUI loads that engine during Preview, so each run can reuse the result
of the one-time build. Rebuild the engine if your GPU or TensorRT version
changes and the engine cannot load. [TensorRT engine compatibility](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/engine-compatibility.html)

Create `ComfyUI/models/photo_organizer/`. From this repository, use
ComfyUI's Python to run the builder with your own input and output paths.

```text
python tools/build_dinov3_engine.py /path/to/dinov3_vit7b16.onnx /path/to/ComfyUI/models/photo_organizer/dinov3_vit7b16.plan
```

The default engine processes one photo for each TensorRT inference. To build a
separate engine that accepts batches of up to eight photos, give it a distinct
name and pass `--max-batch-size 8`:

```text
python tools/build_dinov3_engine.py /path/to/dinov3_vit7b16.onnx /path/to/ComfyUI/models/photo_organizer/dinov3_vit7b16_batch8.plan --max-batch-size 8
```

Keep all engines in `photo_organizer`. Existing workflows keep their saved
engine choice. The new **Largest compatible engine** choice is opt-in.
It selects one approved Meta CLS engine for one run. It then fills that engine
with readable photos and sends one short final batch when necessary.

The adapter checks the TensorRT profile and output shape. It keeps legacy
batch-one plans valid. The run report shows the resolved filename, capacity,
and actual enqueue sizes. Select a saved filename to retain its existing
preparation boundary.

The Spark experiment built target-specific 1–16 and 1–32 plans from the same
ONNX graph and weights. These files remain separate from the public builder.
The public builder exposes 1, 4, and 8. Read the [multi-batch workflow review](docs/benchmarks/open-images/multibatch-workflow-review.md)
before you select a larger plan.

Build and run the engine on the target NVIDIA system. Open the
[TensorRT workflow](workflows/Organize%20Photos%20%28DINOv3%20TensorRT%29.json),
set **Vision backend** to **Auto**, **DINOv3 TensorRT**, or **CLIP ViT-H/14**.
The distributed example saves **Auto** and **Largest compatible engine**.
Auto uses DINOv3 when the selected engine passes its run-time check. It uses
CLIP when DINOv3 is unavailable. Select DINOv3 to report a DINOv3 failure.
Select CLIP to use CLIP without a DINOv3 check. The old Boolean selection
remains only for saved workflows. The browser converts it to the matching
backend mode.

Use the **engine** dropdown in **Load DINOv3 ViT-7B (TensorRT)** to select a
saved filename or **Largest compatible engine**. The loader keeps the default
filename first when it exists. Largest mode checks approved plan identity and
run-time TensorRT compatibility before inference.

Run **Preview** before you apply a move. Read the connected **PreviewAny**
viewer after each run. It shows the backend, resolved engine, capacity, actual
batch sizes, and sampled GPU-memory status. Run Preview again after you change
the backend, engine, folder, or similarity. To return to an earlier choice,
select its saved engine filename or select **CLIP ViT-H/14**.

The loader lists `.plan` and `.engine` files under
`ComfyUI/models/photo_organizer/`, including its subfolders. To use another
folder on the computer running ComfyUI, add it to `extra_model_paths.yaml`
and restart ComfyUI. For example, use an absolute path such as
`/path/to/engines`.

```yaml
organizer_engines:
  photo_organizer: /path/to/engines
```

### 3. Compare grouping and speed

DINOv3 represents each photo with 4,096 numbers. The organizer compares these
embeddings to group similar photos. Use **Preview** on the same folder with
each **Vision backend** mode. Check the backend and resolved engine fields in
**Review group assignments** after each run.

The similarity control accepts values from 0.00 to 0.98. Adjust the cutoff
for each engine and compare the contact sheets. In the 10,000-photo benchmark,
the selected cutoffs were 0.13 for Meta CLS and 0.80 for ComicBox patch mean.
Both cutoffs came from the wider search on the validation set.

| DINOv3 runtime on DGX Spark | Batch size | Median GPU time per photo |
| --- | ---: | ---: |
| TensorRT | 1 | **94.25 ms** |
| PyTorch SDPA | 1 | 127.54 ms |
| PyTorch SDPA | 8 | **68.94 ms** |

At batch 1, TensorRT used **26.1% less GPU time per photo** than PyTorch SDPA.
PyTorch SDPA at batch 8 processed the most photos per second. These timings cover GPU
inference and exclude decoding, uploads, grouping, and file moves.
Separate direct TensorRT experiments on the 96-photo pilot found batch 8 had
the highest observed throughput per GiB among the 1, 8, 16, and 32 profile
experiments. The batch-32 engine preserved grouping at the tested cutoff, but
was slower and used more observed memory than batch 8 in the matched cohort.
See the [DINOv3 benchmark and evidence](docs/benchmarks/open-images/README.md)
for historical timing cohorts, the maximum-capacity organizer pilot, memory
scope, fidelity results, and related research.

## Development

Run the Python syntax check with `python -m compileall -q .` and run
`node --check web/organizer.js` with Node.js 22 or newer. Test the
workflow in ComfyUI using synthetic photos. Preview a folder, apply the
groups, check the move plan and verify that the corresponding upload folder
has been removed.

The [before fixture](tests/example-comfyui-photo-organizer-before) contains
1,000 generated square images with 250 PNG, JPEG, GIF and WebP files each.
Use a copy of that folder when testing Apply.

## License

The code is released under the [MIT License](LICENSE). Model weights and
TensorRT engines are obtained or built separately under their respective
terms.
Group photos by visual similarity in ComfyUI and preview moves before applying them.
