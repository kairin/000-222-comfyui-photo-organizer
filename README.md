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

The current workflow shows upload progress in a separate node. In this
capture, 2,222 of 7,486 photos have uploaded.

![Photo Organizer uploading 2,222 of 7,486 photos with TensorRT selected](docs/preview-complete-4060-photos.png)

<details>
<summary>Real-world upload of 10,602 photos</summary>

This capture shows 1,797 of 10,602 photos uploaded to a DGX Spark while
the browser was still transferring the folder.

![ComfyUI canvas showing the local folder upload at 1,797 of 10,602 photos](docs/upload-progress-10602-photos.png)

[Read the walkthrough for this screenshot](docs/large-folder-walkthrough.md).

</details>

The cutoff score compares a photo with the group's average visual profile at
the time it was processed. A photo that starts a group can gain members later.

<details>
<summary>Preview and Apply with 24 demo photos</summary>

**Preview** prepared 24 photos. The contact sheet shows examples from the
resulting groups.

![Completed Preview showing 24 photos prepared with DINOv3 TensorRT](docs/preview-progress-4060-photos.png)

**Apply** moved all 24 photos into `By Theme` and cleared the temporary
server upload.

![Completed Apply showing 24 photos moved and the server copies removed](docs/apply-progress-4060-photos.png)

</details>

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

Build and run the engine on the target NVIDIA system. Open the
[TensorRT workflow](workflows/Organize%20Photos%20%28DINOv3%20TensorRT%29.json),
and use the **engine** dropdown in **Load DINOv3 ViT-7B (TensorRT)**. If
`ComfyUI/models/photo_organizer/dinov3_vit7b16.plan` exists, it appears first
and is selected by default. Choose another entry to use a different engine.
When the workflow opens, it checks the selected
engine file. If the file exists and is nonempty, the organizer selects
**DINOv3 TensorRT** and bypasses CLIP. Otherwise it selects **CLIP ViT-H/14**
and bypasses DINOv3. Use the organizer's **use_tensorrt** toggle to switch
between TensorRT and CLIP. The engine is checked for GPU and TensorRT compatibility
when the workflow runs.

The loader lists `.plan` and `.engine` files under
`ComfyUI/models/photo_organizer/`, including its subfolders. To use another
folder on the computer running ComfyUI, add it to `extra_model_paths.yaml`
and restart ComfyUI. For example, use an absolute path such as
`/path/to/engines`.

```yaml
organizer_engines:
  photo_organizer: /path/to/engines
```

### 3. What to expect

- **A second way to group photos.** DINOv3 summarizes each photo's visual
  features in a 4,096-number embedding. The organizer compares those
  embeddings to group similar images.
  Compare both backends on the same folder. The useful similarity threshold can
  differ between CLIP and DINOv3.
- **GPU inference with a reusable engine.** The engine runs DINOv3 on the NVIDIA
  GPU and can reduce inference time compared with running the same model on
  the CPU. Total run time also depends on the GPU, image decoding, and folder
  size.
- **One encoder per run.** Select **DINOv3 TensorRT** or **CLIP ViT-H/14** to
  choose the backend. The workflow bypasses the other loader.

![DINOv3 TensorRT selected, with the CLIP loader bypassed and a contact sheet of grouped synthetic images](docs/dinov3-tensorrt.png)

See the [DINOv3 benchmark and evidence](docs/benchmarks/open-images/README.md)
for FP32 fidelity checks, DGX Spark timings, and side-by-side results on
96 and 10,000 Open Images photos. The similarity control accepts values from
0.00 to 0.98. In the 10,000-image benchmark, the cutoff selected for Meta CLS
was 0.13 when lower values were allowed. ComicBox's patch-mean export used
0.80. Use these as reference points for Preview on your own photos.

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
