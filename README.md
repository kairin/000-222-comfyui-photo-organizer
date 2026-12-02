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

Open ComfyUI in Chrome or Edge using localhost or a trusted HTTPS address.
**Choose local folder…** finds images in the folder and its subfolders and
uploads temporary copies. Wait for **Upload complete**, then press **Run**
with the action set to **Preview**.

![File counts and instructions shown during upload](docs/upload-progress.png)

Review the contact sheet and group list. A higher similarity threshold
generally gives tighter groups. **Unmatched** contains photos that did not
join a group.

**Apply groups on this computer** asks for confirmation before moving the
originals. It writes into a dated folder under `By Theme/` and keeps a
`move-plan.json` there. The browser verifies each destination copy before
removing its source. After a complete apply, it removes the temporary server
upload. A failed move keeps that upload available. Use a fresh folder
selection for each new run.

The browser keeps write access and the cleanup token in the current tab.
Refresh or reopen the page and select the folder again to restore that
access. Abandoned uploads are stored in
`ComfyUI/input/photo-organizer-uploads/` and can be removed by the server
administrator after confirming that no jobs use them. Run this workflow on
a ComfyUI instance you trust because the server receives copies of the photos.

### Photos on the server

Enter a path relative to the ComfyUI input directory or an absolute path
inside an allowed root. To allow additional roots, set
`PHOTO_ORGANIZER_ROOTS` in the server environment before starting ComfyUI.
Separate roots with the platform's path separator, a colon on Linux and a
semicolon on Windows. Server folders start in **Preview** mode. Select
**Move into theme folders** and run again to organize them on the server.

The scan skips hidden files, symbolic links and the selected folder's
existing `By Theme` output. Move plans cover image files. Sidecar files
remain in their original locations.

## Optional DINOv3 TensorRT

Use an NVIDIA GPU with CUDA-enabled PyTorch and
[a compatible TensorRT Python installation](https://docs.nvidia.com/deeplearning/tensorrt/latest/installing-tensorrt/installing.html)
in the ComfyUI environment. The TensorRT model uses roughly 13 GB for weights
in addition to runtime and build overhead. Keep the
[DINOv3 ViT-7B/16 ONNX graph and external weights](https://huggingface.co/comicbox/dinov3-vit7b16-onnx)
in the same directory. Review their separate model license before use.

Create `ComfyUI/models/photo_organizer/`, then run the builder using
ComfyUI's Python. Supply the paths for your installation:

```text
python tools/build_dinov3_engine.py /path/to/dinov3_vit7b16.onnx /path/to/ComfyUI/models/photo_organizer/dinov3_vit7b16.plan
```

Build the engine for the GPU and TensorRT version you will run on. Use
engines you built yourself from a trusted export.
Open the [TensorRT workflow](workflows/Organize%20Photos%20%28DINOv3%20TensorRT%29.json)
to switch between DINOv3 and CLIP. The organizer bypasses the unused loader.

![DINOv3 TensorRT selected, with the CLIP loader bypassed and a contact sheet of grouped synthetic images](docs/dinov3-tensorrt.png)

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
