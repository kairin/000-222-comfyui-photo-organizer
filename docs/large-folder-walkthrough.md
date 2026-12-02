# Organizing a folder of 10,602 photos

This screenshot shows a browser uploading temporary copies of a local photo
folder to ComfyUI on a DGX Spark. At the time of capture, **1,797 of 10,602
photos** had uploaded. Once the remaining files transfer, the user can run
Preview.

![ComfyUI canvas during the upload, with DINOv3 selected and 1,797 of 10,602 photos transferred](upload-progress-10602-photos.png)

## What you see in the screenshot

| Where to look | What it shows |
| --- | --- |
| **Choose local folder…** | The user selected a folder on the computer running the browser. The organizer also found photos in its subfolders. |
| **Uploading to the Spark** | The bar counts files transferred. It shows 1,797 uploaded copies and 10,602 photos in the selected folder. |
| **Vision backend** | The graph is set to DINOv3 TensorRT. The faded CLIP loader is bypassed. The backend starts comparing photos when Preview runs. |
| **Review group assignments** and the contact sheet | These outputs are empty while the upload is in progress. Preview fills them with the proposed groups and example thumbnails. |

## What happens next

1. Wait for the upload to finish. The browser keeps the original photos in their folders.
2. Press **Run** with the action set to **Preview**. The current organizer shows how many images it has checked, prepared, or skipped, then shows grouping and contact sheet progress.
3. Review the proposed groups. Change the similarity cutoff and rerun Preview if you want to compare the results.
4. Choose **Apply groups on this computer** when you are ready to move the originals into `By Theme`. After a complete apply, the browser asks the server to remove the temporary copies.

[Open the workflow and setup instructions](../README.md#install).
