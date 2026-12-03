"""Image preprocessing shared by the TensorRT benchmark scripts."""

import numpy as np
from PIL import Image, ImageOps


INPUT_SIZE = 256


def preprocess(path):
    """Apply the DINOv3 resize and center-crop preprocessing to one image."""
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    short = min(image.size)
    image = image.resize(
        (image.width * INPUT_SIZE // short, image.height * INPUT_SIZE // short),
        Image.Resampling.BICUBIC,
    )
    left = round((image.width - INPUT_SIZE) / 2)
    top = round((image.height - INPUT_SIZE) / 2)
    return np.asarray(image.crop((left, top, left + INPUT_SIZE, top + INPUT_SIZE)))
