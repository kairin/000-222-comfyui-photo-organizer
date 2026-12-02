from contextlib import contextmanager
import mmap
from pathlib import Path
from types import SimpleNamespace
from weakref import ref

from PIL import Image
import torch

import comfy.model_management
import folder_paths


ENGINE_FOLDER = "photo_organizer"
DEFAULT_ENGINE = "dinov3_vit7b16.plan"
ENGINE_EXTENSIONS = {".plan", ".engine"}
INPUT_SIZE = 256
INPUT_SHAPE = (1, 3, INPUT_SIZE, INPUT_SIZE)
OUTPUT_SHAPE = (1, 4096)

folder_paths.add_model_folder_path(ENGINE_FOLDER, str(Path(folder_paths.models_dir) / ENGINE_FOLDER))
folder_paths.folder_names_and_paths[ENGINE_FOLDER][1].update(ENGINE_EXTENSIONS)


class DinoTensorRT:
    image_size = INPUT_SIZE

    def __init__(self, engine=None):
        self.engine = engine
        self._compatible_plan = None
        self._failed_prompt = None

    @property
    def engine_filename(self):
        return self.engine or DEFAULT_ENGINE

    @staticmethod
    def prepare_image(image):
        width, height = image.size
        short = min(width, height)
        width, height = width * INPUT_SIZE // short, height * INPUT_SIZE // short
        image = image.resize((width, height), Image.Resampling.BICUBIC)
        left, top = round((width - INPUT_SIZE) / 2), round((height - INPUT_SIZE) / 2)
        return image.crop((left, top, left + INPUT_SIZE, top + INPUT_SIZE))

    def engine_path(self):
        if self.engine is None:
            plan = Path(folder_paths.models_dir) / ENGINE_FOLDER / self.engine_filename
            if not plan.is_file():
                raise RuntimeError(f"Install the default DINOv3 engine at {plan}, or select an installed engine.")
            return plan
        if not self.engine:
            raise RuntimeError("Select an installed DINOv3 TensorRT engine.")
        path = folder_paths.get_full_path(ENGINE_FOLDER, self.engine)
        if not path or Path(path).suffix.lower() not in ENGINE_EXTENSIONS:
            raise RuntimeError(f"Install {self.engine} in a ComfyUI {ENGINE_FOLDER} model folder.")
        return Path(path)

    def is_compatible(self, dynprompt=None):
        if dynprompt is not None and self._failed_prompt is not None and self._failed_prompt() is dynprompt:
            return False
        try:
            plan = self.engine_path()
            info = plan.stat()
            key = (plan, info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)
            if key != self._compatible_plan:
                with self.open_encoder():
                    self._compatible_plan = key
            return True
        except (AttributeError, OSError, RuntimeError, ValueError):
            self._compatible_plan = None
            self._failed_prompt = ref(dynprompt) if dynprompt is not None else None
            return False

    @contextmanager
    def open_encoder(self):
        plan = self.engine_path()
        device = comfy.model_management.get_torch_device()
        if device.type != "cuda" or torch.version.cuda is None:
            raise RuntimeError("DINOv3 TensorRT requires an NVIDIA GPU and a CUDA-enabled PyTorch installation.")
        try:
            import tensorrt as trt
        except ImportError as error:
            raise RuntimeError("Install TensorRT for your CUDA version in the ComfyUI Python environment.") from error
        logger = trt.Logger(trt.Logger.WARNING)
        with torch.cuda.device(device):
            runtime = trt.Runtime(logger)
            with plan.open("rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as buffer:
                engine = runtime.deserialize_cuda_engine(buffer)
            if engine is None:
                raise RuntimeError("TensorRT could not read the DINOv3 engine. Rebuild it for this GPU and TensorRT version.")
            context = engine.create_execution_context()
            if context is None:
                raise RuntimeError("TensorRT could not create a DINOv3 execution context.")
            if (
                engine.num_io_tensors != 2
                or engine.get_tensor_mode("pixel_values") != trt.TensorIOMode.INPUT
                or engine.get_tensor_mode("embedding") != trt.TensorIOMode.OUTPUT
                or engine.get_tensor_dtype("pixel_values") != trt.float32
                or engine.get_tensor_dtype("embedding") != trt.float32
                or not context.set_input_shape("pixel_values", INPUT_SHAPE)
                or tuple(context.get_tensor_shape("embedding")) != OUTPUT_SHAPE
            ):
                raise RuntimeError("The TensorRT engine does not match the DINOv3 image embedding export.")

            stream = torch.cuda.Stream(device=device)

            @torch.inference_mode()
            def encode_image(pixels, crop=False):
                try:
                    with torch.cuda.stream(stream):
                        images = pixels.to(device).permute(0, 3, 1, 2).contiguous()
                        mean = images.new_tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
                        std = images.new_tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
                        images.sub_(mean).div_(std)
                        embeddings = torch.empty((len(images), OUTPUT_SHAPE[1]), dtype=torch.float32, device=device)
                        for image, embedding in zip(images, embeddings, strict=True):
                            comfy.model_management.throw_exception_if_processing_interrupted()
                            if not (
                                context.set_tensor_address("pixel_values", image.data_ptr())
                                and context.set_tensor_address("embedding", embedding.data_ptr())
                                and context.execute_async_v3(stream.cuda_stream)
                            ):
                                raise RuntimeError("TensorRT could not encode a DINOv3 image.")
                finally:
                    stream.synchronize()
                return SimpleNamespace(image_embeds=embeddings)

            yield SimpleNamespace(
                image_size=self.image_size, prepare_image=self.prepare_image, encode_image=encode_image
            )


class DinoTensorRTLoader:
    @classmethod
    def INPUT_TYPES(cls):
        engines = folder_paths.get_filename_list(ENGINE_FOLDER)
        if DEFAULT_ENGINE in engines:
            engines = [DEFAULT_ENGINE, *[engine for engine in engines if engine != DEFAULT_ENGINE]]
        return {"required": {}, "optional": {
            "use_default_engine": ("BOOLEAN", {
                "default": True,
                "label_on": "default",
                "label_off": "select",
                "tooltip": f"Use {DEFAULT_ENGINE} from models/{ENGINE_FOLDER}/.",
            }),
            "engine": (engines or [DEFAULT_ENGINE], {
                "tooltip": "Select an engine installed on the ComfyUI host when the default is off.",
            }),
        }}

    RETURN_TYPES = ("PHOTO_ORGANIZER_EMBEDDER",)
    RETURN_NAMES = ("image_encoder",)
    FUNCTION = "load"
    CATEGORY = "image/organize"
    DESCRIPTION = "Load a DINOv3 ViT-7B embedding engine built for this NVIDIA GPU."

    @classmethod
    def VALIDATE_INPUTS(cls, engine=None):
        # Resolve the saved selection at runtime so Auto can handle a missing engine.
        return True

    def load(self, use_default_engine=True, engine=None):
        return (DinoTensorRT(None if use_default_engine else (engine or "")),)
