from time import monotonic

from comfy_execution.utils import get_executing_context
from server import PromptServer

from .dinov3 import DinoTensorRT, DinoTensorRTLoader
from .organizer import organize_images
from .uploads import resolve_source


class PhotoFolderOrganizer:
    CLIP = "CLIP ViT-H/14"
    DINO = "DINOv3 TensorRT"
    AUTO = "Auto (prefer TensorRT)"
    FOLDER_REQUIRED = "Use Choose local folder… or enter a folder on the ComfyUI server. Then run Preview."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "folder": ("STRING", {"default": "", "tooltip": cls.FOLDER_REQUIRED}),
                "similarity": ("FLOAT", {
                    "default": 0.8, "min": 0.0, "max": 0.98, "step": 0.01,
                    "tooltip": "Lower values make broader groups. Preview again after changing the cutoff or engine.",
                }),
                "action": (["Preview", "Move into theme folders"], {"default": "Preview"}),
            },
            "optional": {
                "clip_vision": ("CLIP_VISION", {"lazy": True}),
                "vision_backend": ([cls.CLIP, cls.DINO, cls.AUTO], {"default": cls.CLIP}),
                "dinov3_vision": ("PHOTO_ORGANIZER_EMBEDDER", {"lazy": True}),
                "use_tensorrt": ("BOOLEAN", {"default": False, "label_on": "TensorRT", "label_off": "CLIP"}),
            },
            "hidden": {"dynprompt": "DYNPROMPT", "unique_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = ("STRING", "IMAGE")
    RETURN_NAMES = ("groups", "contact_sheet")
    FUNCTION = "organize"
    CATEGORY = "image/organize"
    DESCRIPTION = "Group photos with visual embeddings and preview them before moving the originals."

    @classmethod
    def VALIDATE_INPUTS(cls, folder):
        if isinstance(folder, str) and not folder.strip():
            return cls.FOLDER_REQUIRED
        return True

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def check_lazy_status(
        self, clip_vision=None, vision_backend=CLIP, dinov3_vision=None, dynprompt=None, unique_id=None,
        use_tensorrt=None, **kwargs
    ):
        if use_tensorrt is not None:
            vision_backend = self.DINO if use_tensorrt else self.CLIP
        if vision_backend == self.AUTO:
            inputs = dynprompt.get_node(unique_id)["inputs"] if dynprompt is not None else {}
            if dinov3_vision is None and "dinov3_vision" in inputs:
                return ["dinov3_vision"]
            if isinstance(dinov3_vision, DinoTensorRT) and dinov3_vision.is_compatible(dynprompt):
                return []
            return ["clip_vision"] if clip_vision is None and "clip_vision" in inputs else []
        if vision_backend == self.DINO:
            return ["dinov3_vision"] if dinov3_vision is None else []
        return ["clip_vision"] if clip_vision is None else []

    def organize(
        self, folder, similarity, action, clip_vision=None, vision_backend=CLIP, dinov3_vision=None,
        dynprompt=None, unique_id=None, use_tensorrt=None,
    ):
        if not folder or not folder.strip():
            raise ValueError(self.FOLDER_REQUIRED)
        if use_tensorrt is not None:
            vision_backend = self.DINO if use_tensorrt else self.CLIP
        backend = vision_backend
        if backend == self.AUTO:
            compatible = isinstance(dinov3_vision, DinoTensorRT) and dinov3_vision.is_compatible(dynprompt)
            backend = self.DINO if compatible else self.CLIP
        encoder = dinov3_vision if backend == self.DINO else clip_vision
        if encoder is None:
            if vision_backend == self.AUTO:
                raise ValueError("Auto could not open the TensorRT engine. Install a compatible engine or select an installed CLIP Vision model for fallback.")
            raise ValueError(f"Connect a loader for {backend}.")
        root, upload_id = resolve_source(folder)
        engine_selection = dinov3_vision.engine if isinstance(dinov3_vision, DinoTensorRT) else None
        progress = self.preview_progress(folder, unique_id) if action == "Preview" or upload_id else None
        return organize_images(
            root, encoder, similarity, action, upload_id, backend, vision_backend, engine_selection, progress,
        )

    @staticmethod
    def preview_progress(folder, node_id):
        server = PromptServer.instance
        context = get_executing_context()
        client_id = server.client_id
        if context is None or client_id is None or node_id is None:
            return None
        last_stage = None
        last_update = 0.0

        def send(stage, **counts):
            nonlocal last_stage, last_update
            now = monotonic()
            complete = "done" in counts and counts["done"] == counts.get("total")
            if stage == last_stage and now - last_update < 0.3 and not complete:
                return
            last_stage, last_update = stage, now
            server.send_sync("photo_organizer.preview_progress", {
                "prompt_id": context.prompt_id, "node": node_id, "folder": folder, "stage": stage, **counts,
            }, sid=client_id)

        return send


class PhotoOrganizerProgress:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"groups": ("STRING", {"forceInput": True})}}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("groups",)
    FUNCTION = "show"
    CATEGORY = "image/organize"

    def show(self, groups):
        return (groups,)


WEB_DIRECTORY = "./web"
NODE_CLASS_MAPPINGS = {
    "PhotoFolderOrganizer": PhotoFolderOrganizer,
    "PhotoOrganizerDinoLoader": DinoTensorRTLoader,
    "PhotoOrganizerProgress": PhotoOrganizerProgress,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "PhotoFolderOrganizer": "Organize Photos by Visual Similarity",
    "PhotoOrganizerDinoLoader": "Load DINOv3 ViT-7B (TensorRT)",
    "PhotoOrganizerProgress": "Photo Organizer Progress",
}
