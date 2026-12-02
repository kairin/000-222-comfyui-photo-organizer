from .dinov3 import DinoTensorRTLoader
from .organizer import organize_images
from .uploads import resolve_source


class PhotoFolderOrganizer:
    CLIP = "CLIP ViT-H/14"
    DINO = "DINOv3 TensorRT"
    FOLDER_REQUIRED = "Use Choose local folder… or enter a folder on the ComfyUI server. Then run Preview."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "folder": ("STRING", {"default": "", "tooltip": cls.FOLDER_REQUIRED}),
                "similarity": ("FLOAT", {"default": 0.8, "min": 0.5, "max": 0.98, "step": 0.01}),
                "action": (["Preview", "Move into theme folders"], {"default": "Preview"}),
            },
            "optional": {
                "clip_vision": ("CLIP_VISION", {"lazy": True}),
                "vision_backend": ([cls.CLIP, cls.DINO], {"default": cls.CLIP}),
                "dinov3_vision": ("PHOTO_ORGANIZER_EMBEDDER", {"lazy": True}),
            },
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

    def check_lazy_status(self, clip_vision=None, vision_backend=CLIP, dinov3_vision=None, **kwargs):
        if vision_backend == self.DINO:
            return ["dinov3_vision"] if dinov3_vision is None else []
        return ["clip_vision"] if clip_vision is None else []

    def organize(self, folder, similarity, action, clip_vision=None, vision_backend=CLIP, dinov3_vision=None):
        if not folder or not folder.strip():
            raise ValueError(self.FOLDER_REQUIRED)
        encoder = dinov3_vision if vision_backend == self.DINO else clip_vision
        if encoder is None:
            raise ValueError(f"Connect a loader for {vision_backend}.")
        root, upload_id = resolve_source(folder)
        return organize_images(root, encoder, similarity, action, upload_id, vision_backend)


WEB_DIRECTORY = "./web"
NODE_CLASS_MAPPINGS = {
    "PhotoFolderOrganizer": PhotoFolderOrganizer,
    "PhotoOrganizerDinoLoader": DinoTensorRTLoader,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "PhotoFolderOrganizer": "Organize Photos by Visual Similarity",
    "PhotoOrganizerDinoLoader": "Load DINOv3 ViT-7B (TensorRT)",
}
