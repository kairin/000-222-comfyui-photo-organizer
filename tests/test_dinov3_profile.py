import importlib.util
from contextlib import contextmanager, nullcontext
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch


def load_module():
    pillow = ModuleType("PIL")
    pillow.Image = SimpleNamespace()
    comfy = ModuleType("comfy")
    comfy.model_management = SimpleNamespace()
    folder_paths = ModuleType("folder_paths")
    folder_paths.models_dir = "/models"
    folder_paths.folder_names_and_paths = {"photo_organizer": ([], set())}
    folder_paths.add_model_folder_path = lambda *args: None
    folder_paths.get_filename_list = lambda *args: []
    folder_paths.get_full_path = lambda *args: None
    torch = ModuleType("torch")
    torch.version = SimpleNamespace(cuda=None)
    modules = {
        "PIL": pillow,
        "PIL.Image": pillow.Image,
        "comfy": comfy,
        "comfy.model_management": comfy.model_management,
        "folder_paths": folder_paths,
        "torch": torch,
    }
    with patch.dict(sys.modules, modules):
        spec = importlib.util.spec_from_file_location("dinov3_profile_test", Path(__file__).parents[1] / "dinov3.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


class Engine:
    def __init__(self, input_shape, profile=()):
        self.input_shape = input_shape
        self.profile = profile

    def get_tensor_shape(self, name):
        self.input_request = name
        return self.input_shape

    def get_tensor_profile_shape(self, name, profile_index):
        self.request = name, profile_index
        return self.profile


class TensorRTProfileTests(unittest.TestCase):
    def setUp(self):
        self.dinov3 = load_module()

    def test_installed_spark_runtime_is_used_when_standard_package_is_absent(self):
        runtime = object()
        helper = SimpleNamespace(load_tensorrt=lambda: runtime)
        with patch.dict(sys.modules, {"tensorrt": None, "custom_nodes.spark_tensorrt_vision": helper}):
            self.assertIs(self.dinov3.tensorrt_runtime(), runtime)

    def test_static_batch_one_engine_remains_supported(self):
        engine = Engine((1, 3, 256, 256))
        self.assertEqual(self.dinov3.profile_batch_size(engine), 1)
        self.assertEqual(engine.input_request, "pixel_values")

    def test_dynamic_engine_uses_profile_maximum_for_chunking(self):
        engine = Engine(
            (-1, 3, 256, 256),
            ((1, 3, 256, 256), (8, 3, 256, 256), (8, 3, 256, 256)),
        )
        self.assertEqual(self.dinov3.profile_batch_size(engine), 8)
        self.assertEqual(self.dinov3.profile_batch_sizes(engine), (1, 8, 8))

    def test_chunks_are_ordered_and_keep_a_short_final_batch(self):
        self.assertEqual(list(self.dinov3.batch_ranges(15, 8)), [(0, 8), (8, 15)])
        self.assertEqual(list(self.dinov3.batch_ranges(1, 8)), [(0, 1)])

    def test_rejects_profile_that_cannot_process_a_final_single_photo(self):
        engine = Engine(
            (-1, 3, 256, 256),
            ((2, 3, 256, 256), (4, 3, 256, 256), (4, 3, 256, 256)),
        )
        with self.assertRaisesRegex(RuntimeError, "does not match"):
            self.dinov3.profile_batch_size(engine)

    def test_largest_choice_is_opt_in_and_legacy_loader_migration_is_unchanged(self):
        choices = self.dinov3.DinoTensorRTLoader.INPUT_TYPES()["optional"]["engine"][0]
        self.assertEqual(choices, ["", self.dinov3.LARGEST_ENGINE])
        loader = self.dinov3.DinoTensorRTLoader()
        self.assertIsNone(loader.load(use_default_engine=True, engine="saved.plan")[0].engine)
        self.assertEqual(loader.load(use_default_engine=False)[0].engine, "")
        self.assertEqual(loader.load(engine=self.dinov3.LARGEST_ENGINE)[0].engine, self.dinov3.LARGEST_ENGINE)

    def test_batch_histogram_counts_only_successful_full_and_short_enqueues(self):
        context = Mock()
        context.execute_async_v3.side_effect = [True, False, True, True]
        counts = self.dinov3.Counter()
        def submit(size, histogram):
            image = Mock(shape=(size, 3, 256, 256))
            context.get_tensor_shape.return_value = (size, 4096)
            self.dinov3.enqueue_batch(context, Mock(), image, Mock(), histogram)

        submit(32, counts)
        with self.assertRaisesRegex(RuntimeError, 'could not encode'):
            submit(8, counts)
        submit(1, counts)
        next_run = self.dinov3.Counter()
        submit(16, next_run)
        self.assertEqual(counts, {32: 1, 1: 1})
        self.assertEqual(next_run, {16: 1})

    def test_open_encoder_rejects_an_invalid_maximum_output_shape(self):
        """Exercise the adapter's real context setup, not only profile helpers."""
        with tempfile.TemporaryDirectory() as directory:
            plan = Path(directory) / "engine.plan"
            plan.write_bytes(b"engine")
            context = SimpleNamespace()
            context.set_input_shape = lambda name, shape: True
            context.get_tensor_shape = lambda name: (1, 4096)  # invalid at batch 32
            engine = SimpleNamespace(
                num_io_tensors=2,
                get_tensor_mode=lambda name: "input" if name == "pixel_values" else "output",
                get_tensor_dtype=lambda name: "float32",
                get_tensor_shape=lambda name: (-1, 3, 256, 256),
                get_tensor_profile_shape=lambda name, index: (
                    (1, 3, 256, 256), (32, 3, 256, 256), (32, 3, 256, 256)
                ),
                create_execution_context=lambda: context,
            )
            trt = ModuleType("tensorrt")
            trt.Logger = lambda level: object()
            trt.Logger.WARNING = 1
            trt.TensorIOMode = SimpleNamespace(INPUT="input", OUTPUT="output")
            trt.float32 = "float32"
            trt.Runtime = lambda logger: SimpleNamespace(deserialize_cuda_engine=lambda buffer: engine)
            self.dinov3.folder_paths.get_full_path = lambda *args: str(plan)
            self.dinov3.torch.version.cuda = "13.0"
            self.dinov3.torch.cuda = SimpleNamespace(device=lambda device: nullcontext(), Stream=lambda **kwargs: object())
            self.dinov3.comfy.model_management.get_torch_device = lambda: SimpleNamespace(type="cuda")
            with patch.dict(sys.modules, {"tensorrt": trt}):
                with self.assertRaisesRegex(RuntimeError, "output profile"):
                    with self.dinov3.DinoTensorRT("engine.plan").open_encoder():
                        pass

    def test_largest_resolution_falls_back_from_a_failed_32_probe_to_16(self):
        variants = [
            SimpleNamespace(filename="batch32.plan", capacity=32, file_key=("32",)),
            SimpleNamespace(filename="batch16.plan", capacity=16, file_key=("16",)),
        ]

        @contextmanager
        def fake_open(encoder):
            if encoder.engine == "batch32.plan":
                raise RuntimeError("incompatible profile")
            yield SimpleNamespace(capacity=16, optimum_capacity=16)

        with (
            patch.object(self.dinov3, "iter_variants", return_value=iter(variants)),
            patch.object(self.dinov3.DinoTensorRT, "open_encoder", fake_open),
            patch.object(self.dinov3.DinoTensorRT, "_file_key", lambda encoder: encoder._selection_key),
        ):
            resolved = self.dinov3.DinoTensorRT(self.dinov3.LARGEST_ENGINE).resolve_largest()
        self.assertEqual(resolved.engine, "batch16.plan")
        self.assertEqual(resolved.capacity, 16)

    def test_replaced_pinned_engine_fails_before_runtime_is_loaded(self):
        encoder = self.dinov3.DinoTensorRT("batch16.plan")
        encoder._selection_key = ("original",)
        with (
            patch.object(encoder, "engine_path", return_value=Path("batch16.plan")),
            patch.object(encoder, "_file_key", return_value=("replacement",)),
            patch.object(self.dinov3, "tensorrt_runtime") as runtime,
            self.assertRaisesRegex(RuntimeError, "changed before inference"),
        ):
            with encoder.open_encoder():
                self.fail("A replaced engine was opened")
        runtime.assert_not_called()


if __name__ == "__main__":
    unittest.main()
