import importlib.util
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch


BUILDER = Path(__file__).parents[1] / "tools" / "build_dinov3_engine.py"
FLOAT32 = object()


class FakeProfile:
    def __init__(self):
        self.shape = None

    def set_shape(self, name, minimum, preferred, maximum):
        self.shape = name, minimum, preferred, maximum
        return None


class FakeConfig:
    def __init__(self, profile):
        self.profile = profile
        self.builder_optimization_level = None

    def set_memory_pool_limit(self, *_):
        pass

    def add_optimization_profile(self, profile):
        return 0 if profile is self.profile else -1


class FakeBuilder:
    def __init__(self, profile):
        self.profile = profile
        self.config = FakeConfig(profile)

    def create_network(self, *_):
        return SimpleNamespace(
            num_inputs=1,
            num_outputs=1,
            get_input=lambda _: SimpleNamespace(name="pixel_values", shape=(-1, 3, 256, 256), dtype=FLOAT32),
            get_output=lambda _: SimpleNamespace(name="embedding", shape=(-1, 4096), dtype=FLOAT32),
        )

    def create_builder_config(self):
        return self.config

    def create_optimization_profile(self):
        return self.profile

    def build_serialized_network(self, *_):
        return b"engine"


class FakeParser:
    def __init__(self, *_):
        self.num_errors = 0

    def parse_from_file(self, *_):
        return True


def load_builder(profile):
    tensorrt = ModuleType("tensorrt")
    tensorrt.__version__ = "test"
    tensorrt.float32 = FLOAT32
    tensorrt.Logger = lambda *_: SimpleNamespace()
    tensorrt.Logger.WARNING = 1
    tensorrt.Builder = lambda *_: FakeBuilder(profile)
    tensorrt.OnnxParser = FakeParser
    tensorrt.NetworkDefinitionCreationFlag = SimpleNamespace(STRONGLY_TYPED=0)
    tensorrt.MemoryPoolType = SimpleNamespace(WORKSPACE=0)
    sys.modules["tensorrt"] = tensorrt
    spec = importlib.util.spec_from_file_location("build_dinov3_engine_test", BUILDER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class BuildDinoV3EngineTests(unittest.TestCase):
    def setUp(self):
        modules = patch.dict(sys.modules)
        modules.start()
        self.addCleanup(modules.stop)
        self.directory = tempfile.TemporaryDirectory()
        self.onnx = Path(self.directory.name) / "dinov3_vit7b16.onnx"
        self.onnx.touch()
        self.onnx.with_suffix(".onnx.data").touch()
        self.destination = Path(self.directory.name) / "engine.plan"

    def tearDown(self):
        self.directory.cleanup()

    def run_main(self, module, *args):
        with patch.object(sys, "argv", [str(BUILDER), str(self.onnx), str(self.destination), *args]), patch(
            "shutil.disk_usage", return_value=SimpleNamespace(free=1)
        ):
            module.main()

    def test_default_builds_static_batch_one_profile(self):
        profile = FakeProfile()
        self.run_main(load_builder(profile))
        self.assertEqual(profile.shape, ("pixel_values", (1, 3, 256, 256), (1, 3, 256, 256), (1, 3, 256, 256)))

    def test_batch_four_profile_has_a_one_to_four_range(self):
        profile = FakeProfile()
        self.run_main(load_builder(profile), "--max-batch-size", "4")
        self.assertEqual(profile.shape, ("pixel_values", (1, 3, 256, 256), (4, 3, 256, 256), (4, 3, 256, 256)))

    def test_batch_eight_profile_has_a_one_to_eight_range(self):
        profile = FakeProfile()
        self.run_main(load_builder(profile), "--max-batch-size", "8")
        self.assertEqual(profile.shape, ("pixel_values", (1, 3, 256, 256), (8, 3, 256, 256), (8, 3, 256, 256)))

    def test_rejects_an_unsupported_batch_size(self):
        with self.assertRaises(SystemExit) as error:
            self.run_main(load_builder(FakeProfile()), "--max-batch-size", "2")
        self.assertEqual(error.exception.code, 2)

    def test_does_not_clobber_an_existing_destination(self):
        self.destination.write_bytes(b"existing")
        with self.assertRaises(SystemExit) as error:
            self.run_main(load_builder(FakeProfile()))
        self.assertEqual(error.exception.code, 2)
        self.assertEqual(self.destination.read_bytes(), b"existing")


if __name__ == "__main__":
    unittest.main()
