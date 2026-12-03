import importlib.util
from itertools import count as clock_ticks
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import run_report

DEPENDENCIES_AVAILABLE = all(
    importlib.util.find_spec(name) is not None for name in ("PIL", "numpy", "torch")
)
if DEPENDENCIES_AVAILABLE:
    # Keep extension modules in sys.modules while each isolated organizer
    # import temporarily replaces its ComfyUI dependencies.
    import numpy
    import torch
    from PIL import Image

    Image.init()

ROOT = Path(__file__).parents[1]


def load_organizer():
    comfy = ModuleType("comfy")
    comfy.model_management = SimpleNamespace(
        throw_exception_if_processing_interrupted=lambda: None
    )
    comfy.utils = SimpleNamespace(
        ProgressBar=lambda total: SimpleNamespace(
            update_absolute=lambda *args: None,
            update=lambda *args: None,
        )
    )
    package = ModuleType("organizer_batch_test")
    package.__path__ = [str(ROOT)]
    uploads = ModuleType("organizer_batch_test.uploads")
    uploads.UPLOADS = ".uploads"
    modules = {
        "comfy": comfy,
        "comfy.model_management": comfy.model_management,
        "comfy.utils": comfy.utils,
        "organizer_batch_test": package,
        "organizer_batch_test.uploads": uploads,
        "organizer_batch_test.run_report": run_report,
    }
    with patch.dict(sys.modules, modules):
        spec = importlib.util.spec_from_file_location(
            "organizer_batch_test.organizer", ROOT / "organizer.py"
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    return module


class RecordingEncoder:
    image_size = 4
    fill_capacity = 32
    engine = "pinned-batch32.plan"

    def __init__(self):
        self.calls = []
        self.batch_counts = {}

    def prepare_image(self, image):
        return image.resize((4, 4))

    def encode_image(self, pixels, crop=False):
        count = len(pixels)
        self.calls.append(count)
        self.batch_counts[count] = self.batch_counts.get(count, 0) + 1
        # Uniform red/green channels carry the source ID through normalization.
        values = torch.cat((pixels[:, 0, 0, :2], torch.ones((count, 1))), dim=1)
        return SimpleNamespace(image_embeds=values)


class LegacyEncoder(RecordingEncoder):
    fill_capacity = None


class RejectingEncoder(RecordingEncoder):
    def encode_image(self, pixels, crop=False):
        result = super().encode_image(pixels, crop)
        result.image_embeds[0] = 0
        return result


@unittest.skipUnless(
    DEPENDENCIES_AVAILABLE, "Organizer batch tests require ComfyUI dependencies"
)
class OrganizerBatchTests(unittest.TestCase):
    def setUp(self):
        self.organizer = load_organizer()
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)

    def tearDown(self):
        self.directory.cleanup()

    def make_images(self, count):
        from PIL import Image

        paths = []
        for index in range(count):
            path = self.root / f"photo-{index:05}.png"
            Image.new("RGB", (6, 5), (index % 255, 10, 20)).save(path)
            paths.append(path)
        return paths

    def test_maximum_mode_fills_full_windows_then_one_tail_in_path_order(self):
        paths = self.make_images(33)
        encoder = RecordingEncoder()
        encoded, errors = self.organizer.encode_images(paths, self.root, encoder)
        self.assertEqual(encoder.calls, [32, 1])
        self.assertEqual([item[0] for item in encoded], paths)
        self.assertEqual(errors, [])

    def test_large_input_call_counts_and_row_mapping(self):
        for count, expected in ((1_003, [32] * 31 + [11]), (10_000, [32] * 312 + [16])):
            with self.subTest(count=count):
                folder = self.root / str(count)
                folder.mkdir()
                paths = []
                from PIL import Image

                for index in range(count):
                    path = folder / f"photo-{index:05}.png"
                    Image.new("RGB", (1, 1), (index % 256, index // 256, 0)).save(path)
                    paths.append(path)
                encoder = RecordingEncoder()
                encoded, errors = self.organizer.encode_images(paths, folder, encoder)
                self.assertEqual(encoder.calls, expected)
                self.assertEqual([item[0] for item in encoded], paths)
                self.assertEqual(
                    [round(float(v[0] / v[2]) * 255) + 256 * round(float(v[1] / v[2]) * 255)
                     for _, _, v in encoded], list(range(count)),
                )
                self.assertEqual(errors, [])

    def test_legacy_encoder_keeps_eight_photo_boundaries(self):
        paths = self.make_images(33)
        encoder = LegacyEncoder()
        self.organizer.encode_images(paths, self.root, encoder)
        self.assertEqual(encoder.calls, [8, 8, 8, 8, 1])

    def test_empty_and_short_windows_have_exact_call_sequences(self):
        for count, expected in ((0, []), (1, [1]), (31, [31]), (32, [32])):
            with self.subTest(count=count):
                folder = self.root / str(count)
                folder.mkdir()
                paths = []
                from PIL import Image

                for index in range(count):
                    path = folder / f"{index}.png"
                    Image.new("RGB", (4, 4)).save(path)
                    paths.append(path)
                encoder = RecordingEncoder()
                self.organizer.encode_images(paths, folder, encoder)
                self.assertEqual(encoder.calls, expected)

    def test_unreadable_path_advances_progress_and_does_not_shift_rows(self):
        paths = self.make_images(33)
        paths[31].write_bytes(b"not an image")
        updates = []
        encoder = RecordingEncoder()
        encoded, errors = self.organizer.encode_images(
            paths,
            self.root,
            encoder,
            lambda stage, **counts: updates.append((stage, counts)),
        )
        self.assertEqual(encoder.calls, [32])
        self.assertEqual([item[0] for item in encoded], paths[:31] + paths[32:])
        self.assertEqual(len(errors), 1)
        self.assertEqual(updates[-1][1]["done"], 33)

    def test_consecutive_corrupt_paths_fill_the_next_maximum_window(self):
        paths = self.make_images(34)
        paths[15].write_bytes(b"not an image")
        paths[16].write_bytes(b"not an image")
        encoder = RecordingEncoder()
        encoded, errors = self.organizer.encode_images(paths, self.root, encoder)
        self.assertEqual(encoder.calls, [32])
        self.assertEqual([item[0] for item in encoded], paths[:15] + paths[17:])
        self.assertEqual(len(errors), 2)

    def test_rejected_vector_has_its_own_numeric_count(self):
        paths = self.make_images(2)
        encoded, errors, counts = self.organizer.encode_images(
            paths,
            self.root,
            RejectingEncoder(),
            return_counts=True,
        )
        self.assertEqual([item[0] for item in encoded], paths[1:])
        self.assertEqual(len(errors), 1)
        self.assertEqual(counts, {"read_errors": 0, "rejected": 1, "submitted": 2})

    def test_plan_disambiguates_duplicate_basenames(self):
        first = self.root / "first" / "same.png"
        second = self.root / "second" / "same.png"
        first.parent.mkdir()
        second.parent.mkdir()
        first.write_bytes(b"first")
        second.write_bytes(b"second")
        encoded = [
            (first, self.organizer.signature(first), None),
            (second, self.organizer.signature(second), None),
        ]
        plan = self.organizer.plan_groups(Path("run"), [("Theme 01", [0, 1])], encoded)
        self.assertEqual(
            [target.name for _, target, _ in plan], ["same.png", "same (2).png"]
        )

    def test_changed_source_is_not_moved(self):
        path = self.make_images(1)[0]
        encoded = [(path, self.organizer.signature(path), None)]
        path.write_bytes(b"changed")
        destination = self.root / self.organizer.DESTINATION
        _run, moved, errors = self.organizer.move_groups(
            self.root,
            destination,
            [("Unmatched", [0])],
            encoded,
        )
        self.assertEqual(moved, 0)
        self.assertEqual(len(errors), 1)
        self.assertTrue(path.exists())

    def test_cancellation_before_full_window_makes_no_encoder_call(self):
        paths = self.make_images(4)
        encoder = RecordingEncoder()
        calls = 0

        def interrupted():
            nonlocal calls
            calls += 1
            if calls == 3:
                raise RuntimeError("cancelled")

        with (
            patch.object(
                self.organizer.comfy.model_management,
                "throw_exception_if_processing_interrupted",
                interrupted,
            ),
            self.assertRaisesRegex(RuntimeError, "cancelled"),
        ):
            self.organizer.encode_images(paths, self.root, encoder)
        self.assertEqual(encoder.calls, [])

    def test_cancellation_between_calls_does_not_submit_the_tail(self):
        paths = self.make_images(33)
        encoder = RecordingEncoder()
        checks = 0

        def interrupted():
            nonlocal checks
            checks += 1
            if checks == 34:  # 32 reads + first submit + first tail read
                raise RuntimeError("cancelled")

        with (
            patch.object(
                self.organizer.comfy.model_management,
                "throw_exception_if_processing_interrupted",
                interrupted,
            ),
            self.assertRaisesRegex(RuntimeError, "cancelled"),
        ):
            self.organizer.encode_images(paths, self.root, encoder)
        self.assertEqual(encoder.calls, [32])

    def test_missing_telemetry_preserves_preview_and_move_plan(self):
        self.make_images(5)
        def missing(*_):
            raise OSError("telemetry unavailable")

        def run(reader):
            return self.organizer.organize_images(
                self.root, RecordingEncoder(), 0.8, "Preview", local_upload="upload-id",
                vision_backend="DINOv3 TensorRT", requested_engine="Largest compatible engine",
                observation=run_report.RunObservation(reader=reader, gpu_uuid="test-device"),
            )

        observed, unavailable = run(lambda *_: 11 * 1024**2), run(missing)
        self.assertEqual(observed["ui"], unavailable["ui"])
        numpy.testing.assert_array_equal(observed["result"][1].numpy(), unavailable["result"][1].numpy())
        self.assertIn("11.0 MiB", observed["result"][0])
        self.assertIn("GPU memory: unavailable", unavailable["result"][0])
        self.assertIn("Accepted photos: 5", unavailable["result"][0])

    def test_upload_envelope_retains_requested_and_resolved_engine(self):
        self.make_images(1)
        result = self.organizer.organize_images(
            self.root,
            RecordingEncoder(),
            0.8,
            "Preview",
            local_upload="upload-id",
            vision_backend="DINOv3 TensorRT",
            requested_engine="Largest compatible engine",
        )
        plan = result["ui"]["photo_organizer_plan"][0]
        self.assertEqual(plan["vision_engine"], "Largest compatible engine")
        self.assertEqual(plan["resolved_vision_engine"], "pinned-batch32.plan")

    def test_batch_sixteen_tail_preserves_all_rows_after_failed_probe(self):
        from contextlib import contextmanager

        from test_dinov3_profile import load_module

        paths = self.make_images(33)
        adapter = load_module()
        encoder = RecordingEncoder()
        encoder.fill_capacity = encoder.capacity = encoder.optimum_capacity = 16
        candidates = [
            SimpleNamespace(filename="batch32.plan", capacity=32, file_key=("32",)),
            SimpleNamespace(filename="batch16.plan", capacity=16, file_key=("16",)),
        ]
        opens = []
        timings = self.organizer.StepTimings(clock=clock_ticks().__next__)

        @contextmanager
        def open_encoder(selected):
            opens.append(selected.engine)
            if selected.engine == "batch32.plan":
                raise RuntimeError("incompatible profile")
            yield encoder

        with (
            patch.object(adapter, "iter_variants", return_value=iter(candidates)),
            patch.object(adapter.DinoTensorRT, "open_encoder", open_encoder),
            patch.object(adapter.DinoTensorRT, "_file_key", lambda selected: selected._selection_key),
        ):
            resolved = adapter.DinoTensorRT(adapter.LARGEST_ENGINE).resolve_largest()
            with resolved.open_encoder() as session:
                encoded, errors = self.organizer.encode_images(paths, self.root, session, timings=timings)

        self.assertEqual(opens, ["batch32.plan", "batch16.plan", "batch16.plan"])
        self.assertEqual(errors, [])
        self.assertEqual(encoder.calls, [16, 16, 1])
        self.assertEqual(timings.elapsed, {"preparing": 33, "encoding": 3})
        self.assertEqual([r[0] for r in encoded], paths)
        for index, (_, _, vector) in enumerate(encoded):
            self.assertAlmostEqual(vector[0] / vector[2], index / 255, places=6)

    def test_step_durations_accumulate_and_survive_interruption(self):
        timings = self.organizer.StepTimings(clock=iter([0, 2, 3, 7, 8, 11]).__next__)
        for _ in range(2):
            with timings.measure("encoding"):
                pass
        with self.assertRaisesRegex(RuntimeError, "cancelled"):
            with timings.measure("grouping"):
                raise RuntimeError("cancelled")
        self.assertEqual(timings.elapsed, {"encoding": 6, "grouping": 3})
        self.assertIn("Measured server total: 9.00 s", timings.summary())
        self.assertEqual(self.organizer.StepTimings().elapsed, {})

    def test_empty_explicit_engine_reports_capacity_without_inference(self):
        from contextlib import contextmanager

        @contextmanager
        def open_encoder():
            yield SimpleNamespace(capacity=8)

        encoder = SimpleNamespace(engine="batch8.plan", open_encoder=open_encoder)
        result, _ = self.organizer.organize_images(
            self.root, encoder, 0.13, "Preview", vision_backend="DINOv3 TensorRT",
            requested_backend="DINOv3 TensorRT",
        )
        self.assertIn("Capacity: 8", result)
        self.assertIn("Calls: 0", result)
        self.assertIn("GPU memory: No inference measurement", result)


if __name__ == "__main__":
    unittest.main()
