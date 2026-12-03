import gc
import importlib.util
from pathlib import Path
import unittest


def load_module():
    spec = importlib.util.spec_from_file_location("run_report_test", Path(__file__).parents[1] / "run_report.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Clock:
    def __init__(self): self.value = 10.0
    def __call__(self):
        self.value += 0.25
        return self.value


class RunReportTests(unittest.TestCase):
    def setUp(self): self.report = load_module()

    def test_keeps_peak_from_matching_process_and_device_only(self):
        readings = iter([None, -1, 1024 * 1024, 8 * 1024 * 1024])
        observation = self.report.RunObservation(("prompt", "node"), reader=lambda pid, uuid: next(readings), clock=Clock())
        observation.start(); observation.sample(); observation.sample(); observation.finish()
        snapshot = observation.snapshot()
        self.assertEqual(snapshot["scope"], "prompt/node")
        self.assertEqual(snapshot["peak_mib"], 8.0)
        self.assertEqual(snapshot["samples"], 2)
        self.assertEqual(snapshot["status"], "observed")

    def test_missing_or_invalid_telemetry_has_no_numeric_zero(self):
        observation = self.report.RunObservation(reader=lambda pid, uuid: None, clock=Clock())
        observation.start().finish()
        snapshot = observation.snapshot()
        self.assertIsNone(snapshot["peak_mib"])
        self.assertEqual(snapshot["status"], "unavailable")
        self.assertEqual(snapshot["samples"], 0)

    def test_nvml_reader_filters_gpu_and_process_and_accepts_zero(self):
        class Process:
            def __init__(self, pid, memory): self.pid, self.usedGpuMemory = pid, memory
        class Nvml:
            def nvmlDeviceGetCount(self): return 2
            def nvmlDeviceGetHandleByIndex(self, index): return index
            def nvmlDeviceGetUUID(self, handle): return ("other", "target")[handle]
            def nvmlDeviceGetComputeRunningProcesses(self, handle):
                return [Process(9, 7)] if handle == 0 else [Process(8, 0), Process(9, 11)]
        self.assertEqual(self.report._nvml_reader(Nvml(), 8, "GPU-target"), 0)
        self.assertIsNone(self.report._nvml_reader(Nvml(), 7, "target"))
        self.assertIsNone(self.report._nvml_reader(Nvml(), 9, None))

    def test_overlapping_scopes_are_independent(self):
        first = self.report.RunObservation(("one", "a"), reader=lambda *_: 2 * 1024**2)
        second = self.report.RunObservation(("two", "a"), reader=lambda *_: 5 * 1024**2)
        first.start()
        second.start()
        second.finish()
        first.sample()
        first.finish()
        self.assertEqual(first.snapshot()["peak_mib"], 2.0)
        self.assertEqual(second.snapshot()["peak_mib"], 5.0)

    def test_zero_byte_reading_is_an_observation_not_unavailable(self):
        observation = self.report.RunObservation(reader=lambda *_: 0).start().finish()
        self.assertEqual(observation.snapshot()["peak_mib"], 0.0)
        self.assertEqual(observation.snapshot()["status"], "observed")

    def test_inactive_lazy_observation_stops_and_calls_cleanup_once(self):
        active, abandoned = [True], []
        observation = self.report.RunObservation(("prompt", "node"), reader=lambda *_: 1024**2,
            is_active=lambda: active[0], on_abandon=lambda: abandoned.append(True))
        observation.start(); active[0] = False
        self.assertFalse(observation.sample())
        self.assertTrue(observation.finished)
        observation.finish()
        self.assertEqual(abandoned, [True])

    def test_abandoned_prompt_is_collectible_and_releases_its_observation(self):
        class Prompt:
            pass
        prompt = Prompt()
        released = []
        observation = self.report.RunObservation(prompt=prompt, reader=lambda *_: 1024,
            interval=60, on_abandon=lambda: released.append(True)).start()
        del prompt
        gc.collect()
        self.assertFalse(observation.sample())
        self.assertTrue(observation.abandoned)
        self.assertEqual(released, [True])
        observation.finish()

    def test_start_and_finish_are_idempotent_and_take_entry_exit_samples(self):
        readings = iter([1024**2, 3 * 1024**2])
        observation = self.report.RunObservation(reader=lambda *_: next(readings))
        self.assertIs(observation.start(), observation); self.assertIs(observation.start(), observation)
        self.assertIs(observation.finish(), observation); self.assertIs(observation.finish(), observation)
        self.assertEqual(observation.snapshot()["samples"], 2)

    def test_report_formats_actual_batches_clip_and_unavailable_memory(self):
        unavailable = self.report.RunObservation(reader=lambda *_: None).start().finish()
        text = self.report.format_report(actual_backend="DINOv3 TensorRT", requested_backend="DINOv3 TensorRT",
            selection="Largest compatible engine", resolved_engine="example.plan",
            counts={"discovered": 33, "accepted": 32, "skipped": 1, "rejected": 1, "submitted": 33},
            batches={32: 1, 1: 1}, observation=unavailable)
        self.assertIn("Run scope: local", text); self.assertIn("Vision backend: DINOv3 TensorRT", text)
        self.assertIn("Calls: 2", text)
        self.assertIn("Batch sizes: 32×1, 1×1", text); self.assertIn("GPU memory: unavailable", text)
        self.assertIn("Rejected vectors: 1", text)
        self.assertIn("Engine selection: Largest compatible engine", text)
        self.assertNotIn("No inference measurement", text)

    def test_empty_and_clip_reports_mark_tensor_rt_and_memory_inapplicable(self):
        text = self.report.format_report(actual_backend="CLIP ViT-H/14", counts={"submitted": 0})
        self.assertIn("TensorRT capacity: not applicable", text)
        self.assertIn("Calls: not applicable", text)
        self.assertIn("GPU memory: No inference measurement", text)

    def test_observed_memory_names_its_process_resident_scope(self):
        observation = self.report.RunObservation(reader=lambda *_: 2 * 1024**2).start().finish()
        text = self.report.format_report(actual_backend="DINOv3 TensorRT", counts={"submitted": 1}, observation=observation)
        self.assertIn("sampled process GPU memory: 2.0 MiB", text)
        self.assertIn("process-resident allocations", text)


if __name__ == "__main__": unittest.main()
