import hashlib
from pathlib import Path
import tempfile
import unittest

from engine_inventory import approved_variants, discover_variants, has_potential_variant


def record(contents, capacity):
    return (len(contents), hashlib.sha256(contents).hexdigest(), capacity)


class EngineInventoryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.good32 = b"approved batch 32"
        self.good16 = b"approved batch 16"
        self.records = approved_variants((record(self.good32, 32), record(self.good16, 16)))

    def tearDown(self):
        self.temp.cleanup()

    def write(self, name, contents):
        path = self.root / name
        path.write_bytes(contents)
        return path

    def test_renamed_approved_copy_is_a_candidate(self):
        path = self.write("not-the-usual-name.engine", self.good32)
        variants = discover_variants([("not-the-usual-name.engine", path)], self.records)
        self.assertEqual([(item.filename, item.capacity) for item in variants], [("not-the-usual-name.engine", 32)])

    def test_aliases_are_deduplicated_by_stable_file_identity(self):
        path = self.write("batch32.plan", self.good32)
        alias = self.root / "alias.engine"
        alias.symlink_to(path)
        variants = discover_variants([("batch32.plan", path), ("alias.engine", alias)], self.records)
        self.assertEqual(len(variants), 1)

    def test_wrong_model_with_matching_filename_is_rejected(self):
        path = self.write("dinov3_vit7b16_batch32.plan", b"other model")
        self.assertEqual(discover_variants([(path.name, path)], self.records), [])

    def test_replacement_at_the_same_path_refreshes_identity(self):
        path = self.write("engine.plan", self.good32)
        first = discover_variants([(path.name, path)], self.records)[0]
        path.write_bytes(self.good16)
        second = discover_variants([(path.name, path)], self.records)[0]
        self.assertNotEqual(first.file_key, second.file_key)
        self.assertEqual(second.capacity, 16)

    def test_same_size_replacement_is_detected_by_digest(self):
        path = self.write("engine.plan", self.good32)
        first = discover_variants([(path.name, path)], self.records)[0]
        replacement = b"same-size-change!"  # exactly the same length as good32
        self.assertEqual(len(replacement), len(self.good32))
        path.write_bytes(replacement)
        self.assertEqual(discover_variants([(path.name, path)], self.records), [])
        self.assertNotEqual(first.identity, hashlib.sha256(replacement).hexdigest())

    def test_ties_are_deterministic_and_largest_capacity_is_first(self):
        lower = self.write("z.plan", self.good16)
        later = self.write("Zeta.plan", self.good32)
        earlier = self.write("alpha.plan", self.good32)
        variants = discover_variants(
            [(lower.name, lower), (later.name, later), (earlier.name, earlier)], self.records
        )
        self.assertEqual([item.filename for item in variants], ["alpha.plan", "Zeta.plan", "z.plan"])

    def test_no_approved_candidate_has_an_explicit_empty_result(self):
        path = self.write("engine.plan", b"not approved")
        self.assertEqual(discover_variants([(path.name, path)], self.records), [])

    def test_a_new_larger_variant_is_visible_to_a_fresh_discovery(self):
        lower = self.write("batch16.plan", self.good16)
        self.assertEqual(discover_variants([(lower.name, lower)], self.records)[0].capacity, 16)
        larger = self.write("batch32.plan", self.good32)
        variants = discover_variants([(lower.name, lower), (larger.name, larger)], self.records)
        self.assertEqual(variants[0].capacity, 32)

    def test_availability_uses_size_hints_without_hashing_engine_contents(self):
        path = self.write("possible.plan", self.good32)
        self.assertTrue(has_potential_variant([(path.name, path)], self.records))


if __name__ == "__main__":
    unittest.main()
