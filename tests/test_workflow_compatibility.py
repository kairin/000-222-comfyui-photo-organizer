import json
from pathlib import Path
import shutil
import subprocess
import unittest


ROOT = Path(__file__).resolve().parents[1]


def workflow(name):
    return json.loads((ROOT / 'workflows' / f'Organize Photos ({name}).json').read_text())


def wires(graph):
    types = {n['id']: n['type'] for n in graph['nodes']}
    return {(types[src], output, types[dst], slot, socket) for _, src, output, dst, slot, socket in graph['links']}


class WorkflowCompatibilityTests(unittest.TestCase):
    common_links = {
        ('CLIPVisionLoader', 0, 'PhotoFolderOrganizer', 0, 'CLIP_VISION'),
        ('PhotoFolderOrganizer', 0, 'PreviewAny', 0, 'STRING'),
        ('PhotoFolderOrganizer', 1, 'PreviewImage', 0, 'IMAGE'),
    }

    def test_clip_example_keeps_original_connections_and_settings(self):
        graph = workflow('CLIP')
        self.assertEqual(wires(graph), self.common_links)
        organizer = next(n for n in graph['nodes'] if n['type'] == 'PhotoFolderOrganizer')
        self.assertEqual(organizer['widgets_values'], ['', 0.8, 'Preview', 'CLIP ViT-H/14'])

    def test_tensor_rt_example_connects_both_loaders_and_existing_viewers(self):
        graph = workflow('DINOv3 TensorRT')
        self.assertEqual(wires(graph), self.common_links | {
            ('PhotoOrganizerDinoLoader', 0, 'PhotoFolderOrganizer', 1, 'PHOTO_ORGANIZER_EMBEDDER'),
        })
        nodes = {n['type']: n for n in graph['nodes']}
        self.assertEqual(nodes['PhotoFolderOrganizer']['widgets_values'], ['', 0.8, 'Preview', 'Auto (prefer TensorRT)'])
        self.assertEqual(nodes['PhotoOrganizerDinoLoader']['widgets_values'], ['Largest compatible engine'])

    @unittest.skipUnless(shutil.which('node'), 'JavaScript workflow migration requires Node.js')
    def test_named_and_positional_legacy_graph_migrations(self):
        subprocess.run(['node', str(ROOT / 'tests' / 'workflow_migration.mjs')], check=True)
