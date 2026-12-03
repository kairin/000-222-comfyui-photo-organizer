import asyncio
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1]
SELECTOR = 'Largest compatible engine'


class Prompt:
    def get_node(self, uid):
        return {'inputs': {'dinov3_vision': ['2', 0], 'clip_vision': ['3', 0]}}


class Encoder:
    def __init__(self, name=SELECTOR):
        self.engine = name
        self.resolve_largest = Mock(return_value=SimpleNamespace(engine='resolved.plan'))
        self.is_compatible = Mock(return_value=True)


class BackendTests(unittest.TestCase):
    def setUp(self):
        def module(**fields):
            return SimpleNamespace(**fields)
        package = 'backend_node_test'
        self.observe = Mock(side_effect=lambda **kwargs: Mock(**{'start.return_value': None}, options=kwargs))
        self.images = Mock(return_value=('groups', 'sheet'))
        self.context = module(prompt_id='run', list_index=0)
        self.running = Mock(return_value=([(1, 'run', {})], []))
        server = module(instance=module(client_id=None, prompt_queue=module(get_current_queue_volatile=self.running)))
        modules = {'comfy_execution': ModuleType('comfy_execution'),
                   'comfy_execution.utils': module(get_executing_context=lambda: self.context),
                   'server': module(PromptServer=server),
                   package+'.dinov3': module(DinoTensorRT=Encoder, DinoTensorRTLoader=object, LARGEST_ENGINE=SELECTOR),
                   package+'.organizer': module(organize_images=self.images),
                   package+'.uploads': module(resolve_source=lambda _: (ROOT, None)),
                   package+'.run_report': module(RunObservation=self.observe)}
        spec = importlib.util.spec_from_file_location(package, ROOT/'__init__.py')
        self.package = importlib.util.module_from_spec(spec)
        modules[package] = self.package
        with patch.dict(sys.modules, modules):
            spec.loader.exec_module(self.package)
        self.node = self.package.PhotoFolderOrganizer()
        self.encoder = Encoder()
        self.prompt = Prompt()
        self.kw = dict(vision_backend=self.node.AUTO, dynprompt=self.prompt, unique_id='org')

    def run_node(self, **opts):
        return self.node.organize('photos', .13, 'Preview', **(self.kw | opts))

    def test_repeated_lazy_checks_resolve_once_and_reuse_original_observation(self):
        self.assertEqual(self.node.check_lazy_status(**self.kw), ['dinov3_vision'])
        for _ in range(2):
            self.assertEqual(self.node.check_lazy_status(dinov3_vision=self.encoder, **self.kw), [])
        self.run_node(dinov3_vision=self.encoder)
        self.encoder.resolve_largest.assert_called_once()
        self.observe.assert_called_once()
        self.assertIs(self.images.call_args.args[1], self.encoder.resolve_largest.return_value)
        self.images.call_args.kwargs['observation'].finish.assert_called()

    def test_auto_fallback_and_missing_clip(self):
        self.encoder.resolve_largest.side_effect = RuntimeError('no approved engine')
        self.assertEqual(self.node.check_lazy_status(dinov3_vision=self.encoder, **self.kw), ['clip_vision'])
        clip = object()
        self.run_node(dinov3_vision=self.encoder, clip_vision=clip)
        self.assertIs(self.images.call_args.args[1], clip)
        with self.assertRaisesRegex(ValueError, 'CLIP'):
            self.run_node(dinov3_vision=self.encoder)

    def test_manual_and_forced_clip(self):
        clip = object()
        self.run_node(dinov3_vision=self.encoder, clip_vision=clip, use_tensorrt=False)
        self.encoder.resolve_largest.assert_not_called()
        self.assertIs(self.images.call_args.args[1], clip)
        manual = Encoder('missing.plan')
        manual.is_compatible.return_value = False
        self.run_node(dinov3_vision=manual, clip_vision=clip)
        self.assertIs(self.images.call_args.args[1], clip)

    def test_explicit_failure_and_inference_failure_never_switch(self):
        self.encoder.resolve_largest.side_effect = RuntimeError('no approved engine')
        with self.assertRaisesRegex(RuntimeError, 'no approved engine'):
            self.run_node(dinov3_vision=self.encoder, vision_backend=self.node.DINO, clip_vision=object())
        self.images.assert_not_called()
        self.encoder.resolve_largest.side_effect = None
        self.images.side_effect = RuntimeError('inference failed')
        with self.assertRaisesRegex(RuntimeError, 'inference failed'):
            self.run_node(dinov3_vision=self.encoder, clip_vision=object())
        self.assertEqual(self.images.call_count, 1)
        self.images.call_args.kwargs['observation'].finish.assert_called()

    def test_cancel_then_new_direct_call(self):
        self.context = None
        self.images.side_effect = KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):
            self.run_node(dinov3_vision=self.encoder, dynprompt=None)
        self.images.call_args.kwargs['observation'].finish.assert_called()
        self.images.side_effect = None
        self.run_node(dinov3_vision=self.encoder, dynprompt=None)
        self.assertEqual(self.observe.call_count, 2)

    def test_failed_upstream_releases_abandoned_run(self):
        self.node.check_lazy_status(**self.kw)
        args = self.observe.call_args.kwargs
        self.running.return_value = ([], [])
        self.assertFalse(args['is_active']())
        args['on_abandon']()
        self.node.check_lazy_status(**self.kw)
        self.assertEqual(self.observe.call_count, 2)

    def test_availability_checks_metadata_only(self):
        routes = SimpleNamespace(**{m: lambda *a: lambda f: f for m in ('get','post','delete')})
        encoder = Mock()
        encoder.return_value.has_largest_candidate.return_value = True
        modules = {'aiohttp': SimpleNamespace(web=SimpleNamespace(json_response=lambda x: json.dumps(x))),
                   'server': SimpleNamespace(PromptServer=SimpleNamespace(instance=SimpleNamespace(routes=routes))),
                   'folder_paths': ModuleType('folder_paths'), 'backend_node_test.dinov3':
                   SimpleNamespace(LARGEST_ENGINE=SELECTOR, DinoTensorRT=encoder)}
        spec = importlib.util.spec_from_file_location('backend_node_test.uploads', ROOT/'uploads.py')
        uploads = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, modules):
            spec.loader.exec_module(uploads)
        response = asyncio.run(uploads.engine_availability(SimpleNamespace(query={'engine': SELECTOR})))
        self.assertEqual(json.loads(response), {'available': True})
        encoder.return_value.resolve_largest.assert_not_called()
        encoder.return_value.open_encoder.assert_not_called()
