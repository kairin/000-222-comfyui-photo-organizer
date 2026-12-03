"""Verify maximum capacity through a real organizer Preview on the Spark."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import folder_paths
import torch

from compare_previews import load_package, stage

BENCHMARK = Path(__file__).resolve().parents[1]
SELECTOR = "Largest compatible engine"
ENGINE = "dinov3_vit7b16_batch32.plan"
CUTOFF = 0.13


def digest_names(names):
    return sha256("\n".join(names).encode()).hexdigest()


def verified_images(manifest, count):
    data = manifest.read_bytes()
    if data != (BENCHMARK / str(count) / 'sample.csv').read_bytes():
        raise ValueError('Manifest differs from the recorded sample')
    with manifest.open(newline='') as file:
        rows = list(csv.DictReader(file))
    names = [row['filename'] for row in rows]
    if len(names) != count or len(set(names)) != count or any(Path(n).name != n for n in names):
        raise ValueError('Expected a distinct filename for each sample row')
    paths = []
    for row in rows:
        path = manifest.parent / 'images' / row['filename']
        if sha256(path.read_bytes()).hexdigest() != row['sha256']:
            raise ValueError(f'Source digest mismatch for {path.name}')
        paths.append(path)
    return sorted(paths, key=lambda p: (p.name.casefold(), p.name)), sha256(data).hexdigest()


def inventory():
    records = json.loads((BENCHMARK / 'build/batch32.json').read_text())['engine_inventory']
    files = {}
    for entry in records:
        name = entry['name']
        info = Path(folder_paths.get_full_path('photo_organizer', name)).stat()
        if info.st_size != entry['bytes']:
            raise ValueError(f'Engine size mismatch for {name}')
        files[name] = dict(bytes=info.st_size, device=info.st_dev, inode=info.st_ino,
                           mtime_ns=info.st_mtime_ns, ctime_ns=info.st_ctime_ns)
    return files


def run_preview(package, folder, sources, batches, *, bad=False, reference=None):
    stage(sources, folder)
    names = [p.name for p in sources]
    if bad:
        (folder / (names[len(names) // 2] + '.unreadable.png')).write_bytes(b'unreadable')
    organizer = sys.modules[f'{package.__name__}.organizer']
    trt = sys.modules[f'{package.__name__}.dinov3'].tensorrt_runtime()
    original_group = organizer.group_images
    original_enqueue = trt.IExecutionContext.execute_async_v3
    original_select = package.DinoTensorRT.resolve_largest
    actual, captured, selection = [], {}, []

    def enqueue(ctx, *args, **kwargs):
        size = int(ctx.get_tensor_shape('pixel_values')[0])
        ok = original_enqueue(ctx, *args, **kwargs)
        if ok:
            actual.append(size)
            if len(actual) % 32 == 0:
                print(f'{sum(actual)} photos submitted', flush=True)
        return ok

    def group(encoded, *args, **kwargs):
        order = [row[0].relative_to(folder).as_posix() for row in encoded]
        if order != names or len(set(order)) != len(names):
            raise AssertionError('Embedding rows differ from expected paths or order')
        result = original_group(encoded, *args, **kwargs)
        indices = [i for _, members in result for i in members]
        if sorted(indices) != list(range(len(names))):
            raise AssertionError('A grouping result is missing or duplicated')
        captured['ordered_paths_sha256'] = digest_names(order)
        if reference:
            groups = {label: [order[i] for i in members] for label, members in result}
            if reference['output_order'] != order or reference['group_memberships'] != groups:
                raise AssertionError('Reference grouping or order changed')
            captured['reference_groups_and_order_match'] = True
        return result

    def select(encoder, *args, **kwargs):
        started = perf_counter()
        result = original_select(encoder, *args, **kwargs)
        selection.append(perf_counter() - started)
        return result

    node = package.PhotoFolderOrganizer()
    with (patch.object(organizer, 'group_images', group),
          patch.object(trt.IExecutionContext, 'execute_async_v3', enqueue),
          patch.object(package.DinoTensorRT, 'resolve_largest', select)):
        started = perf_counter()
        report, _sheet = node.organize(str(folder), CUTOFF, 'Preview', vision_backend=node.DINO,
                                       dinov3_vision=package.DinoTensorRT(SELECTOR))
        elapsed = perf_counter() - started
    if actual != batches or len(selection) != 1 or len(captured) == 0:
        raise AssertionError(f'Unexpected enqueues or engine selection: {actual}, {selection}')
    if (folder / 'By Theme').exists() or ENGINE not in report or f'Images evaluated: {len(names)}' not in report.splitlines():
        raise AssertionError('Unexpected organizer result or Preview moved photos')
    if bad and 'Skipped or failed: 1' not in report.splitlines():
        raise AssertionError('Unreadable photo was not accounted for')
    _, separator, section = report.partition('\nRun report\n')
    fields = dict(line.split(': ', 1) for line in section.splitlines() if ': ' in line)
    expected_sizes = ', '.join(f'{size}×{count}' for size, count in sorted(Counter(actual).items(), reverse=True)) or 'none'
    expected_fields = {'Vision backend': node.DINO, 'TensorRT engine': ENGINE, 'Capacity': '32',
                       'Accepted photos': str(len(names)), 'Submitted photos': str(len(names)),
                       'Skipped photos': str(int(bad)), 'Calls': str(len(actual)), 'Batch sizes': expected_sizes}
    if not separator or any(fields.get(k) != v for k, v in expected_fields.items()):
        raise AssertionError(f'Displayed report differs from the independently traced calls: {fields}')
    memory = fields.get('GPU memory', '')
    if (names and 'MiB' not in memory and 'unavailable' not in memory.lower()) or (
        not names and memory != 'No inference measurement'
    ):
        raise AssertionError(f'Invalid memory status: {memory}')
    return {**captured, 'verified_readable_photos': len(names), 'unreadable_fixture_photos': int(bad),
            'preview_seconds': elapsed, 'selection_seconds': selection[0], 'actual_calls': len(actual),
            'actual_batch_histogram': dict(sorted(Counter(actual).items())), 'last_batch': actual[-1] if actual else None,
            'report': 'Run report\n' + section}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sample', type=Path, required=True)
    parser.add_argument('--case', choices=['pilot', 'scale'], required=True)
    parser.add_argument('--node-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a new evidence path')
    count = 96 if args.case == 'pilot' else 10_000
    paths, digest = verified_images(args.sample, count)
    package = load_package(args.node_dir.resolve())
    before = inventory()
    print(f'Verified {count} input hashes and five installed engine files', flush=True)
    with TemporaryDirectory(prefix='organizer-capacity-') as tmp:
        root = Path(tmp)
        folder_paths.set_input_directory(str(root))
        if args.case == 'pilot':
            ref = json.loads((BENCHMARK / 'build/batch-previews.json').read_text())['reference_preview']
            result = {'full': run_preview(package, root / 'pilot', paths, [32] * 3, reference=ref),
                      'tail': run_preview(package, root / 'tail', paths[:33], [32, 1]),
                      'one': run_preview(package, root / 'one', paths[:1], [1]),
                      'mixed': run_preview(package, root / 'mixed', paths[:33], [32, 1], bad=True),
                      'empty': run_preview(package, root / 'empty', [], [])}
        else:
            result = {'full': run_preview(package, root / 'scale', paths, [32] * 312 + [16])}
    after = inventory()
    if after != before:
        raise AssertionError('Installed engine identity changed during the run')
    trt = sys.modules[f'{package.__name__}.dinov3'].tensorrt_runtime()
    evidence = {'case': args.case, 'manifest_sha256': digest, 'cutoff': CUTOFF, 'selector': SELECTOR,
                'gpu': torch.cuda.get_device_name(), 'torch': torch.__version__, 'tensorrt': trt.__version__,
                'method': 'One organizer Preview per case, fresh input crops and embeddings. Wall time includes engine selection, inference, grouping and contact sheet. Source staging is outside the window.',
                'engine_inventory_before': before, 'engine_inventory_unchanged_after': True, **result}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as file:
        json.dump(evidence, file, indent=2)
        file.write('\n')
    print(f'Saved {args.output}', flush=True)


if __name__ == '__main__':
    main()
