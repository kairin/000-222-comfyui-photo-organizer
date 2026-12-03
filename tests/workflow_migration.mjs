import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import vm from 'node:vm';

let extension;
const app = { registerExtension(value) { extension = value; } };
const source = await readFile(new URL('../web/organizer.js', import.meta.url), 'utf8');
const context = vm.createContext({ app });
vm.runInContext(source.replace(/^import .*;$/gm, ''), context);

for (const setting of [false, true]) {
  for (const storage of ['named', 'positional']) {
    const expected = setting ? 'DINOv3 TensorRT' : 'CLIP ViT-H/14';
    const node = { type: 'PhotoFolderOrganizer', widgets_values: ['fixture', .13, 'Preview', 'Auto (prefer TensorRT)'] };
    if (storage === 'named') node.widgets_values_named = { use_tensorrt: setting };
    else node.widgets_values.push(setting);
    extension.beforeConfigureGraph({ nodes: [node] });
    assert.equal(node.widgets_values[3], expected);
    assert.equal(node.widgets_values_named.vision_backend, expected);
    assert.equal(node.widgets_values_named.use_tensorrt, undefined);
    assert.equal(node.widgets_values.some(v => typeof v === 'boolean'), false);
  }
}

for (const [saved, expected] of [
  [[true, 'saved.plan'], 'dinov3_vit7b16.plan'],
  [[false, 'saved.plan'], 'saved.plan'],
  [[false], ''],
]) {
  const engine = { name: 'engine', value: 'initial' };
  const loader = { type: 'PhotoOrganizerDinoLoader', widgets: [engine] };
  extension.nodeCreated(loader);
  loader.onConfigure({ widgets_values: saved });
  assert.equal(engine.value, expected);
}

const makeBrowserTimings = vm.runInContext("makeBrowserTimings", context);
let now = 0;
let timing;
const timer = makeBrowserTimings((_labels, elapsed, active) => {
  timing = { elapsed: { ...elapsed }, active };
}, () => now);
timer.begin("scan");
now = 1500;
timer.begin("upload");
now = 4000;
timer.finish();
assert.deepEqual(timing, { elapsed: { scan: 1.5, upload: 2.5 }, active: undefined });
now = 14000;
timer.begin("apply");
now = 17000;
timer.begin("cleanup");
now = 17500;
timer.finish();
assert.deepEqual(timing, {
  elapsed: { scan: 1.5, upload: 2.5, apply: 3, cleanup: 0.5 }, active: undefined,
});
timer.reset();
assert.deepEqual(timing, { elapsed: {}, active: undefined });
