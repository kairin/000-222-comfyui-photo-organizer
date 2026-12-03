import { spawn } from "node:child_process";
import { lstat, mkdtemp, mkdir, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";
import { setTimeout as delay } from "node:timers/promises";

const { values } = parseArgs({ options: {
  url: { type: "string", default: "http://127.0.0.1:18283/" },
  output: { type: "string" },
  repo: { type: "string", default: fileURLToPath(new URL("../../../../", import.meta.url)) },
  "fixture-33": { type: "string", default: "fixture-33" },
  "fixture-1": { type: "string", default: "fixture-1" },
  chrome: { type: "string", default: "google-chrome" },
  "dry-run": { type: "boolean" },
} });
const url = new URL(values.url);
if (url.protocol !== "http:" || !["127.0.0.1", "localhost"].includes(url.hostname)) {
  throw new Error("Supply the loopback URL of a disposable ComfyUI instance.");
}
if (!values["dry-run"] && !values.output) throw new Error("Supply --output for the browser evidence.");
if (values.output) {
  const existingOutput = await lstat(values.output).catch(error => {
    if (error.code !== "ENOENT") throw error;
  });
  if (existingOutput) throw new Error(`Choose a new evidence file. Already exists: ${values.output}`);
}
const workflow = JSON.parse(await readFile(
  join(values.repo, "workflows", "Organize Photos (DINOv3 TensorRT).json"), "utf8"));
const profile = await mkdtemp(join(tmpdir(), "photo-capacity-browser."));
const browser = spawn(values.chrome, ["--headless=new", "--no-sandbox", "--disable-gpu",
  "--disable-background-networking", "--disable-component-update", "--no-first-run",
  "--remote-debugging-port=0", `--user-data-dir=${profile}`, "--window-size=1920,1200",
  url.href], { stdio: "ignore" });
let exitError;
browser.on("error", error => { exitError = error; });
const exited = new Promise(resolve => browser.once("close", resolve));
let socket;

try {
  let page;
  for (let attempt = 0; attempt < 100 && !page; attempt++) {
    if (exitError) throw exitError;
    try {
      const [port] = (await readFile(join(profile, "DevToolsActivePort"), "utf8")).split("\n");
      const tabs = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
      page = tabs.find(tab => tab.type === "page" && tab.url.startsWith(url.origin));
    } catch {}
    if (!page) await delay(250);
  }
  if (!page) throw new Error("Chrome did not open the isolated ComfyUI page.");
  socket = new WebSocket(page.webSocketDebuggerUrl);
  await new Promise((resolve, reject) => {
    socket.onopen = resolve;
    socket.onerror = reject;
  });
  let id = 0;
  const pending = new Map();
  socket.onmessage = ({ data }) => {
    const response = JSON.parse(data);
    pending.get(response.id)?.(response);
    pending.delete(response.id);
  };
  const call = async (method, params) => {
    const request = ++id;
    const result = await new Promise(resolve => {
      pending.set(request, resolve);
      socket.send(JSON.stringify({ id: request, method, params }));
    });
    if (result.error) throw new Error(result.error.message);
    return result.result;
  };
  const expression = `(${runAcceptance})(${JSON.stringify({
    workflow, fixture33: values["fixture-33"], fixture1: values["fixture-1"],
    dryRun: values["dry-run"] ?? false,
  })})`;
  const result = await call("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true });
  if (result.exceptionDetails) {
    throw new Error(result.exceptionDetails.exception?.description ?? result.exceptionDetails.text);
  }
  const evidence = JSON.stringify(result.result.value, null, 2) + "\n";
  if (values.output) {
    await mkdir(dirname(values.output), { recursive: true });
    await writeFile(values.output, evidence, { flag: "wx" });
  }
  process.stdout.write(evidence);
} finally {
  socket?.close();
  browser.kill();
  await exited;
  await rm(profile, { recursive: true, force: true, maxRetries: 5, retryDelay: 250 });
}

async function runAcceptance({ workflow, fixture33, fixture1, dryRun }) {
  const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
  const require = (condition, message) => { if (!condition) throw new Error(message); };
  async function until(read, description, timeout = 20000) {
    const deadline = performance.now() + timeout;
    while (performance.now() < deadline) {
      const result = read();
      if (result) return result;
      await sleep(100);
    }
    throw new Error(`Timed out waiting for ${description}.`);
  }
  await until(() => window.comfyAPI?.app?.app?.graph, "ComfyUI initialization");
  const { app } = await import("/scripts/app.js");
  const { api } = await import("/scripts/api.js");
  await until(() => window.LiteGraph?.registered_node_types?.PhotoFolderOrganizer, "organizer registration");
  await app.loadGraphData(workflow);
  const node = type => app.graph._nodes.find(candidate => candidate.type === type);
  const organizer = node("PhotoFolderOrganizer");
  const clip = node("CLIPVisionLoader");
  const dino = node("PhotoOrganizerDinoLoader");
  const viewer = node("PreviewAny");
  const widget = (owner, name) => owner.widgets.find(candidate => candidate.name === name);
  const set = (owner, name, value) => {
    const target = widget(owner, name);
    target.value = value;
    target.callback?.(value);
  };
  const backend = "vision_backend";
  const auto = "Auto (prefer TensorRT)";
  const tensorRT = "DINOv3 TensorRT";
  const clipBackend = "CLIP ViT-H/14";
  const choose = widget(organizer, "Choose local folder…");
  const apply = widget(organizer, "Apply groups on this computer");
  require(choose && apply && viewer && clip && dino, "Distributed graph or organizer extension is missing.");
  require(widget(organizer, backend).value === auto, "Expected the distributed Auto default.");
  require(widget(dino, "engine").value === "Largest compatible engine", "Expected largest-engine selection.");

  const modes = {};
  for (const [selector, expected] of [[tensorRT, [4, 0]], [clipBackend, [0, 4]], [auto, [0, 0]]]) {
    set(organizer, backend, selector);
    const prompt = (await app.graphToPrompt()).output[String(organizer.id)].inputs;
    modes[selector] = [clip.mode, dino.mode];
    require(JSON.stringify(modes[selector]) === JSON.stringify(expected), `Wrong loader modes for ${selector}.`);
    require(prompt[backend] === selector && prompt.use_tensorrt === undefined, `Wrong prompt for ${selector}.`);
  }

  const linksOf = loader => loader.outputs.flatMap(output => output.links ?? []);
  const other = window.LiteGraph.createNode("PhotoFolderOrganizer");
  app.graph.add(other);
  clip.connect(0, other, other.findInputSlot("clip_vision"));
  dino.connect(0, other, other.findInputSlot("dinov3_vision"));
  await sleep(0);
  const sharedLinks = [linksOf(clip), linksOf(dino)].map(links => [...links]);
  require(sharedLinks.every(links => links.length === 2), "Failed to connect both shared loaders.");
  for (const selector of [tensorRT, clipBackend, auto]) {
    set(organizer, backend, selector);
    require(clip.mode === 0 && dino.mode === 0, `Changing to ${selector} disabled a shared loader.`);
    require(JSON.stringify([linksOf(clip), linksOf(dino)]) === JSON.stringify(sharedLinks),
      `Changing to ${selector} altered shared links.`);
  }
  app.graph.remove(other);
  await sleep(0);

  const browser = { backend_modes: modes, shared_loader_links_preserved: true };
  const viewerText = widget(viewer, "preview_text");
  require(viewerText, "PreviewAny is missing its text widget.");
  const folder = await (await navigator.storage.getDirectory())
    .getDirectoryHandle("capacity-browser-acceptance", { create: true });
  require(await folder.requestPermission({ mode: "readwrite" }) === "granted",
    "The disposable OPFS folder did not grant write access.");
  if (dryRun) return { dry_run: true, browser, viewer_widgets: viewer.widgets.map(w => w.name) };

  const preview = async (readOutput) => {
    const outputs = new Map();
    let error;
    const onExecuted = ({ detail }) => outputs.set(String(detail.node), detail.output);
    const onError = ({ detail }) => { error = detail.exception_message ?? "ComfyUI execution error"; };
    api.addEventListener("executed", onExecuted);
    api.addEventListener("execution_error", onError);
    try {
      await app.queuePrompt(0, 1);
      return await until(() => {
        if (error) throw new Error(error);
        return readOutput(outputs);
      }, "the workflow Preview output", 90000);
    } finally {
      api.removeEventListener("executed", onExecuted);
      api.removeEventListener("execution_error", onError);
    }
  };
  const previewReport = () => preview(outputs => {
    const output = outputs.get(String(viewer.id));
    const report = Object.values(output ?? {}).flat().find(
      value => typeof value === "string" && value.includes("Images evaluated:"));
    if (!report) return;
    const values = [viewerText.value, viewerText.inputEl?.value, viewerText.element?.value];
    if (values.includes(report)) {
      return { report, plan: outputs.get(String(organizer.id))?.photo_organizer_plan?.[0] };
    }
  });
  set(organizer, "action", "Preview");
  set(organizer, "folder", fixture33);
  const first = (await previewReport()).report;
  require(first.includes("Images evaluated: 33") && first.includes("Batch sizes: 32×1, 1×1"),
    "The first viewer report did not contain the 33-image TensorRT batch summary.");
  set(organizer, "folder", fixture1);
  const second = (await previewReport()).report;
  require(second.includes("Images evaluated: 1\n") && second.includes("Batch sizes: 1×1")
    && !second.includes("Batch sizes: 32×1") && !second.includes(first),
  "The second viewer report did not replace the first report with the single-image summary.");
  require([first, second].every(report => /Measured server total: [0-9.]+ s/.test(report)),
    "The Preview report did not contain the server timing summary.");
  browser.viewer_replaces_report = true;
  browser.viewer_batches = [[32, 1], [1]];
  browser.viewer_reports = [first, second].map(report => report.slice(report.lastIndexOf("\nRun report\n") + 1));

  const filePaths = ["first.png", "nested/second.png"];
  const originals = new Map();
  async function fileAt(root, path, create = false) {
    const parts = path.split("/");
    const name = parts.pop();
    for (const part of parts) root = await root.getDirectoryHandle(part, { create });
    return root.getFileHandle(name, { create });
  }
  async function contents(root, prefix = "") {
    const paths = [];
    for await (const handle of root.values()) {
      const path = prefix + handle.name;
      if (handle.kind === "file") paths.push(path);
      else paths.push(...await contents(handle, path + "/"));
    }
    return paths.sort();
  }
  async function bytes(file) {
    return Array.from(new Uint8Array(await file.arrayBuffer()));
  }
  for (const [index, path] of filePaths.entries()) {
    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = 64;
    const graphics = canvas.getContext("2d");
    graphics.fillStyle = ["#216a87", "#7e425e"][index];
    graphics.fillRect(0, 0, 64, 64);
    graphics.fillStyle = "white";
    graphics.fillRect(10 + 20 * index, 12, 15, 20);
    const blob = await new Promise(resolve => canvas.toBlob(resolve, "image/png"));
    const handle = await fileAt(folder, path, true);
    const writer = await handle.createWritable();
    await writer.write(blob);
    await writer.close();
    const file = await handle.getFile();
    originals.set(path, { bytes: JSON.stringify(await bytes(file)), size: file.size, lastModified: file.lastModified });
  }
  window.showDirectoryPicker = async () => folder;
  let confirmations = 0;
  window.confirm = () => { confirmations++; return true; };
  await choose.callback();
  const timingShown = label => [...document.querySelectorAll(".photo-organizer-transfer-progress")]
    .some(panel => panel.textContent.includes(label));
  await until(() => timingShown("Upload:") && timingShown("Local folder scan:"), "upload timings");
  const uploadFolder = widget(organizer, "folder").value;
  require(uploadFolder.startsWith("photo-organizer-uploads/"), "Choose local folder did not upload the fixtures.");

  const viewStatus = async () => {
    const query = new URLSearchParams({ type: "input", subfolder: uploadFolder, filename: filePaths[0] });
    const response = await fetch(`/view?${query}`, { cache: "no-store" });
    await response.body?.cancel();
    return response.status;
  };
  require(await viewStatus() === 200, "The uploaded image was unavailable before Preview.");
  const { plan } = await previewReport();
  require(plan?.moves?.length === filePaths.length
    && plan.moves.map(move => move.from).sort().join("\n") === filePaths.join("\n"),
  "The reviewed browser move plan does not cover the uploaded paths.");

  const transferStatus = () => widget(organizer, "local_photo_transfer")?.element?.textContent ?? "";
  set(organizer, backend, clipBackend);
  require(transferStatus().includes("Preview settings changed"), "Selector change did not display stale Preview status.");
  await apply.callback();
  require(confirmations === 0 && (await contents(folder)).join("\n") === filePaths.join("\n"),
    "A stale Preview allowed the browser to move files or ask for confirmation.");
  require(await viewStatus() === 200, "The stale attempt removed the server copy.");
  browser.stale_preview_rejected = true;

  set(organizer, backend, auto);
  await apply.callback();
  require(confirmations === 1 && transferStatus().includes("server copies removed"),
    `Apply did not finish with server cleanup: ${transferStatus()}`);
  require(await viewStatus() === 404 && widget(organizer, "folder").value === "",
    "Temporary upload remained accessible after Apply.");
  const output = await folder.getDirectoryHandle("By Theme");
  const runs = [];
  for await (const run of output.values()) runs.push(run);
  require(runs.length === 1 && runs[0].kind === "directory", "Expected exactly one reviewed run directory.");
  const run = runs[0];
  const prefix = `By Theme/${run.name}/`;
  const manifestFile = await (await run.getFileHandle("move-plan.json")).getFile();
  const manifest = JSON.parse(await manifestFile.text());
  const reviewed = plan.moves.map(({ from, to }) => {
    const { size, lastModified } = originals.get(from);
    return { from, to: prefix + to, size, lastModified };
  });
  require(JSON.stringify(manifest) === JSON.stringify(reviewed), "The stored manifest differs from the reviewed plan.");
  const expectedPaths = [
    ...reviewed.map(move => move.to), prefix + ".move-complete", prefix + "move-plan.json",
  ].sort();
  require(JSON.stringify(await contents(folder)) === JSON.stringify(expectedPaths),
    "Apply left originals behind or created unreviewed paths.");
  for (const { from, to } of reviewed) {
    const file = await (await fileAt(folder, to)).getFile();
    require(JSON.stringify(await bytes(file)) === originals.get(from).bytes, `Changed file bytes for ${from}.`);
  }
  app.graph.remove(viewer);
  const imageViewer = node("PreviewImage");
  set(organizer, "folder", fixture1);
  set(organizer, "similarity", 0.85);
  const image = await preview(outputs => outputs.get(String(imageViewer.id))?.images?.[0]);
  require(image.type === "temp", "The workflow without a report viewer did not produce a preview image.");
  Object.assign(browser, {
    preview_without_report_viewer: true,
    apply_uses_previewed_plan: true,
    upload_cleaned: true,
    bytes_match: true,
    move_manifest_matches: true,
    reviewed_moves: plan.moves,
    uploaded_image_http_status: { before_apply: 200, after_apply: 404 },
  });
  return { browser };
}
