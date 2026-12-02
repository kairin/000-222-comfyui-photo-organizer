import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const photoExtension = /\.(jpe?g|png|webp|bmp|tiff?|avif|heic|heif|gif)$/i;
const outputFolder = "By Theme";
const organizerType = "PhotoFolderOrganizer";
const dinoLoaderType = "PhotoOrganizerDinoLoader";
const dinoBackend = "DINOv3 TensorRT";
const autoBackend = "Auto (prefer TensorRT)";
const uploadRoot = "photo-organizer-uploads";
const modeAlways = 0;
const modeNever = 2;
const modeBypass = 4;
const uploadingOrganizers = new Set();
const previewPanels = new WeakMap();
const runningPreviews = new Map();
const photoCount = new Intl.NumberFormat();
const chooseFolderHint = "Start with Choose local folder… and select a folder with images.";
const waitForUploadHint = "Wait until all photos are uploaded before pressing Run.";

function syncVisionLoaders(node) {
  const backend = node.widgets?.find(widget => widget.name === "vision_backend");
  if (!backend) return;
  const useDino = backend.value === dinoBackend;
  const useAuto = backend.value === autoBackend;
  for (const [input, type, enabled] of [
    ["clip_vision", "CLIPVisionLoader", !useDino],
    ["dinov3_vision", dinoLoaderType, useDino || useAuto],
  ]) {
    const slot = node.findInputSlot(input);
    if (slot < 0) continue;
    const loader = node.getInputNode(slot);
    if ((loader?.comfyClass ?? loader?.type) !== type) continue;
    // A loader may also feed another branch or another organizer.
    if (loader.outputs.flatMap(output => output.links ?? []).length !== 1) continue;
    const model = useAuto && type === "CLIPVisionLoader"
      ? loader.widgets?.find(widget => widget.name === "clip_name") : undefined;
    const models = model?.options?.values;
    // ComfyUI validates every linked loader before resolving lazy inputs.
    const unavailable = Array.isArray(models) && !models.includes(model.value);
    const mode = enabled && !unavailable ? modeAlways : modeBypass;
    if (loader.mode !== mode) {
      loader.mode = mode;
      loader.setDirtyCanvas(true, true);
    }
  }
}

function selectedDinoEngine(node) {
  const slot = node.findInputSlot("dinov3_vision");
  const loader = slot >= 0 ? node.getInputNode(slot) : undefined;
  if ((loader?.comfyClass ?? loader?.type) !== dinoLoaderType) return undefined;
  if (loader.widgets?.find(widget => widget.name === "use_default_engine")?.value !== false) return null;
  return loader.widgets?.find(widget => widget.name === "engine")?.value;
}

function notify(severity, summary, detail) {
  app.extensionManager.toast.add({ severity, summary, detail, life: 9000 });
}

async function startUpload() {
  const response = await api.fetchApi("/photo-organizer/uploads", {
    method: "POST", headers: { "X-Photo-Organizer-Client": "browser" },
  });
  if (!response.ok) throw new Error(`Could not start the upload (HTTP ${response.status}).`);
  const upload = await response.json();
  if (!/^[a-f0-9]{32}$/.test(upload.id) || !/^[a-f0-9]{64}$/.test(upload.cleanup_token)
      || upload.folder !== `${uploadRoot}/${upload.id}/photos`) {
    throw new Error("The server returned an invalid upload folder.");
  }
  return upload;
}

async function uploadPhoto(file, name, destination) {
  const form = new FormData();
  form.set("image", file, name);
  form.set("type", "input");
  form.set("subfolder", destination);
  const response = await api.fetchApi("/upload/image", { method: "POST", body: form });
  if (!response.ok) throw new Error(`Upload failed for "${name}" (HTTP ${response.status}).`);
  const saved = await response.json();
  if (saved.name !== name || saved.subfolder !== destination || saved.type !== "input") {
    throw new Error(`The server saved "${name}" with an unexpected path.`);
  }
}

function addProgressPanel(node, name, label, hidden = false) {
  const panel = document.createElement("section");
  panel.className = "photo-organizer-transfer-progress";
  panel.setAttribute("aria-label", label);
  panel.hidden = hidden;
  Object.assign(panel.style, {
    boxSizing: "border-box",
    padding: "6px 9px",
    borderRadius: "0.5rem",
    border: "1px solid var(--border-color, #555)",
    background: "var(--comfy-menu-bg, #252525)",
    color: "var(--input-text, #eee)",
    fontSize: "12px",
    lineHeight: "1.35",
    overflow: "auto",
  });
  const heading = document.createElement("strong");
  const bar = document.createElement("progress");
  bar.style.width = "100%";
  const hint = document.createElement("div");
  hint.setAttribute("role", "status");
  panel.append(heading, bar, hint);
  node.addDOMWidget(name, "custom", panel, {
    serialize: false, hideInPanel: true, getMinHeight: () => 76,
  });
  return function render(title, detail, count = 0, total = null) {
    panel.hidden = false;
    heading.textContent = title;
    hint.textContent = detail;
    bar.hidden = total === null;
    if (total !== null) {
      bar.max = total;
      bar.value = count;
      bar.setAttribute("aria-label", title);
    }
  };
}

function showPreviewProgress({ detail }) {
  const { prompt_id, node: nodeId, folder, stage, found, done, total, prepared, skipped } = detail;
  let panels = runningPreviews.get(prompt_id);
  let panel = panels?.get(nodeId);
  if (!panel) {
    const node = app.graph?.getNodeById?.(nodeId);
    panel = node && previewPanels.get(node);
    if (!panel || panel.folder.value !== folder) return;
    if (!panels) runningPreviews.set(prompt_id, panels = new Map());
    panels.set(nodeId, panel);
  }
  const count = number => photoCount.format(number);
  switch (stage) {
    case "scanning":
      panel.render("Scanning for photos", `${count(found)} found so far`);
      break;
    case "preparing":
      panel.render(`Preparing photos · ${count(done)} of ${count(total)} checked`,
        `${count(prepared)} prepared · ${count(skipped)} skipped`, done, total || null);
      break;
    case "grouping":
      panel.render(`Grouping photos · ${count(done)} of ${count(total)}`,
        `${count(total)} prepared for grouping`, done, total);
      break;
    case "contact_sheet":
      panel.render("Building the contact sheet", `${count(prepared)} photos prepared`);
      break;
    case "ready":
      panel.render("Preview ready", `${count(prepared)} prepared · ${count(skipped)} skipped`);
      panels.delete(nodeId);
      if (!panels.size) runningPreviews.delete(prompt_id);
      break;
  }
}

async function removeServerCopies(id, token) {
  const url = `/photo-organizer/uploads/${encodeURIComponent(id)}`;
  for (let attempt = 0; ; attempt++) {
    const response = await api.fetchApi(url, {
      method: "DELETE", keepalive: true, headers: { "X-Photo-Organizer-Cleanup": token },
    });
    if (response.ok) return;
    if (response.status !== 409 || attempt === 5) {
      const result = await response.json().catch(() => ({}));
      throw new Error(result.error || `Server cleanup failed (HTTP ${response.status}).`);
    }
    await new Promise(resolve => setTimeout(resolve, 750));
  }
}

async function* photos(directory, parts = []) {
  for await (const handle of directory.values()) {
    const name = handle.name;
    if (name.startsWith(".") || /[\\\x00-\x1f]/.test(name)) continue;
    if (handle.kind === "directory") {
      if (parts.length || name !== outputFolder) yield* photos(handle, [...parts, name]);
    } else if (photoExtension.test(name)) {
      yield { parent: directory, handle, path: [...parts, name].join("/") };
    }
  }
}

async function sameContents(first, second) {
  if (first.size !== second.size) return false;
  const chunkSize = 1024 * 1024;
  for (let offset = 0; offset < first.size; offset += chunkSize) {
    const [a, b] = await Promise.all(
      [first, second].map(file => file.slice(offset, offset + chunkSize).arrayBuffer())
    );
    const right = new Uint8Array(b);
    if (!new Uint8Array(a).every((byte, index) => byte === right[index])) return false;
  }
  return true;
}

async function writeFile(handle, data) {
  const stream = await handle.createWritable();
  try {
    await stream.write(data);
    await stream.close();
  } catch (error) {
    await stream.abort().catch(() => {});
    throw error;
  }
}

async function existingFile(directory, name) {
  try {
    return await directory.getFileHandle(name);
  } catch (error) {
    if (error.name === "NotFoundError") return null;
    throw error;
  }
}

function verifyPlan(plan, files) {
  const sources = new Set();
  const targets = new Set();
  for (const move of plan) {
    if (typeof move.to !== "string") throw new Error("The preview has an invalid destination.");
    const [group, name, ...extra] = move.to.split("/");
    if (!files.has(move.from) || sources.has(move.from) || targets.has(move.to.toLowerCase())
        || !/^(Theme [0-9]{2,}|Unmatched)$/.test(group) || !name || name.startsWith(".")
        || /[\\\x00-\x1f]/.test(name) || extra.length) {
      throw new Error("The preview contains an invalid or duplicate file. Preview the folder again.");
    }
    sources.add(move.from);
    targets.add(move.to.toLowerCase());
  }
}

async function movePhoto(source, directory, name) {
  const file = await source.handle.getFile();
  if (file.lastModified !== source.original.lastModified || file.size !== source.original.size
      || !await sameContents(file, source.original)) {
    throw new Error("The photo changed after upload.");
  }
  let target = await existingFile(directory, name);
  if (!target) {
    target = await directory.getFileHandle(name, { create: true });
    await writeFile(target, file);
  }
  const currentHandle = await source.parent.getFileHandle(source.handle.name);
  const current = await currentHandle.getFile();
  if (!await currentHandle.isSameEntry(source.handle)
      || current.lastModified !== file.lastModified
      || !await sameContents(current, await target.getFile())) {
    throw new Error("The original photo or destination changed. The original was kept.");
  }
  await source.parent.removeEntry(source.handle.name);
}

app.registerExtension({
  name: "PhotoOrganizer.Local",
  setup() {
    api.addEventListener("photo_organizer.preview_progress", showPreviewProgress);
    for (const event of ["execution_error", "execution_interrupted", "execution_success"]) {
      api.addEventListener(event, ({ detail }) => {
        const panels = runningPreviews.get(detail.prompt_id);
        if (event !== "execution_success") {
          for (const panel of panels?.values() ?? []) {
            panel.render("Preview stopped", "Run Preview again to process the folder.");
          }
        }
        runningPreviews.delete(detail.prompt_id);
      });
    }
    const queuePrompt = app.queuePrompt;
    app.queuePrompt = async function (...args) {
      for (const node of uploadingOrganizers) {
        if ((node.graph === app.graph || node.graph?.rootGraph === app.graph)
            && node.mode !== modeNever && node.mode !== modeBypass) {
          notify("info", "Photo upload still in progress", "Wait for Ready to preview, then queue the workflow.");
          return false;
        }
      }
      for (const node of app.graph?.findNodesByType?.(organizerType) ?? []) syncVisionLoaders(node);
      return queuePrompt.apply(this, args);
    };
  },
  loadedGraphNode(node) {
    if ((node.comfyClass ?? node.type) === organizerType) queueMicrotask(() => syncVisionLoaders(node));
  },
  nodeCreated(node) {
    const type = node.comfyClass ?? node.type;
    if (type === dinoLoaderType) {
      const mode = node.widgets?.find(widget => widget.name === "use_default_engine");
      const engine = node.widgets?.find(widget => widget.name === "engine");
      if (!mode || !engine) return;
      const sync = () => {
        engine.disabled = mode.value !== false;
        node.setDirtyCanvas?.(true, true);
      };
      const onChange = mode.callback;
      mode.callback = function (...args) {
        const result = onChange?.apply(this, args);
        sync();
        return result;
      };
      const onConfigure = node.onConfigure;
      node.onConfigure = function (...args) {
        const result = onConfigure?.apply(this, args);
        sync();
        return result;
      };
      sync();
      return;
    }
    if (type !== organizerType) return;
    const folder = node.widgets.find(widget => widget.name === "folder");
    const action = node.widgets.find(widget => widget.name === "action");
    const similarity = node.widgets.find(widget => widget.name === "similarity");
    const backend = node.widgets.find(widget => widget.name === "vision_backend");
    if (backend) {
      const onChange = backend.callback;
      backend.callback = function (...args) {
        const result = onChange?.apply(this, args);
        syncVisionLoaders(node);
        return result;
      };
    }
    const onConnectionsChange = node.onConnectionsChange;
    node.onConnectionsChange = function (...args) {
      const result = onConnectionsChange?.apply(this, args);
      queueMicrotask(() => syncVisionLoaders(this));
      return result;
    };
    let selection, preview, transferInProgress = false;

    function refreshFolderHint() {
      if (transferInProgress) return;
      const location = folder.value?.trim();
      if (!location) showProgress("Choose a folder", chooseFolderHint);
      else if (!selection && location.startsWith(`${uploadRoot}/`)) {
        showProgress("Choose the local folder again", chooseFolderHint);
      } else {
        showProgress("Ready to preview", "Press Run to review the groups.");
      }
    }

    const onFolderChange = folder.callback;
    folder.callback = function (...args) {
      const result = onFolderChange?.apply(this, args);
      refreshFolderHint();
      return result;
    };
    const onConfigure = node.onConfigure;
    node.onConfigure = function (...args) {
      const result = onConfigure?.apply(this, args);
      queueMicrotask(refreshFolderHint);
      return result;
    };

    async function cleanAppliedUpload() {
      try {
        await removeServerCopies(selection.id, selection.cleanupToken);
        selection.cleanupPending = false;
        if (folder.value === selection.destination) {
          folder.value = "";
          folder.callback?.("");
          node.setDirtyCanvas(true, true);
          app.graph.change();
        }
        return true;
      } catch (error) {
        showProgress("Server cleanup pending", "Click Apply groups on this computer again to retry.");
        notify("warn", "Local photos moved. Server cleanup pending.",
          `${error.message} Click Apply groups on this computer again to retry cleanup.`);
        return false;
      }
    }

    node.addWidget("button", "Choose local folder…", null, async () => {
      if (transferInProgress) return;
      if (!window.isSecureContext || typeof window.showDirectoryPicker !== "function") {
        notify("info", "Local folder access needs Chrome or Edge",
          "Open ComfyUI on localhost or over trusted HTTPS.");
        return;
      }
      transferInProgress = true;
      uploadingOrganizers.add(node);
      try {
        const directory = await window.showDirectoryPicker({ mode: "readwrite" });
        selection = undefined;
        preview = undefined;
        showProgress("Checking folder for images…", waitForUploadHint);
        const files = new Map();
        for await (const entry of photos(directory)) {
          files.set(entry.path, { ...entry, original: await entry.handle.getFile() });
        }
        if (!files.size) {
          showProgress("No new photos in this folder", chooseFolderHint);
          notify("info", "No new photos in this folder",
            "Choose a folder with photos outside By Theme. To regroup photos, choose a previous run folder inside By Theme.");
          return;
        }
        const { id, folder: destination, cleanup_token: cleanupToken } = await startUpload();
        showProgress(`Uploading to the server · 0 of ${files.size}`, waitForUploadHint, 0, files.size);
        let uploaded = 0;
        for (const { path, handle, original } of files.values()) {
          const subfolder = path.slice(0, path.lastIndexOf("/") + 1);
          await uploadPhoto(original, handle.name, subfolder ? destination + "/" + subfolder.slice(0, -1) : destination);
          uploaded++;
          showProgress(`Uploading to the server · ${uploaded} of ${files.size}`, waitForUploadHint, uploaded, files.size);
        }
        selection = { directory, files, id, destination, cleanupToken };
        folder.value = destination;
        folder.callback?.(destination);
        action.value = "Preview";
        action.callback?.("Preview");
        node.setDirtyCanvas(true, true);
        app.graph.change();
        showProgress(`${files.size} photos ready to preview`, "Upload complete. Press Run to review the groups.");
        notify("success", `Ready to preview ${files.size} photos`, "Queue the workflow, then review the groups.");
      } catch (error) {
        if (error.name !== "AbortError") {
          showProgress("Upload failed", "Choose a local folder to try again.");
          notify("error", "Could not prepare the local folder", error.message);
        }
      } finally {
        uploadingOrganizers.delete(node);
        transferInProgress = false;
      }
    }, { serialize: false });

    const onExecuted = node.onExecuted;
    node.onExecuted = function (output, ...args) {
      const plan = output?.photo_organizer_plan?.[0];
      if (selection && !selection.applied && selection.id === plan?.upload) preview = plan;
      return onExecuted?.call(this, output, ...args);
    };

    node.addWidget("button", "Apply groups on this computer", null, async () => {
      if (transferInProgress) {
        notify("info", "Local folder operation in progress", "Wait for the upload or move to finish.");
        return;
      }
      if (selection?.cleanupPending) {
        transferInProgress = true;
        try {
          showProgress("Removing temporary server copies…", "");
          if (await cleanAppliedUpload()) {
            showProgress("Server copies removed", chooseFolderHint);
            notify("success", "Server copies removed", "The temporary upload was deleted.");
          }
        } finally {
          transferInProgress = false;
        }
        return;
      }
      if (!selection || folder.value !== selection.destination) {
        notify("info", "Choose a local folder in this tab",
          "Use Choose local folder… to grant access to the originals, then queue Preview.");
        return;
      }
      if (selection.applied) {
        notify("info", "This local selection was already applied",
          "Choose the folder again to preview any photos still outside By Theme.");
        return;
      }
      const currentBackend = backend?.value ?? "CLIP ViT-H/14";
      const currentEngine = [dinoBackend, autoBackend].includes(currentBackend) ? selectedDinoEngine(node) : undefined;
      if (!preview || preview.similarity !== Number(similarity.value)
          || preview.vision_backend !== currentBackend
          || (currentEngine !== undefined && currentEngine !== preview.vision_engine)) {
        notify("info", "Preview the current selection first", "Queue Preview and wait for the contact sheet before applying groups.");
        return;
      }
      if (!preview.moves.length) {
        notify("info", "No photos to move", "Review the preview report for skipped files.");
        return;
      }
      transferInProgress = true;
      const plan = preview;
      try {
        verifyPlan(plan.moves, selection.files);
        const directory = selection.directory;
        if (await directory.requestPermission({ mode: "readwrite" }) !== "granted") {
          throw new Error("Write access to the folder is required.");
        }
        if (!window.confirm(`Move ${plan.moves.length} photos into By Theme inside "${directory.name}"?`)) return;
        const total = plan.moves.length;
        showProgress("Moving photos on this computer", `0 of ${total} moved`, 0, total);
        const byTheme = await directory.getDirectoryHandle(outputFolder, { create: true });
        const runName = new Date().toISOString().replaceAll(":", "-") + " " + crypto.randomUUID();
        const run = await byTheme.getDirectoryHandle(runName, { create: true });
        const manifest = await run.getFileHandle("move-plan.json", { create: true });
        await writeFile(manifest, JSON.stringify(plan.moves.map(({ from, to }) => ({
          from, to: `${outputFolder}/${runName}/${to}`,
        })), null, 2) + "\n");
        selection.applied = true;
        preview = undefined;
        let moved = 0;
        const errors = [];
        for (const move of plan.moves) {
          try {
            const [label, name] = move.to.split("/");
            const group = await run.getDirectoryHandle(label, { create: true });
            await movePhoto(selection.files.get(move.from), group, name);
            moved++;
          } catch (error) {
            errors.push(`${move.from} — ${error.message}`);
          }
          const failures = errors.length ? ` · ${errors.length} failed` : "";
          showProgress("Moving photos on this computer", `${moved} of ${total} moved${failures}`, moved + errors.length, total);
        }
        if (errors.length) {
          showProgress(`${moved} of ${total} photos moved`, "Some moves failed. The server copies are still available.");
          notify("warn", `Moved ${moved} of ${plan.moves.length} local photos`, errors[0]);
        } else {
          selection.cleanupPending = true;
          showProgress(`${moved} of ${total} photos moved`, "Removing the temporary server copies…", total, total);
          if (await cleanAppliedUpload()) {
            showProgress(`${moved} of ${total} photos moved · server copies removed`, chooseFolderHint);
            notify("success", `Moved ${moved} of ${plan.moves.length} local photos`,
              `${directory.name}/${outputFolder}/${runName} · server copies removed.`);
          }
        }
      } catch (error) {
        showProgress("Could not apply groups", error.message);
        notify("error", "Could not apply the local move plan", error.message);
      } finally {
        transferInProgress = false;
      }
    }, { serialize: false });
    const showProgress = addProgressPanel(node, "local_photo_transfer", "Local photo transfer");
    const showPreview = addProgressPanel(node, "photo_organizer_preview", "Photo preview progress", true);
    previewPanels.set(node, { folder, render: showPreview });
    refreshFolderHint();
  },
});
