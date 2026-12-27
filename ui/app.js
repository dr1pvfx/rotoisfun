"use strict";

const $ = id => document.getElementById(id);
const all = selector => [...document.querySelectorAll(selector)];
const click = (id, listener) => $(id).addEventListener("click", listener);
const clamp = (x, min, max) => Math.min(max, Math.max(min, x));
const round = x => Math.round(x * 100) / 100;
const copy = value => structuredClone(value);
const zero = () => [0, 0];
const add = ([x, y], [a, b]) => [x + a, y + b];
const sub = ([x, y], [a, b]) => [x - a, y - b];
const mul = ([x, y], t) => [t * x, t * y];
const lerp = (a, b, t) => add(a, mul(sub(b, a), t));
const dist = (a, b) => Math.hypot(...sub(a, b));
const point = (p, i = zero(), o = zero()) => ({ p, i, o });
const controls = (a, b) => [a.p, add(a.p, a.o), add(b.p, b.i), b.p];
const palette = ["#c5f47e", "#6fceff", "#ffae6e", "#db9dff", "#ff87a2", "#66eed2", "#f7de77"];

// Original 24-unit line icons. Paths are static, never read from a project.
const icons = {
  undo: "M9 5 3 11l6 6M3 11h11a6 6 0 0 1 6 6v2",
  redo: "M15 5l6 6-6 6m6-6H10a6 6 0 0 0-6 6v2",
  refresh: "M20 5v6h-6m6 0a8 8 0 1 0-1.6 6",
  keyboard:
    "M2 5h20v14H2zM5 9h.1m3.3 0h.1m3.3 0h.1m3.3 0h.1m3.3 0h.1M5 12h.1m3.3 0h.1m3.3 0h.1m3.3 0h.1m3.3 0h.1M8 15h8",
  notes: "M5 3h14v18H5zM8 8h8m-8 4h8m-8 4h4",
  globe: "M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M12 2c-6 5-6 15 0 20 6-5 6-15 0-20M2 12h20",
  save: "M4 3h12l5 5v13H3V3zM8 3v6h7V3M7 21v-8h10v8",
  fit: "M4 10V4h6m4 0h6v6m0 4v6h-6m-4 0H4v-6",
  fitTime: "M3 4v16M21 4v16M6 12h12m-9-3-3 3 3 3m6-6 3 3-3 3",
  panel: "M3 4h18v16H3zM15 4v16",
  minus: "M5 12h14",
  plus: "M5 12h14m-7-7v14",
  spline: "M3 16h4v4H3zm14-12h4v4h-4zM5 16C5 6 15 18 19 8M3 8l4-4M2 5l4 4",
  ghosts: "M16 12a7 7 0 1 1-14 0 7 7 0 1 1 14 0zM17 5a7 7 0 0 1 0 14M13 8q-4 4 0 8",
  tint: "M12 2C11 4 5 11 5 15a7 7 0 1 0 14 0c0-4-6-11-7-13zm-3 13q0 3 3 3",
  select: "M4 3l16 9-7 1.5L9 20zM13 14l5 6",
  pen: "M3 3l5 14 8 1 2-2-1-8zM3 3l7 7m3 1.5a1.5 1.5 0 1 1-3 0 1.5 1.5 0 1 1 3 0zm1 9.5 7-7",
  transform: "M3 3h4v4H3zm14 0h4v4h-4zM3 17h4v4H3zm14 0h4v4h-4zM5 7v10M7 5h10M19 7v10M7 19h10",
  ellipse: "M21 12a9 8 0 1 1-18 0 9 8 0 1 1 18 0z",
  rect: "M3 5h18v14H3z",
  hand: "M7 12V6a1.6 1.6 0 0 1 3.2 0v5-7a1.6 1.6 0 0 1 3.2 0v7-6a1.6 1.6 0 0 1 3.2 0v6-3a1.6 1.6 0 0 1 3.2 0v7a7 7 0 0 1-7 7h-1c-4 0-5-3-9-9q-1-3 2-2l2.2 2z",
  play: "M6 4l13 8-13 8z",
  pause: "M6 5h4v14H6zm8 0h4v14h-4z",
  first: "M5 5v14m14-14L9 12l10 7z",
  last: "M19 5v14M5 5l10 7-10 7z",
  prev: "M15 5l-7 7 7 7",
  next: "M9 5l7 7-7 7",
  key: "M12 3l9 9-9 9-9-9z",
  prevKey: "M4 5v14M14 5l7 7-7 7-7-7z",
  nextKey: "M20 5v14M10 5l7 7-7 7-7-7z",
  removeKey: "M12 3l9 9-9 9-9-9zM9 12h6",
  up: "M5 15l7-7 7 7",
  down: "M5 9l7 7 7-7",
  copy: "M8 8h13v13H8zM3 16V3h13",
  trash: "M3 6h18M9 6V3h6v3m-10 0 1 15h12l1-15M10 10v7m4-7v7",
  eye: "M2 12q10-15 20 0-10 15-20 0zm13 0a3 3 0 1 1-6 0 3 3 0 1 1 6 0z",
  off: "M2 3l19 18M6 7q-2 2-4 5 5 8 13 7m4-3 3-4Q17 4 10 5",
  lock: "M5 10h14v11H5zM8 10V7a4 4 0 1 1 8 0v3m-4 5v2",
  unlock: "M5 10h14v11H5zM8 10V7a4 4 0 1 1 8 0",
  corner: "M3 19 12 5l9 14",
  curve: "M3 19C3 1 21 1 21 19M7 5h10",
  close: "M6 6l12 12M6 18 18 6",
};
function icon(el, id) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  const path = document.createElementNS(svg.namespaceURI, "path");
  for (const [k, v] of Object.entries({
    viewBox: "0 0 24 24",
    fill: ["play", "pause"].includes(id) ? "currentColor" : "none",
    stroke: "currentColor",
    "stroke-width": 1.75,
    "stroke-linecap": "round",
    "stroke-linejoin": "round",
    "aria-hidden": "true",
  }))
    svg.setAttribute(k, v);
  path.setAttribute("d", icons[id]);
  svg.append(path);
  el.querySelector("svg")?.remove();
  el.prepend(svg);
  if (!el.textContent && el.title) el.setAttribute("aria-label", el.title);
}
all("[data-icon]").forEach(el => icon(el, el.dataset.icon));
const canvas = $("canvas"),
  ctx = canvas.getContext("2d");
const ruler = $("ruler"),
  tc = ruler.getContext("2d");
const modal = $("modal");
let project,
  frame,
  selected,
  vertices = new Set(),
  locked = new Set();
let tool = "select",
  view = "overlay",
  review = "",
  lines = true,
  tint = true,
  ghosts = false;
let copiedKey;
let drag,
  draft = [],
  cursor,
  playing,
  saving;
let zoom = 1,
  pan = zero(),
  autoFit = true,
  origin;
let dirty = false,
  history = [],
  future = [],
  toastTimer;
let timelineStart,
  timelineEnd,
  scrollRow = 0;
const shape = () => project.shapes.find(s => s.id === selected);
const editable = () => !!shape() && !locked.has(selected);
const rasters = () => project.rasters || [];
const active = s => s.enabled && (s.start == null || s.start <= frame) && (s.end == null || s.end >= frame);
const color = s => palette[project.shapes.indexOf(s) % palette.length];
const toScreen = p => add(origin, mul(p, zoom));
const toWorld = p => mul(sub(p, origin), 1 / zoom);
const mouse = e => {
  const box = e.currentTarget.getBoundingClientRect();
  return [e.clientX - box.left, e.clientY - box.top];
};
function toast(message) {
  clearTimeout(toastTimer);
  $("toast").textContent = message;
  $("toast").hidden = false;
  toastTimer = setTimeout(() => ($("toast").hidden = true), 3800);
}
function showModal(title, message, actions = {}) {
  stop();
  $("modalHeading").textContent = title;
  $("modalText").textContent = message;
  $("actions").replaceChildren();
  for (const [name, action] of Object.entries(actions)) {
    const button = document.createElement("button");
    button.textContent = name;
    button.onclick = () => {
      modal.close();
      action();
    };
    $("actions").append(button);
  }
  modal.showModal();
}
async function request(path, options) {
  const response = await fetch("./" + path, { cache: "no-store", ...options });
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw Object.assign(new Error(error.error || response.statusText), { status: response.status });
  }
  return response;
}
async function postJson(path, data) {
  const response = await request(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(data),
  });
  return response.json();
}
async function load() {
  stop();
  for (const el of all("header, main")) el.inert = true;
  try {
    const response = await request("project");
    project = await response.json();
    if (response.headers.get("X-Matchmove") === "available" && !$("hdriMatchmove")) {
      const option = new Option("Matchmove solve", "matchmove", true, true);
      option.id = "hdriMatchmove";
      $("hdriAlignment").prepend(option);
    }
  } catch (error) {
    showModal("Unable to load project", error.message, { Retry: load });
    if (project) for (const el of all("header, main")) el.inert = false;
    return;
  }
  for (const el of all("header, main")) el.inert = false;
  frame = clamp(frame ?? project.first, project.first, project.last);
  selected = shape()?.id ?? project.shapes.at(-1)?.id;
  vertices.clear();
  locked.clear();
  dirty = false;
  draft = [];
  drag = null;
  history = [];
  future = [];
  clearImages();
  const title = project.source?.split(/[\\/]/).pop() || "Untitled plate";
  document.title = title + " · rotoisfun";
  $("title").textContent = title;
  $("title").title = project.source || "No plate linked";
  $("brief").hidden = !project.brief;
  $("hdri").disabled = !project.source;
  $("hdri").title = project.source ? "Generate an HDRI from this plate" : "Link a plate to generate an HDRI";
  $("res").textContent = project.width + " × " + project.height;
  $("fps").textContent = round(project.fps) + " fps";
  $("frame").min = project.first;
  $("frame").max = project.last;
  scrollRow = 0;
  fitTime();
  setTool(project.shapes.length ? "select" : "pen");
  update();
}
async function save() {
  if (saving || drag || !project) return;
  if (draft.length) return toast("Close the spline with Enter or cancel with Esc before saving.");
  if (!dirty) return toast("No unsaved changes.");
  saving = true;
  stop();
  $("save").disabled = true;
  try {
    project = await postJson("project", project);
    dirty = false;
    toast("Saved revision " + project.revision);
  } catch (error) {
    showModal(
      error.status === 409 ? "This shot changed on disk" : "Save failed",
      error.message +
        "\n\nYour edits are still open. Download a local copy before reloading if you want to keep them.",
      { "Download .roto": download, "Discard & reload": load },
    );
  } finally {
    saving = false;
    $("save").disabled = false;
    update();
  }
}
function download() {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(project, null, 2)], { type: "application/json" }));
  a.download = "recovered.roto";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
}
click("brief", () => showModal("Shot brief", project.brief));
click("save", save);
click("reload", () => {
  if (saving || drag) return;
  if (dirty || draft.length)
    showModal("Reload from disk?", "Reloading will discard your unsaved edits.", {
      "Download .roto": download,
      "Discard & reload": load,
    });
  else load();
});
window.addEventListener("beforeunload", e => {
  if (dirty || draft.length) {
    e.preventDefault();
    e.returnValue = "";
  }
});

// Keep the request independent of later edits, including changes to the matte.
const hdriDialog = $("hdriDialog");
function hdriScreen(state) {
  const button = $("hdri");
  button.className = state;
  button.title = {
    settings: "Generate an HDRI from this plate",
    running: "Generating HDRI…",
    ready: "Review the latest HDRI",
    failed: "Review HDRI error",
  }[state];
  $("hdriForm").hidden = state === "running" || state === "ready";
  $("hdriRunning").hidden = state !== "running";
  $("hdriResult").hidden = state !== "ready";
  hdriDialog.scrollTop = 0;
}
function hdriFields() {
  const perspective = $("hdriProjection").value === "perspective";
  const multiple = +$("hdriFirst").value !== +$("hdriLast").value;
  const camera = $("hdriAlignment");
  camera.disabled = camera.closest("label").hidden = !perspective || (!multiple && !$("hdriMatchmove"));
  if ($("hdriMatchmove")) {
    camera.querySelector('[value="auto"]').disabled = !multiple;
    if (!multiple && camera.value === "auto") camera.value = "fixed";
  }
  $("hdriFov").disabled = $("hdriFov").closest("label").hidden = !perspective || camera.value === "matchmove";
  $("hdriBracket").hidden = !multiple;
  const expansion = $("hdriHighlights");
  expansion.disabled = multiple && !!$("hdriExposures").value.trim();
  const mode = expansion.disabled ? "bracket" : expansion.value;
  const width = $("hdriWidth");
  const pano = mode === "diffhdr" || mode === "prepare";
  if (pano && !width.disabled) {
    width.dataset.previous = width.value;
    width.value = "2048";
  } else if (!pano && width.disabled) width.value = width.dataset.previous;
  width.disabled = pano;
  $("hdriSubmit").textContent = mode === "prepare" ? "Prepare panorama" : "Generate HDRI";
  const hint = {
    diffhdr: "Estimate highlights in the SDR panorama using the configured CUDA worker.",
    prepare: "Save a 2:1 SDR panorama for DiffHDR on another machine.",
    bracket: "Use the supplied exposure offsets for this merge.",
    "": "An SDR plate cannot show the true intensity of clipped lights.",
  }[mode] ?? "Brighten near-white pixels manually. White surfaces can also brighten.";
  $("hdriExpansionHelp").textContent = hint + (pano ? " Partial coverage can bias the estimate." : "");
  $("hdriError").textContent = $("hdriSubmit").disabled ? "Save your edits before generating an HDRI." : "";
}
function hdriRange(current) {
  $("hdriFirst").value = current ? frame : project.first;
  $("hdriLast").value = current ? frame : project.last;
  hdriFields();
}
function configureHdri() {
  const failure = $("hdri").classList.contains("failed") && $("hdriError").textContent;
  const holdout = $("hdriHoldout"), previous = holdout.value;
  holdout.replaceChildren(new Option("None", ""));
  if (project.shapes.length || rasters().length) {
    for (const option of $("plane").options) holdout.append(option.cloneNode(true));
    if ([...holdout.options].some(o => o.value === previous)) holdout.value = previous;
  }
  for (const input of [$("hdriFirst"), $("hdriLast")]) {
    input.min = project.first;
    input.max = project.last;
  }
  if (!$("hdriFirst").value) hdriRange(false);
  $("hdriRevision").textContent = "rev " + project.revision;
  $("hdriSubmit").disabled = dirty || !!draft.length || !!saving;
  hdriFields();
  if (failure && !$("hdriSubmit").disabled) $("hdriError").textContent = failure;
  hdriScreen("settings");
}
click("hdri", () => {
  if (drag || saving) return;
  stop();
  if (!$("hdriForm").hidden) configureHdri();
  hdriDialog.showModal();
});
click("hdriClose", () => hdriDialog.close());
click("hdriDismiss", () => hdriDialog.close());
click("hdriCurrent", () => hdriRange(true));
click("hdriAll", () => hdriRange(false));
click("hdriConfigure", configureHdri);
const hdriViews = all("#hdriViews button");
function showHdriView(selected) {
  for (const button of hdriViews) {
    const active = selected === button;
    $(button.getAttribute("aria-controls")).hidden = !active;
    button.classList.toggle("on", active);
    button.setAttribute("aria-pressed", active);
  }
  $("hdriLegend").textContent = selected.title;
}
for (const button of hdriViews) button.onclick = () => showHdriView(button);
function hdriPaths({ output, environment, diffhdr_input }, prepare) {
  const folder = output + (output.includes("\\") ? "\\" : "/");
  const file = $("hdriFile");
  $("hdriPrepared").hidden = !prepare || !diffhdr_input;
  file.value = $("hdriPrepared").hidden ? "exr" : "png";
  file.onchange = () => {
    $("hdriPath").textContent = folder + (file.value === "png" ? diffhdr_input : environment);
  };
  file.onchange();
}
click("hdriCopy", async () => {
  try {
    await navigator.clipboard.writeText($("hdriPath").textContent);
    $("hdriCopyText").textContent = "Copied";
    setTimeout(() => ($("hdriCopyText").textContent = "Copy path"), 1600);
  } catch {
    window.getSelection().selectAllChildren($("hdriPath"));
  }
});
for (const id of ["hdriFirst", "hdriLast", "hdriProjection", "hdriAlignment", "hdriHighlights"])
  $(id).onchange = hdriFields;
$("hdriExposures").oninput = hdriFields;
$("hdriForm").onsubmit = async e => {
  e.preventDefault();
  if ($("hdriSubmit").disabled || !project.source || dirty || draft.length || saving) return;
  const first = +$("hdriFirst").value, last = +$("hdriLast").value;
  const params = {
    revision: project.revision,
    first, last,
    width: +$("hdriWidth").value,
    projection: $("hdriProjection").value,
    alignment: $("hdriAlignment").disabled ? "fixed" : $("hdriAlignment").value,
    fov: $("hdriFov").disabled ? undefined : +$("hdriFov").value,
    holdout: $("hdriHoldout").value || undefined,
    fill: $("hdriFill").value,
    assess: $("hdriAssess").checked,
  };
  const error = $("hdriError");
  if (last < first) return (error.textContent = "Last frame must follow the first.");
  const ev = $("hdriExposures").value.trim().replaceAll("−", "-");
  if (ev && first !== last) {
    const values = ev.split(",").map(s => s.trim() ? Number(s) : NaN);
    if (values.length !== last - first + 1 || values.some(n => !Number.isFinite(n) || Math.abs(n) > 24))
      return (error.textContent = "Enter " + (last - first + 1) + " comma-separated values from −24 to +24 EV.");
    params.exposures = values;
  } else {
    const mode = $("hdriHighlights").value;
    if (mode === "diffhdr" || mode === "prepare") params.sdr_expansion = mode;
    else if (mode) params.highlight_stops = +mode;
  }
  const prepare = params.sdr_expansion === "prepare";
  $("hdriSubmit").disabled = true;
  $("hdriRevision").textContent = "rev " + params.revision + " · " + (first === last ? first : first + "–" + last);
  hdriScreen("running");
  hdriDialog.close();
  toast(prepare ? "Preparing panorama for DiffHDR." : "Generating HDRI. Keep editing while it runs.");
  try {
    const result = await postJson("hdri", params);
    $("hdriPreview").src = result.preview_data;
    $("hdriSpheres").src = result.lighting_data;
    $("hdriMask").src = result.coverage_data;
    $("hdriEstimates").hidden = !result.expansion_data;
    if (result.expansion_data) $("hdriExpansionMask").src = result.expansion_data;
    else $("hdriExpansionMask").removeAttribute("src");
    showHdriView($("hdriImage"));
    $("hdriCoverage").textContent = round(result.coverage * 100) + "% observed";
    const kinds = { sdr_estimate: "SDR estimate", exposure_merge: "Exposure merge", diffhdr: "DiffHDR",
      hdr_display: "Display HDR", scene: "Scene linear" };
    $("hdriKind").textContent = (kinds[result.kind] || result.kind) + " · " + result.width + " × " + result.height;
    if (result.alignment === "matchmove") $("hdriKind").textContent += " · Matchmove solve";
    $("hdriWarnings").replaceChildren(...result.warnings.map(text => {
      const li = document.createElement("li");
      li.textContent = text;
      return li;
    }));
    $("hdriAssessment").hidden = !result.roto_assessment;
    hdriPaths(result, prepare);
    hdriScreen("ready");
    if (!hdriDialog.open) toast(prepare ? "Panorama ready. Open HDRI for the GPU input path."
      : "HDRI ready. Open HDRI to review coverage.");
  } catch (failure) {
    error.textContent = failure.message;
    hdriScreen("failed");
    if (hdriDialog.open) configureHdri();
    else toast("Generation failed. Open HDRI for details.");
  }
};

// Share untouched animation data between undo steps. One knot drag copies
// only one key, even if a shot contains thousands of tracked frames.
function snapshot() {
  return { shapes: project.shapes.slice(), rasters: rasters().slice(), selected, locked: new Set(locked) };
}
function writable(target, topology = false) {
  if (!target) return;
  const list = target.keys ? project.shapes : rasters();
  const i = list.indexOf(target);
  if (i < 0) throw new Error("Cannot edit a stale shape");
  const next = { ...target };
  if (target.keys) {
    next.keys = topology ? copy(target.keys) : { ...target.keys };
    if (!topology && next.keys[frame]) next.keys[frame] = copy(next.keys[frame]);
  }
  list[i] = next;
  return next;
}
function commit(before) {
  history.push(before);
  if (history.length > 64) history.shift();
  future = [];
  dirty = true;
  update();
}
function edit(apply, target = shape(), topology = false) {
  if (saving || drag) return;
  stop();
  const before = snapshot();
  apply(writable(target, topology));
  commit(before);
}
function restore(from, to) {
  if (saving || drag) return;
  stop();
  if (draft.length) {
    if (from === history) draft.pop();
    update();
    return;
  }
  if (!from.length) return;
  to.push(snapshot());
  const state = from.pop();
  project.shapes = state.shapes;
  if (project.rasters) project.rasters = state.rasters;
  selected = state.selected;
  locked = state.locked;
  vertices.clear();
  dirty = true;
  update();
}
click("undo", () => restore(history, future));
click("redo", () => restore(future, history));

const frameIndices = new WeakMap();
function times(s) {
  let list = frameIndices.get(s.keys);
  if (!list) {
    list = Object.keys(s.keys)
      .map(Number)
      .sort((a, b) => a - b);
    frameIndices.set(s.keys, list);
  }
  return list;
}
function sample(s, t = frame) {
  if (s.keys[t]) return s.keys[t];
  const frames = times(s);
  let lo = 0,
    hi = frames.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (frames[mid] < t) lo = mid + 1;
    else hi = mid;
  }
  const a = frames[lo - 1] ?? frames[0];
  const b = frames[lo] ?? frames.at(-1);
  const left = s.keys[a],
    right = s.keys[b];
  if (a === b || left.hold) return left;
  const u = (t - a) / (b - a);
  return {
    ...left,
    opacity: left.opacity * (1 - u) + right.opacity * u,
    feather: left.feather * (1 - u) + right.feather * u,
    points: left.points.map((pt, j) => {
      const q = right.points[j];
      return point(...["p", "i", "o"].map(k => lerp(pt[k], q[k], u)));
    }),
  };
}
function ensureKey(s) {
  if (!s.keys[frame]) {
    s.keys[frame] = copy(sample(s));
    frameIndices.delete(s.keys);
  }
  return s.keys[frame];
}
function setKey(remove) {
  if (!editable()) return;
  const s = shape();
  if (remove) {
    if (!s.keys[frame]) return;
    if (times(s).length === 1) return toast("A shape needs at least one key.");
    edit(next => delete next.keys[frame]);
  } else if (!s.keys[frame]) edit(ensureKey);
}
function copyKey() {
  if (!shape()) return;
  copiedKey = copy(sample(shape()));
  toast("Copied the pose at frame " + frame + ".");
}
function pasteKey() {
  if (!editable() || !copiedKey) return;
  if (sample(shape()).points.length !== copiedKey.points.length)
    return toast("Choose a spline with " + copiedKey.points.length + " points.");
  edit(s => (s.keys[frame] = copy(copiedKey)));
}
click("key", () => setKey(!!shape()?.keys[frame]));
click("addKey", () => setKey(false));
click("removeKey", () => setKey(true));
function select(id) {
  selected = id;
  vertices.clear();
}
function unique(base) {
  let n = 1;
  const names = new Set([...project.shapes, ...rasters()].map(s => s.id));
  const prefix = [...base].slice(0, 118).join("");
  while (names.has(prefix + " " + n)) n++;
  return prefix + " " + n;
}
function create(points) {
  const id = unique({ rect: "Rectangle", ellipse: "Ellipse" }[tool] || "Spline");
  const channel = shape()?.channel || "main";
  edit(() => {
    project.shapes.push({
      id,
      channel,
      mode: "add",
      enabled: true,
      start: null,
      end: null,
      keys: { [frame]: { points, opacity: 1, feather: 0, hold: false } },
    });
    select(id);
    draft = [];
    scrollRow = 0;
  });
  setTool("select");
}
function duplicate() {
  if (!shape()) return;
  const clone = copy(shape());
  clone.id = unique(clone.id);
  edit(() => {
    project.shapes.splice(project.shapes.indexOf(shape()) + 1, 0, clone);
    select(clone.id);
  });
}
function removeShape() {
  if (!editable()) return;
  const index = project.shapes.indexOf(shape());
  edit(() => {
    project.shapes.splice(index, 1);
    select(project.shapes[Math.min(index, project.shapes.length - 1)]?.id);
  });
}
function moveLayer(direction) {
  const i = project.shapes.indexOf(shape());
  const list = project.shapes;
  if (i < 0 || !list[i + direction]) return;
  edit(() => ([list[i], list[i + direction]] = [list[i + direction], list[i]]));
}
click("copy", duplicate);
click("delete", removeShape);
click("up", () => moveLayer(1));
click("down", () => moveLayer(-1));

function layerButton(action, glyph, hint, text) {
  const button = document.createElement("button");
  button.onclick = e => {
    e.stopPropagation();
    action();
  };
  button.title = hint;
  if (text) button.textContent = text;
  if (!glyph) button.className = "shape-name";
  if (glyph) icon(button, glyph);
  return button;
}
function layers() {
  const list = $("layers");
  const offset = list.scrollTop;
  list.replaceChildren();
  $("channels").replaceChildren();
  const items = [...rasters(), ...project.shapes].reverse();
  $("count").textContent = items.length;
  if (!items.length) {
    const prompt = document.createElement("div");
    prompt.className = "empty-stack";
    prompt.append(
      layerButton(() => setTool("pen"), "pen", "Draw Bézier", "Draw a spline"),
      "Click for corners or drag for smooth points. Click the first point to close.",
    );
    list.append(prompt);
  }
  const plane = $("plane").value;
  const channels = new Set(items.map(s => s.channel));
  $("plane").replaceChildren(new Option("Alpha", "alpha"));
  for (const channel of channels) {
    $("channels").append(new Option(channel));
    $("plane").append(new Option(channel, channel));
  }
  $("plane").value = channels.has(plane) ? plane : "alpha";
  for (const s of items) {
    const row = document.createElement("div");
    row.className = "row" + (s.id === selected ? " selected" : "") + (!s.enabled ? " disabled" : "");
    const bar = document.createElement("span");
    bar.className = "swatch";
    bar.style.background = s.keys ? color(s) : "#b2b6bf";
    const op = document.createElement("span");
    op.className = "operation";
    op.textContent = { add: "+", subtract: "−", intersect: "∩", xor: "⊕" }[s.mode];
    op.title = s.mode + " · " + s.channel;
    row.append(
      bar,
      layerButton(
        () => edit(next => (next.enabled = !s.enabled), s),
        s.enabled ? "eye" : "off",
        (s.enabled ? "Disable " : "Enable ") + s.id,
      ),
    );
    const choose = () => {
      if (!s.keys)
        return showModal(
          s.id + " · raster",
          s.source +
            "\nFrames " +
            s.first +
            "–" +
            s.last +
            "\n" +
            s.component +
            " → " +
            s.channel +
            " (" +
            s.mode +
            ")\n\nVisible in the saved matte. Use the CLI or MCP to edit this input.",
        );
      if (draft.length) return toast("Finish or cancel the open spline first.");
      select(s.id);
      setTool("select");
      update();
    };
    row.onclick = choose;
    row.append(layerButton(choose, null, s.id + " · " + s.channel, s.id), op);
    if (s.keys)
      row.append(
        layerButton(
          () => {
            if (locked.has(s.id)) locked.delete(s.id);
            else locked.add(s.id);
            update();
          },
          locked.has(s.id) ? "lock" : "unlock",
          "Toggle edit lock in this tab",
        ),
      );
    else row.append(layerButton(choose, "tint", "Raster input"));
    list.append(row);
  }
  list.scrollTop = offset;
}
function bounds(points) {
  const xs = points.map(pt => pt.p[0]),
    ys = points.map(pt => pt.p[1]);
  const a = [Math.min(...xs), Math.min(...ys)],
    b = [Math.max(...xs), Math.max(...ys)];
  return { a, b, center: lerp(a, b, 0.5) };
}
const chosen = points => (vertices.size ? points.filter((_, n) => vertices.has(n)) : points);
function inspector() {
  const s = shape();
  const i = project.shapes.indexOf(s);
  $("up").disabled = !editable() || i === project.shapes.length - 1;
  $("down").disabled = !editable() || i <= 0;
  $("copy").disabled = $("prevKey").disabled = $("nextKey").disabled = !s;
  $("delete").disabled = $("key").disabled = !editable();
  $("key").classList.toggle("on", !!s?.keys[frame]);
  $("empty").hidden = !!s;
  $("fields").hidden = !s;
  $("summary").textContent = "";
  if (!s) return;
  const key = sample(s);
  const pts = key.points;
  $("summary").textContent = pts.length + " pts · " + times(s).length + " keys";
  all("#fields input, #fields select, #fields button").forEach(el => (el.disabled = !editable()));
  $("addKey").disabled ||= !!s.keys[frame];
  $("removeKey").disabled ||= !s.keys[frame] || times(s).length <= 1;
  $("keyState").textContent = (s.keys[frame] ? "◆ Key " : "◇ Frame ") + frame;
  $("name").value = s.id;
  for (const id of ["channel", "mode", "start", "end"]) $(id).value = s[id] ?? "";
  $("start").placeholder = project.first;
  $("end").placeholder = project.last;
  $("mix").value = $("opacity").value = round(key.opacity * 100);
  $("feather").value = round(key.feather);
  $("hold").value = key.hold ? "hold" : "linear";
  $("xyTitle").textContent = !vertices.size
    ? "Shape center"
    : vertices.size === 1
      ? "Point " + ([...vertices][0] + 1)
      : vertices.size + " points";
  const [x, y] = bounds(chosen(pts)).center;
  $("x").value = round(x);
  $("y").value = round(y);
}
function update() {
  if (!project) return;
  $("dirty").hidden = !dirty && !draft.length;
  $("undo").disabled = !history.length && !draft.length;
  $("redo").disabled = !future.length || !!draft.length;
  $("revision").textContent = "rev " + project.revision;
  layers();
  tick();
}
function tick() {
  $("frame").value = frame;
  inspector();
  draw();
  timeline();
}
function change(id, callback) {
  $(id).onchange = e => {
    if (!editable() || saving || drag) return inspector();
    const el = e.currentTarget;
    const value = el.type === "number" && el.value !== "" ? +el.value : el.value.trim();
    const s = shape();
    const apply = callback(s, value);
    if (apply) edit(apply);
    else inspector();
  };
}
change("name", (s, id) => {
  if (
    !id ||
    [...id].length > 128 ||
    /[\u0000-\u001f\u007f-\u009f]/.test(id) ||
    [...project.shapes, ...rasters()].some(other => other !== s && other.id === id)
  )
    return toast("Choose a unique name of 1–128 characters.");
  return next => (selected = next.id = id);
});
change("channel", (s, id) => {
  if (!/^[a-z_]\w{0,239}$/i.test(id) || id.toLowerCase() === "alpha")
    return toast("Use an identifier like body_1. Alpha is reserved.");
  return next => (next.channel = id);
});
change("mode", (_, mode) => next => (next.mode = mode));
for (const id of ["start", "end"])
  change(id, (s, n) => {
    if (
      n !== "" &&
      (!Number.isInteger(n) ||
        n < project.first ||
        n > project.last ||
        (id === "start" ? n > (s.end ?? project.last) : n < (s.start ?? project.first)))
    )
      return toast("Set an ordered range inside the shot.");
    return next => (next[id] = n === "" ? null : n);
  });
change("hold", (_, value) => s => (ensureKey(s).hold = value === "hold"));
change("feather", (_, value) => s => (ensureKey(s).feather = clamp(+value, 0, 4096)));
for (const id of ["mix", "opacity"])
  change(id, (_, value) => s => (ensureKey(s).opacity = clamp(+value / 100, 0, 1)));
$("mix").oninput = () => ($("opacity").value = $("mix").value);
for (const [d, id] of ["x", "y"].entries())
  change(id, (_, value) => {
    if (value === "" || Math.abs(value) > 1e6) return;
    return s => {
      const pts = chosen(ensureKey(s).points),
        delta = value - bounds(pts).center[d];
      pts.forEach(pt => (pt.p[d] += delta));
    };
  });
function smooth(curved) {
  if (!editable()) return;
  edit(() => {
    const pts = ensureKey(shape()).points;
    for (const [n, pt] of pts.entries()) {
      if (vertices.size && !vertices.has(n)) continue;
      const prev = pts[(n + pts.length - 1) % pts.length],
        next = pts[(n + 1) % pts.length];
      pt.o = curved ? mul(sub(next.p, prev.p), 1 / 6) : zero();
      pt.i = mul(pt.o, -1);
    }
  });
}
click("smooth", () => smooth(true));
click("corner", () => smooth(false));
function deletePoints() {
  if (!editable()) return;
  if (!vertices.size) return removeShape();
  if (sample(shape()).points.length - vertices.size < 3)
    return toast("Keep at least three points or delete the shape in the layer list.");
  edit(
    () => {
      for (const key of Object.values(shape().keys))
        key.points = key.points.filter((_, n) => !vertices.has(n));
      vertices.clear();
    },
    shape(),
    true,
  );
}
function splitSegment(a, b, t) {
  const [p, i, o, q] = controls(a, b);
  const x = lerp(p, i, t),
    y = lerp(i, o, t),
    z = lerp(o, q, t);
  const u = lerp(x, y, t),
    v = lerp(y, z, t),
    center = lerp(u, v, t);
  return { x, z, center, knot: point(center, sub(u, center), sub(v, center)) };
}
// The same curve parameter on every key preserves the motion and silhouette.
canvas.ondblclick = e => {
  if (tool !== "select" || !editable() || !visible(shape()) || !lines || view === "plate") return;
  const pts = sample(shape()).points,
    pos = mouse(e);
  let nearest = 10,
    segment,
    t;
  if (pts.some(pt => dist(toScreen(pt.p), pos) < 6)) return;
  for (const [n, a] of pts.entries()) {
    const b = pts[(n + 1) % pts.length];
    const distance = u => dist(pos, toScreen(splitSegment(a, b, u).center));
    const steps = 32;
    for (let j = 0; j <= steps; j++) {
      let u = j / steps;
      if (
        distance(u) >
        nearest + ((dist(a.p, b.p) + Math.hypot(...a.o) + Math.hypot(...b.i)) * zoom * 3) / steps
      )
        continue;
      for (let h = 1 / (steps * 2); h > 1e-7; h /= 2) {
        const left = Math.max(0, u - h),
          right = Math.min(1, u + h);
        u = [left, u, right].reduce((x, y) => (distance(x) < distance(y) ? x : y));
      }
      if (distance(u) < nearest) {
        nearest = distance(u);
        segment = n;
        t = u;
      }
    }
  }
  if (segment == null) return;
  if (pts.length >= 4096) return toast("This spline has reached the point limit.");
  edit(
    () => {
      for (const key of Object.values(shape().keys)) {
        const a = key.points[segment],
          b = key.points[(segment + 1) % key.points.length];
        const { x, z, knot } = splitSegment(a, b, t);
        a.o = sub(x, a.p);
        b.i = sub(z, b.p);
        key.points.splice(segment + 1, 0, knot);
      }
      vertices = new Set([segment + 1]);
    },
    shape(),
    true,
  );
};

// Bound both the decoded frame cache and pending work on rapid scrubs.
const images = new Map(),
  pending = new Map();
let wanted, failed;
function clearImages() {
  pending.forEach(ctrl => ctrl.abort());
  images.forEach(image => image.close());
  pending.clear();
  images.clear();
  failed = wanted = undefined;
}
const capacity = () => clamp(Math.floor((96 * 1024 ** 2) / (project.width * project.height * 4)), 1, 24);
function frameURL(t) {
  if (view === "matte") {
    if (dirty || drag?.changed) return null;
    const channel = $("plane").value || "alpha";
    const path = `matte/${t}?rev=${project.revision}&channel=${channel}`;
    return review ? path + "&view=" + review : path;
  }
  return project.source ? "frame/" + t : null;
}
function fetchFrame(path) {
  if (!path || pending.has(path) || images.has(path) || failed === path || pending.size >= 2) return;
  const ctrl = new AbortController();
  pending.set(path, ctrl);
  request(path, { signal: ctrl.signal })
    .then(r => r.blob())
    .then(blob => createImageBitmap(blob))
    .then(image => {
      if (ctrl.signal.aborted) return image.close();
      images.set(path, image);
      while (images.size > capacity()) {
        const remove = [...images.keys()].find(key => key !== wanted);
        images.get(remove).close();
        images.delete(remove);
      }
    })
    .catch(error => {
      if (!ctrl.signal.aborted && wanted === path) {
        failed = path;
        toast(error.message);
      }
    })
    .finally(() => {
      if (ctrl.signal.aborted) return;
      pending.delete(path);
      if (wanted === path || (wanted && !images.has(wanted))) draw();
    });
}
function size(el, c) {
  const scale = window.devicePixelRatio || 1;
  const w = el.clientWidth,
    h = el.clientHeight;
  const width = Math.round(w * scale),
    height = Math.round(h * scale);
  if (el.width !== width || el.height !== height) {
    el.width = width;
    el.height = height;
  }
  c.setTransform(scale, 0, 0, scale, 0, 0);
  c.clearRect(0, 0, w, h);
  return [w, h];
}
function path(points, closed = true) {
  const p = new Path2D();
  p.moveTo(...toScreen(points[0].p));
  for (let j = 0; j < points.length - (closed ? 0 : 1); j++) {
    const [, a, b, q] = controls(points[j], points[(j + 1) % points.length]);
    p.bezierCurveTo(...toScreen(a), ...toScreen(b), ...toScreen(q));
  }
  if (closed) p.closePath();
  return p;
}
function line(a, b, ink, width = 1) {
  ctx.beginPath();
  ctx.moveTo(...a);
  ctx.lineTo(...b);
  ctx.strokeStyle = ink;
  ctx.lineWidth = width;
  ctx.stroke();
}
function knot([x, y], ink, radius, circle = false) {
  ctx.beginPath();
  if (circle) ctx.arc(x, y, radius, 0, Math.PI * 2);
  else ctx.rect(x - radius, y - radius, radius * 2, radius * 2);
  ctx.lineWidth = 1;
  ctx.strokeStyle = "#141419";
  ctx.fillStyle = ink;
  ctx.fill();
  ctx.stroke();
}
function handles(pt, ink) {
  for (const dir of ["i", "o"]) {
    if (Math.hypot(...pt[dir]) * zoom < 2) continue;
    const pos = toScreen(add(pt.p, pt[dir]));
    line(toScreen(pt.p), pos, ink);
    knot(pos, "white", 3.4, true);
  }
}
function box(points) {
  const { a, b } = bounds(points);
  const corners = [a, [b[0], a[1]], b, [a[0], b[1]]].map(toScreen);
  const mid = lerp(corners[0], corners[1], 0.5);
  return { corners, mid, rotation: sub(mid, [0, 24]) };
}
function drawShape(points, ink, focus, opacity, closed = true) {
  const p = path(points, closed);
  ctx.lineJoin = "round";
  if (closed && tint && view === "overlay") {
    ctx.fillStyle = ink;
    ctx.globalAlpha = (focus ? 0.13 : 0.055) * opacity;
    ctx.fill(p, "evenodd");
    ctx.globalAlpha = 1;
  }
  ctx.strokeStyle = "#0008";
  ctx.lineWidth = focus ? 3 : 2;
  ctx.stroke(p);
  ctx.strokeStyle = ink;
  ctx.lineWidth = focus ? 1.5 : 1;
  ctx.stroke(p);
  if (!focus || playing) return;
  if (tool === "transform") {
    const { corners, mid, rotation } = box(points);
    ctx.setLineDash([4, 3]);
    corners.forEach((corner, i) => line(corner, corners[(i + 1) % 4], "white"));
    ctx.setLineDash([]);
    line(mid, rotation, "white");
    knot(rotation, ink, 5, true);
    corners.forEach(c => knot(c, "white", 4));
  } else {
    points.forEach((pt, i) => {
      if (closed ? vertices.has(i) : i === points.length - 1) handles(pt, ink);
    });
    points.forEach((pt, i) =>
      knot(toScreen(pt.p), vertices.has(i) ? "white" : ink, !closed && i === 0 ? 5 : 3.5, !closed && i === 0),
    );
  }
}
function drawGhosts(s) {
  const keys = times(s);
  const poses = [
    [keys.findLast(k => k < frame), "#78caff"],
    [keys.find(k => k > frame), "#ffad69"],
  ];
  ctx.save();
  ctx.lineWidth = 1.5;
  ctx.setLineDash([5, 4]);
  for (const [t, ink] of poses) {
    if (t == null) continue;
    ctx.strokeStyle = ink;
    ctx.stroke(path(s.keys[t].points));
  }
  ctx.restore();
}
const buffer = document.createElement("canvas");
const visible = s =>
  active(s) && (view !== "matte" || $("plane").value === "alpha" || $("plane").value === s.channel);
function vectorMatte(w, h) {
  // Fast, editable draft only. Saved alpha is provided by the Rust compositor.
  if (buffer.width !== w || buffer.height !== h) {
    buffer.width = w;
    buffer.height = h;
  }
  const c = buffer.getContext("2d");
  const groups = new Map();
  for (const s of project.shapes.filter(visible)) {
    if (!groups.has(s.channel)) groups.set(s.channel, []);
    groups.get(s.channel).push(s);
  }
  for (const shapes of groups.values()) {
    c.clearRect(0, 0, w, h);
    for (const s of shapes) {
      const key = sample(s);
      c.fillStyle = "white";
      c.globalCompositeOperation = {
        add: "source-over",
        subtract: "destination-out",
        intersect: "destination-in",
        xor: "xor",
      }[s.mode];
      c.filter = key.feather > 0 ? "blur(" + clamp(key.feather * zoom * 0.25, 0, 100) + "px)" : "none";
      c.globalAlpha = key.opacity;
      c.fill(path(key.points), "evenodd");
    }
    ctx.drawImage(buffer, 0, 0);
  }
}
function draw() {
  if (!project) return;
  const [w, h] = size(canvas, ctx);
  if (autoFit) {
    zoom = Math.max(0.001, Math.min((w - 94) / project.width, (h - 40) / project.height));
    pan = zero();
  }
  const width = project.width * zoom,
    height = project.height * zoom;
  origin = add([(w + 50 - width) / 2, (h - height) / 2], pan);
  $("zoom").textContent = Math.round(zoom * 1000) / 10 + "%";
  const preview = view === "matte" && (dirty || drag?.changed);
  const path = frameURL(frame);
  if (wanted !== path) failed = undefined;
  wanted = path;
  fetchFrame(wanted);
  if (playing && capacity() > 1) fetchFrame(frameURL(frame < project.last ? frame + 1 : project.first));
  const image = images.get(path);
  const state = preview
    ? review
      ? "Vector draft · save for matte QC"
      : rasters().length
        ? "Vector draft · save to include rasters"
        : "Vector draft · save for final alpha"
    : !path
      ? "No plate linked"
      : failed === path
        ? "Frame unavailable"
        : !image
          ? "Loading " + frame + "…"
          : "";
  $("viewerState").textContent = state;
  $("viewerState").hidden = !state;
  ctx.save();
  ctx.beginPath();
  ctx.rect(...origin, width, height);
  ctx.clip();
  ctx.fillStyle = view === "matte" ? "#000" : "#1c1e23";
  ctx.fillRect(0, 0, w, h);
  if (image) ctx.drawImage(image, ...origin, width, height);
  if (preview) vectorMatte(w, h);
  ctx.restore();
  ctx.lineWidth = 1;
  ctx.strokeStyle = "#ffffff28";
  ctx.strokeRect(...origin, width, height);
  if (lines && view !== "plate") {
    if (ghosts && shape() && visible(shape()) && !playing) drawGhosts(shape());
    for (const s of project.shapes.filter(visible)) {
      const key = sample(s);
      drawShape(key.points, color(s), s.id === selected && !locked.has(s.id), key.opacity);
    }
    if (draft.length) {
      drawShape(draft, "#c5f47e", true, 1, false);
      if (cursor && !drag) line(toScreen(draft.at(-1).p), cursor, "#c5f47eb0");
    }
    if (drag?.preview) drawShape(drag.preview, "#c5f47e", true, 1);
    if (drag?.mode === "marquee" && cursor) {
      ctx.lineWidth = 1;
      ctx.strokeStyle = "#ffffffae";
      ctx.fillStyle = "#ffffff12";
      const rect = [...drag.start, ...sub(cursor, drag.start)];
      ctx.fillRect(...rect);
      ctx.strokeRect(...rect);
    }
  }
}
function scaleView(value, center = [canvas.clientWidth / 2 + 25, canvas.clientHeight / 2]) {
  const pos = toWorld(center);
  autoFit = false;
  zoom = clamp(value, 0.001, 128);
  draw();
  pan = add(pan, sub(center, toScreen(pos)));
  draw();
}
canvas.onwheel = e => {
  e.preventDefault();
  if (!drag) scaleView(zoom * Math.exp(-0.002 * e.deltaY), mouse(e));
};
click("zoomOut", () => scaleView(zoom / 1.25));
click("zoomIn", () => scaleView(zoom * 1.25));
click("zoom", () => scaleView(1));
click("fit", () => {
  autoFit = true;
  draw();
});
click("dock", () => document.body.classList.toggle("wide"));
const narrow = matchMedia("(max-width:754px)");
document.body.classList.toggle("wide", narrow.matches);
narrow.onchange = () => document.body.classList.toggle("wide", narrow.matches);
function showLines(value) {
  lines = value;
  $("lines").classList.toggle("on", lines);
  draw();
}
click("lines", () => showLines(!lines));
click("ghosts", () => {
  ghosts = !ghosts;
  $("ghosts").classList.toggle("on", ghosts);
  draw();
});
click("tint", () => {
  tint = !tint;
  $("tint").classList.toggle("on", tint);
  draw();
});
function setView(mode, inspection = "") {
  const menu = $("review");
  if (draft.length) {
    menu.value = review;
    return toast("Finish or cancel the open spline first.");
  }
  view = mode;
  review = inspection;
  menu.value = review;
  menu.title = menu.selectedOptions[0].title || "Inspect a saved matte";
  menu.classList.toggle("on", !!review);
  $("plane").hidden = view !== "matte";
  $("res").hidden = view === "matte";
  all("[data-view]").forEach(el => el.classList.toggle("on", !review && el.dataset.view === view));
  showLines(mode === "overlay");
}
$("review").onchange = () => {
  $("review").blur();
  setView("matte", $("review").value);
};
$("plane").onchange = () => {
  $("plane").blur();
  draw();
};
all("[data-view]").forEach(el => (el.onclick = () => setView(el.dataset.view)));
function setTool(value) {
  if (drag || (draft.length && value !== "pen")) return toast("Finish or cancel the open spline first.");
  tool = value;
  if (value !== "hand" && (!lines || view === "plate")) setView("overlay");
  if (tool !== "select") vertices.clear();
  all("[data-tool]").forEach(el => el.classList.toggle("on", el.dataset.tool === tool));
  canvas.style.cursor = { select: "default", hand: "grab", transform: "move" }[tool] || "crosshair";
  $("hint").textContent = {
    select: "Drag to edit · Shift-drag to select points · Double-click a segment to split · ? for shortcuts",
    transform: "Drag to move · Corner to scale · Shift to constrain · Round handle to rotate",
    pen: "Click for corners · Drag for curves · Enter to close · Esc to cancel",
    ellipse: "Drag an ellipse · Shift for a circle",
    rect: "Drag a rectangle · Shift for a square",
    hand: "Drag to pan · Wheel to zoom · F to fit",
  }[tool];
  inspector();
  draw();
}
all("[data-tool]").forEach(el => (el.onclick = () => setTool(el.dataset.tool)));

function primitive(from, to, constrain) {
  let [dx, dy] = sub(to, from);
  if (constrain) {
    const d = Math.max(Math.abs(dx), Math.abs(dy));
    dx = dx < 0 ? -d : d;
    dy = dy < 0 ? -d : d;
  }
  const [x, y] = from;
  if (tool === "rect") return [from, [x + dx, y], [x + dx, y + dy], [x, y + dy]].map(p => point(p));
  const k = 0.5522847498307936,
    rx = dx / 2,
    ry = dy / 2,
    u = rx * k,
    v = ry * k;
  return [
    point([x + rx, y], [-u, 0], [u, 0]),
    point([x + dx, y + ry], [0, -v], [0, v]),
    point([x + rx, y + dy], [u, 0], [-u, 0]),
    point([x, y + ry], [0, v], [0, -v]),
  ];
}
function begin(e, mode, extra = {}) {
  const pos = mouse(e);
  drag = { mode, start: pos, from: toWorld(pos), ...extra };
  canvas.setPointerCapture(e.pointerId);
}
function pick(pt) {
  ctx.save();
  ctx.resetTransform();
  ctx.lineWidth = 12;
  const hit = project.shapes.toReversed().find(s => {
    if (!visible(s) || locked.has(s.id)) return false;
    const curve = path(sample(s).points);
    return ctx.isPointInPath(curve, ...pt, "evenodd") || ctx.isPointInStroke(curve, ...pt);
  });
  ctx.restore();
  return hit;
}
function closeSpline() {
  if (draft.length < 3) return toast("A closed spline needs at least three points.");
  create(draft);
}
canvas.onpointerdown = e => {
  if (!project || saving || drag || (e.button !== 0 && e.button !== 1)) return;
  stop();
  canvas.focus();
  if (tool === "hand" || e.button === 1) return begin(e, "pan", { pan });
  if (!lines || view === "plate") return toast("Select Overlay to edit shapes.");
  const pos = mouse(e),
    p = toWorld(pos);
  if (tool === "pen") {
    if (draft.length >= 3 && dist(toScreen(draft[0].p), pos) < 9) return closeSpline();
    if (draft.length >= 4096) return toast("Point limit reached. Press Enter to close.");
    draft.push(point(p));
    begin(e, "draw");
    update();
    return;
  }
  if (["ellipse", "rect"].includes(tool)) return begin(e, "primitive");
  if (editable() && visible(shape())) {
    const pts = sample(shape()).points;
    if (tool === "transform") {
      const { corners, rotation } = box(pts);
      const center = bounds(pts).center;
      if (dist(pos, rotation) < 9) return begin(e, "rotate", { center });
      const c = corners.findIndex(q => dist(pos, q) < 9);
      if (c >= 0) return begin(e, "scale", { center: toWorld(corners[(c + 2) % 4]) });
    } else {
      for (const n of vertices)
        for (const dir of ["i", "o"]) {
          const pt = pts[n],
            offset = pt[dir];
          if (Math.hypot(...offset) * zoom > 4 && dist(pos, toScreen(add(pt.p, offset))) < 7)
            return begin(e, "handle", { n, dir });
        }
      const n = pts.findIndex(pt => dist(pos, toScreen(pt.p)) < 7);
      if (n >= 0) {
        if (e.shiftKey && vertices.has(n)) vertices.delete(n);
        else {
          if (!e.shiftKey && !vertices.has(n)) vertices.clear();
          vertices.add(n);
          if (e.altKey || e.ctrlKey || e.metaKey) begin(e, "handle", { n, dir: "o", both: !e.altKey });
          else begin(e, "move");
        }
        inspector();
        draw();
        return;
      }
      if (e.shiftKey) return begin(e, "marquee", { prior: new Set(vertices) });
    }
  }
  const hit = pick(pos);
  select(hit?.id);
  if (hit) begin(e, "move");
  update();
};
function transform(d, p, shift) {
  const a = sub(d.from, d.center),
    b = sub(p, d.center);
  if (d.mode === "scale") {
    const x = a[0] ? b[0] / a[0] : 1,
      y = a[1] ? b[1] / a[1] : 1;
    const uniform = Math.abs(x) > Math.abs(y) ? x : y;
    return ([u, v]) => (shift ? [uniform * u, uniform * v] : [x * u, y * v]);
  }
  let angle = Math.atan2(b[1], b[0]) - Math.atan2(a[1], a[0]);
  if (shift) angle = (Math.round((angle * 12) / Math.PI) * Math.PI) / 12;
  const cos = Math.cos(angle),
    sin = Math.sin(angle);
  return ([u, v]) => [u * cos - v * sin, v * cos + u * sin];
}
canvas.onpointermove = e => {
  if (!project) return;
  const pos = mouse(e),
    p = toWorld(pos);
  cursor = pos;
  $("xy").textContent = "X " + round(p[0]) + "   Y " + round(p[1]);
  if (!drag) {
    if (draft.length) draw();
    return;
  }
  const d = drag;
  if (d.mode === "pan") {
    autoFit = false;
    pan = add(d.pan, sub(pos, d.start));
  } else if (d.mode === "draw") {
    const pt = draft.at(-1);
    pt.o = sub(p, pt.p);
    pt.i = mul(pt.o, -1);
  } else if (d.mode === "primitive") {
    d.preview = primitive(d.from, p, e.shiftKey);
  } else if (d.mode === "marquee") {
    vertices = new Set(d.prior);
    const { a, b } = bounds([point(d.from), point(p)]);
    sample(shape()).points.forEach(({ p: [x, y] }, n) => {
      if (x >= a[0] && x <= b[0] && y >= a[1] && y <= b[1]) vertices.add(n);
    });
    inspector();
  } else {
    if (!d.changed && dist(d.start, pos) < 1) return;
    if (!d.changed) {
      d.before = snapshot();
      d.base = sample(shape()).points;
      ensureKey(writable(shape()));
      d.changed = true;
    }
    const key = shape().keys[frame];
    if (d.mode === "handle") {
      const pt = key.points[d.n];
      pt[d.dir] = sub(p, pt.p);
      if (d.both || !e.altKey) pt[d.dir === "o" ? "i" : "o"] = mul(pt[d.dir], -1);
    } else if (d.mode === "move") {
      const delta = sub(p, d.from);
      key.points.forEach((pt, i) => {
        if (!vertices.size || vertices.has(i)) pt.p = add(d.base[i].p, delta);
      });
    } else {
      const tr = transform(d, p, e.shiftKey);
      key.points = d.base.map(pt => point(add(d.center, tr(sub(pt.p, d.center))), tr(pt.i), tr(pt.o)));
    }
    inspector();
  }
  draw();
};
canvas.onpointerup = () => {
  if (!drag) return;
  const d = drag;
  drag = null;
  if (d.changed) commit(d.before);
  else if (d.preview) {
    const { a, b } = bounds(d.preview);
    if ((b[0] - a[0]) * zoom > 2 && (b[1] - a[1]) * zoom > 2) create(d.preview);
    else toast("Drag to draw a larger shape.");
  }
  draw();
};
canvas.onpointerleave = () => {
  cursor = null;
  $("xy").textContent = "";
  if (draft.length) draw();
};
function cancel() {
  if (drag?.changed) project.shapes = drag.before.shapes;
  drag = null;
  draft = [];
  vertices.clear();
  setTool("select");
  update();
}
canvas.onpointercancel = cancel;

// Timeline. Labels and diamonds use the same ordering as the inspector stack.
const rowHeight = 24,
  rulerHeight = 27;
const lane = () => (ruler.clientWidth < 480 ? 84 : 145);
const trackWidth = () => ruler.clientWidth - lane() - 26;
const span = () => Math.max(1, timelineEnd - timelineStart);
const timeX = t => lane() + 13 + ((t - timelineStart) * trackWidth()) / span();
const timeAt = x => Math.round(timelineStart + ((x - lane() - 13) * span()) / trackWidth());
function fitTime() {
  timelineStart = project.first;
  timelineEnd = project.last;
  timeline();
}
click("range", fitTime);
function diamond(x, y, ink) {
  tc.beginPath();
  tc.moveTo(x, y - 5);
  tc.lineTo(x + 5, y);
  tc.lineTo(x, y + 5);
  tc.lineTo(x - 5, y);
  tc.closePath();
  tc.fillStyle = ink;
  tc.fill();
}
function timeline() {
  if (!project || !ruler.clientWidth) return;
  const [w, h] = size(ruler, tc);
  const label = lane(),
    room = Math.max(1, Math.floor((h - rulerHeight) / rowHeight));
  scrollRow = clamp(scrollRow, 0, Math.max(0, project.shapes.length - room));
  tc.fillStyle = "#212329";
  tc.fillRect(0, 0, w, rulerHeight);
  tc.textBaseline = "middle";
  tc.font = "11px ui-monospace, monospace";
  tc.fillStyle = "#9da2ae";
  tc.fillText("KEYFRAMES", 12, 14);
  const rough = Math.max(1, (span() * 65) / trackWidth());
  const unit = Math.pow(10, Math.floor(Math.log10(rough)));
  const step = [1, 2, 5, 10].find(k => k * unit >= rough) * unit;
  for (let t = Math.ceil(timelineStart / step) * step; t <= timelineEnd; t += step) {
    const x = Math.round(timeX(t));
    tc.fillStyle = "#a3a8b2";
    tc.fillText(String(t), Math.min(w - tc.measureText(t).width - 5, x + 2), 13);
    tc.fillStyle = "#42444b";
    tc.fillRect(x, 17, 1, 10);
    tc.fillStyle = "#26282f";
    tc.fillRect(x, 27, 1, h - 27);
  }
  tc.font = "12px -apple-system, system-ui, sans-serif";
  project.shapes
    .toReversed()
    .slice(scrollRow, scrollRow + room + 1)
    .forEach((s, j) => {
      const y = rulerHeight + j * rowHeight;
      if (s.id === selected) {
        tc.fillStyle = "#ffffff09";
        tc.fillRect(0, y, w, rowHeight);
      }
      tc.fillStyle = "#25272e";
      tc.fillRect(0, y + rowHeight - 1, w, 1);
      tc.fillStyle = color(s);
      tc.fillRect(12, y + 7, 3, 10);
      tc.save();
      tc.beginPath();
      tc.rect(19, y, label - 25, rowHeight);
      tc.clip();
      tc.fillStyle = s.id === selected ? "#f5f6fa" : "#b0b4bf";
      tc.fillText(s.id, 23, y + 12);
      tc.restore();
      tc.save();
      tc.beginPath();
      tc.rect(label, y, w - label, rowHeight);
      tc.clip();
      tc.globalAlpha = s.enabled ? 1 : 0.35;
      tc.fillStyle = color(s) + "22";
      const from = timeX(s.start ?? project.first),
        to = timeX(s.end ?? project.last);
      tc.fillRect(from - 5, y + 5, to - from + 10, 14);
      for (const t of times(s))
        if (t >= timelineStart && t <= timelineEnd)
          diamond(timeX(t), y + 12, t === frame && s.id === selected ? "white" : color(s));
      tc.restore();
    });
  tc.fillStyle = "#3b3e45";
  tc.fillRect(label, 0, 1, h);
  tc.fillStyle = "#c5f47e";
  const x = Math.round(timeX(frame));
  tc.fillRect(x, 1, 1, h);
  tc.beginPath();
  tc.moveTo(x - 5, 0);
  tc.lineTo(x + 6, 0);
  tc.lineTo(x + 6, 8);
  tc.lineTo(x, 14);
  tc.lineTo(x - 5, 8);
  tc.fill();
}
function go(t, playback = false) {
  if (!project || drag || !Number.isFinite(t)) return;
  if (!playback) stop();
  if (draft.length) return toast("Finish or cancel the open spline before changing frame.");
  frame = clamp(Math.round(t), project.first, project.last);
  const length = span();
  if (frame < timelineStart) {
    timelineStart = frame;
    timelineEnd = Math.min(project.last, frame + length);
  }
  if (frame > timelineEnd) {
    timelineEnd = frame;
    timelineStart = Math.max(project.first, frame - length);
  }
  tick();
}
function jump(forward) {
  if (!shape()) return;
  const list = times(shape());
  const next = forward ? list.find(t => t > frame) : list.findLast(t => t < frame);
  if (next != null) go(next);
}
function stop() {
  if (!playing) return;
  cancelAnimationFrame(playing);
  playing = null;
  icon($("play"), "play");
  draw();
}
function play() {
  if (playing) return stop();
  if (draft.length || drag || project.first === project.last) return;
  icon($("play"), "pause");
  let time = performance.now();
  function advance(now) {
    const count = Math.floor(((now - time) * project.fps) / 1000);
    if (count && (!wanted || images.has(wanted) || wanted === failed)) {
      // Prefer showing decoded frames to skipping through uncached footage.
      go(frame >= project.last ? project.first : frame + 1, true);
      time = count > 1 ? now : time + 1000 / project.fps;
    }
    playing = requestAnimationFrame(advance);
  }
  playing = requestAnimationFrame(advance);
}
click("play", play);
click("first", () => go(project.first));
click("last", () => go(project.last));
click("prev", () => go(frame - 1));
click("next", () => go(frame + 1));
click("prevKey", () => jump(false));
click("nextKey", () => jump(true));
$("frame").onchange = e => go(Number(e.target.value));
ruler.onwheel = e => {
  e.preventDefault();
  const x = mouse(e)[0];
  if (x < lane()) scrollRow += Math.sign(e.deltaY);
  else {
    const focus = clamp(timeAt(x), timelineStart, timelineEnd);
    const length = Math.min(
      project.last - project.first,
      Math.max(3, Math.round(span() * Math.exp(e.deltaY * 0.004))),
    );
    const shift = e.shiftKey ? Math.sign(e.deltaY) * Math.max(1, Math.round(span() / 10)) : 0;
    const size = shift ? Math.min(span(), project.last - project.first) : length;
    timelineStart = clamp(
      focus - Math.round((size * (focus - timelineStart)) / span()) + shift,
      project.first,
      project.last - size,
    );
    timelineEnd = timelineStart + size;
  }
  timeline();
};
let scrub;
ruler.onpointerdown = e => {
  if (drag || saving || draft.length) return;
  stop();
  const [x, y] = mouse(e);
  const row = Math.floor((y - rulerHeight) / rowHeight);
  const s = row >= 0 && project.shapes.at(-1 - row - scrollRow);
  if (s) {
    select(s.id);
    update();
  }
  if (x < lane()) return;
  ruler.setPointerCapture(e.pointerId);
  const key = s && times(s).find(t => Math.abs(timeX(t) - x) <= 6);
  scrub = { key: s && editable() ? key : undefined, shape: s };
  go(key === false ? timeAt(x) : (key ?? timeAt(x)));
};
ruler.onpointermove = e => {
  if (scrub) go(timeAt(mouse(e)[0]));
};
ruler.onpointerup = () => {
  if (!scrub) return;
  const { key, shape: s } = scrub;
  scrub = null;
  if (key == null || !s || key === frame) return;
  if (s.keys[frame]) return toast("A key already exists at that frame.");
  edit(next => {
    next.keys[frame] = next.keys[key];
    delete next.keys[key];
  }, s);
};
ruler.onpointercancel = () => (scrub = null);
$("resize").onpointerdown = e => e.currentTarget.setPointerCapture(e.pointerId);
$("resize").onpointermove = e => {
  if (!e.currentTarget.hasPointerCapture(e.pointerId)) return;
  const area = $("canvasArea").getBoundingClientRect();
  const h = clamp(area.bottom - e.clientY, 95, area.height * 0.5);
  document.body.style.setProperty("--timeline", h + "px");
};
new ResizeObserver(draw).observe(canvas);
new ResizeObserver(timeline).observe(ruler);

click("help", () => {
  showModal("Workspace shortcuts", "");
  for (const [label, shortcut] of [
    ["Select / transform", "V   T"],
    ["Pen / ellipse / rectangle", "P   E   R"],
    ["Close / cancel", "Enter   Esc"],
    ["Add points to selection", "Shift + click or drag"],
    ["Draw tangent pair", "⌘ / Ctrl + drag knot"],
    ["Adjust a single tangent", "Alt + drag"],
    ["Insert a point on every key", "Double-click edge"],
    ["Remove point or shape", "Delete"],
    ["Duplicate shape", "⌘ / Ctrl D"],
    ["Pan / zoom", "G or middle drag / wheel"],
    ["Fit / actual pixels", "F   0"],
    ["Plate / overlay / alpha", "1   2   3"],
    ["Toggle splines / inspector", "H   Tab"],
    ["Play / pause", "Space"],
    ["Step frames / keys", "←   →   [   ]"],
    ["Set or remove key", "K"],
    ["Copy / paste pose", "⌘ / Ctrl C / V"],
    ["Compare previous / next keys", "O"],
    ["Retime key", "Drag diamond"],
    ["Timeline zoom / pan", "Wheel / Shift wheel"],
    ["Scroll tracks", "Wheel on labels"],
    ["Undo / redo", "⌘ / Ctrl Z / Shift Z"],
    ["Save", "⌘ / Ctrl S"],
  ]) {
    const row = document.createElement("div");
    row.className = "row";
    const gap = document.createElement("span");
    gap.className = "space";
    const keys = document.createElement("kbd");
    keys.textContent = shortcut;
    row.append(label, gap, keys);
    $("modalText").append(row);
  }
});
click("close", () => modal.close());
document.addEventListener("keydown", e => {
  if (!project || modal.open || hdriDialog.open) return;
  const key = e.key.toLowerCase(),
    mod = e.metaKey || e.ctrlKey;
  if (e.target.matches("input,select")) {
    if (key === "enter" || key === "escape" || (mod && key === "s")) {
      e.preventDefault();
      if (key === "escape") {
        inspector();
        $("frame").value = frame;
      }
      e.target.blur();
      if (key === "s") save();
    }
    return;
  }
  if (e.altKey || (drag && key !== "escape")) return;
  const shortcuts = mod
    ? {
        c: copyKey,
        v: pasteKey,
        s: save,
        d: duplicate,
        z: () => $(e.shiftKey ? "redo" : "undo").click(),
        y: () => $("redo").click(),
      }
    : {
        v: () => setTool("select"),
        t: () => setTool("transform"),
        p: () => setTool("pen"),
        e: () => setTool("ellipse"),
        r: () => setTool("rect"),
        g: () => setTool("hand"),
        f: () => $("fit").click(),
        0: () => scaleView(1),
        1: () => setView("plate"),
        2: () => setView("overlay"),
        3: () => setView("matte"),
        h: () => showLines(!lines),
        o: () => $("ghosts").click(),
        "=": () => scaleView(zoom * 1.25),
        "+": () => scaleView(zoom * 1.25),
        "-": () => scaleView(zoom / 1.25),
        tab: () => $("dock").click(),
        " ": play,
        arrowleft: () => go(frame - 1),
        arrowright: () => go(frame + 1),
        home: () => go(project.first),
        end: () => go(project.last),
        "[": () => jump(false),
        "]": () => jump(true),
        k: () => $("key").click(),
        "?": () => $("help").click(),
        escape: cancel,
        delete: deletePoints,
        backspace: deletePoints,
      };
  if (draft.length && !mod) {
    shortcuts.enter = closeSpline;
    shortcuts.delete = shortcuts.backspace = () => {
      draft.pop();
      update();
    };
  }
  if (Object.hasOwn(shortcuts, key)) {
    e.preventDefault();
    shortcuts[key]();
  }
});
load();
