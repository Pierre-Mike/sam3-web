// The page: picture in, prompts to the worker, masks out.

const $ = (id) => document.getElementById(id);
const MAX_SIDE = 4096;      // larger pictures are scaled down to this
const SIZE = 1008;          // the models' input size

// Distinct colours round the hue circle (the same as the local sidecar).
function colour(i) {
  const h = (i * 0.618034 + 0.08) % 1, s = 0.75, v = 0.95;
  const k = (n) => (n + h * 6) % 6;
  const f = (n) => v - v * s * Math.max(0, Math.min(k(n), 4 - k(n), 1));
  return [f(5), f(3), f(1)].map((c) => Math.round(c * 255));
}
const css = (rgb) => `rgb(${rgb.join(", ")})`;

function el(tag, props = {}, ...kids) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k === "text") n.textContent = v;
    else if (k === "style") n.setAttribute("style", v);
    else n[k] = v;
  }
  n.append(...kids);
  return n;
}

const state = {
  ready: false, cpu: false, info: null,
  picture: null,       // {id, name, width, height, canvas, pixels: ImageData}
  objects: [],         // {prompt, score, mask, area, box, source, colour, points?, frame?}
  current: null,       // the click object being refined
  drag: null, exclude: false,
  overlay: null,       // canvas with every object tinted
  running: false, next: null, idleWaiters: [],
  colours: 0,
};

// ── worker ──────────────────────────────────────────────────────────────────

const worker = new Worker(new URL("sam3-worker.js", import.meta.url), { type: "module" });
const pending = new Map();
let seq = 0;

function call(type, args = {}, transfer = []) {
  const id = ++seq;
  return new Promise((ok, bad) => {
    pending.set(id, { ok, bad });
    worker.postMessage({ id, type, ...args }, transfer);
  });
}

worker.onmessage = (e) => {
  const m = e.data;
  if (m.type === "progress") return showProgress(m);
  const p = pending.get(m.id);
  if (!p) return;
  pending.delete(m.id);
  m.ok ? p.ok(m.result) : p.bad(new Error(m.error));
};
worker.onerror = (e) => {
  setHealth(`The model worker failed to start: ${e.message || "see the console"}`, true);
};

function showProgress({ label, loaded, total, done }) {
  if (done) { $("load").hidden = true; setStatus("Model ready. Reading the picture…"); return; }
  $("load").hidden = false;
  const mb = (n) => (n / 1e6).toFixed(0);
  $("loadLabel").textContent = loaded >= total
    ? `${label}: setting it up on the GPU…`
    : `Downloading the ${label}: ${mb(loaded)} of ${mb(total)} MB. It is cached after this.`;
  $("loadBar").value = total ? loaded / total : 0;
}

// ── setup ───────────────────────────────────────────────────────────────────

function setHealth(text, err = false) {
  $("health").textContent = text;
  $("health").className = err ? "where err" : "where";
}

async function start(cpu = false) {
  try {
    const info = await call("init", { cpu });
    if (!info.webgpu && !cpu) {
      $("nogpu").hidden = false;
      setHealth("No WebGPU in this browser", true);
      return;
    }
    state.ready = true; state.cpu = cpu; state.info = info;
    $("nogpu").hidden = true;
    const where = cpu ? "Running on the processor (slow)" : `WebGPU ready${info.adapter ? ` on ${info.adapter}` : ""}`;
    setHealth(`${where}. Models download on first use: ${info.clickMB} MB for clicks, ${info.textMB} MB for text.`);
    if (state.next) pump();
  } catch (e) {
    setHealth(`Could not start: ${e.message}`, true);
  }
}
$("useCpu").onclick = () => start(true);

const HINT = "Type one or more things, separated by commas, and press Find. Or click an object; shift-click, or turn on Leave out, to exclude a spot. Drag a box around an object to frame it. New object keeps the current one and starts another.";
$("hint").textContent = HINT;

// ── picture ─────────────────────────────────────────────────────────────────

async function openPicture(blob, name = "") {
  if (!blob || !blob.type.startsWith("image/")) return;
  let bitmap;
  try {
    bitmap = await createImageBitmap(blob);
  } catch {
    setStatus("This browser can't read that picture.", true);
    return;
  }
  const scale = Math.min(1, MAX_SIDE / Math.max(bitmap.width, bitmap.height));
  const width = Math.round(bitmap.width * scale), height = Math.round(bitmap.height * scale);
  const canvas = el("canvas", { width, height });
  const g = canvas.getContext("2d", { willReadFrequently: true });
  g.drawImage(bitmap, 0, 0, width, height);

  // What the models see: the picture stretched to 1008 x 1008.
  const small = el("canvas", { width: SIZE, height: SIZE });
  const sg = small.getContext("2d", { willReadFrequently: true });
  sg.imageSmoothingQuality = "high";
  sg.drawImage(bitmap, 0, 0, SIZE, SIZE);
  const rgba = sg.getImageData(0, 0, SIZE, SIZE).data.buffer;
  bitmap.close();

  const id = (state.picture?.id || 0) + 1;
  state.picture = { id, name: name || blob.name || "pasted", width, height, canvas, pixels: g.getImageData(0, 0, width, height) };
  state.objects = []; state.current = null; state.overlay = null; state.next = null; state.colours = 0;

  $("drop").classList.add("small");
  $("drop").querySelector("b").textContent =
    `${state.picture.name} · ${width} × ${height}${scale < 1 ? " (scaled down)" : ""} · drop or paste another`;
  $("tools").hidden = false; $("work").hidden = false;
  const c = $("canvas");
  c.width = width; c.height = height;
  refresh();
  setStatus("");
  await call("image", { picture: id, width, height, rgba }, [rgba]);
}

$("drop").onclick = () => $("pick").click();
$("drop").onkeydown = (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); $("pick").click(); } };
$("pick").onchange = (e) => { openPicture(e.target.files[0]); e.target.value = ""; };
for (const t of ["dragenter", "dragover"]) document.addEventListener(t, (e) => { e.preventDefault(); $("drop").classList.add("over"); });
for (const t of ["dragleave", "drop"]) document.addEventListener(t, (e) => { e.preventDefault(); $("drop").classList.remove("over"); });
document.addEventListener("drop", (e) => openPicture(e.dataTransfer.files[0]));
document.addEventListener("paste", (e) => {
  const item = [...(e.clipboardData?.items || [])].find((i) => i.type.startsWith("image/"));
  if (item) openPicture(item.getAsFile(), "pasted");
});

// ── drawing ─────────────────────────────────────────────────────────────────

function buildOverlay() {
  const p = state.picture;
  if (!state.objects.length) { state.overlay = null; return; }
  const { width: W, height: H } = p;
  const img = new ImageData(W, H);
  const d = img.data;
  // Lowest score first, so the best match is on top where they overlap.
  for (const o of [...state.objects].sort((a, b) => a.score - b.score)) {
    const [r, g, b] = o.colour;
    const m = o.mask;
    for (let i = 0; i < m.length; i++) {
      if (!m[i]) continue;
      const j = i * 4;
      d[j] = r; d[j + 1] = g; d[j + 2] = b; d[j + 3] = 140;
    }
  }
  const c = el("canvas", { width: W, height: H });
  c.getContext("2d").putImageData(img, 0, 0);
  state.overlay = c;
}

function draw() {
  const p = state.picture;
  if (!p) return;
  const c = $("canvas"), g = c.getContext("2d");
  g.drawImage(p.canvas, 0, 0);
  if (state.overlay) g.drawImage(state.overlay, 0, 0);
  const s = Math.max(c.width, c.height) / 900;
  const box = state.drag || state.current?.frame;
  if (box) {
    g.save();
    g.lineWidth = 3 * s; g.setLineDash([10 * s, 6 * s]);
    g.strokeStyle = "#ffffff";
    g.strokeRect(box[0], box[1], box[2] - box[0], box[3] - box[1]);
    g.strokeStyle = "#1B2761"; g.lineDashOffset = 8 * s;
    g.strokeRect(box[0], box[1], box[2] - box[0], box[3] - box[1]);
    g.restore();
  }
  for (const [x, y, label] of state.current?.points || []) {
    g.beginPath(); g.arc(x, y, 9 * s, 0, Math.PI * 2);
    g.fillStyle = label ? "#F26822" : "#1B2761"; g.fill();
    g.lineWidth = 2.5 * s; g.strokeStyle = "#ffffff"; g.stroke();
    g.beginPath();
    g.moveTo(x - 4.5 * s, y); g.lineTo(x + 4.5 * s, y);
    if (label) { g.moveTo(x, y - 4.5 * s); g.lineTo(x, y + 4.5 * s); }
    g.stroke();
  }
}

function refresh() {
  buildOverlay();
  draw();
  showObjects();
  showCutout();
  const cur = state.current;
  $("nextBtn").disabled = !cur;
  $("undoBtn").disabled = !cur;
  $("clearBtn").disabled = !state.objects.length && !cur;
}

// ── cut-outs ────────────────────────────────────────────────────────────────

// The picture with everything outside the masks transparent, cropped to them.
function cutout(objects) {
  const p = state.picture, { width: W, height: H } = p;
  let x0 = W, y0 = H, x1 = 0, y1 = 0;
  for (const o of objects) {
    if (!o.box) continue;
    x0 = Math.min(x0, o.box[0]); y0 = Math.min(y0, o.box[1]);
    x1 = Math.max(x1, o.box[2]); y1 = Math.max(y1, o.box[3]);
  }
  if (x1 <= x0 || y1 <= y0) return null;
  const w = x1 - x0, h = y1 - y0;
  let union = objects[0].mask;
  if (objects.length > 1) {
    union = new Uint8Array(W * H);
    for (const o of objects) for (let i = 0; i < union.length; i++) union[i] |= o.mask[i];
  }
  const out = new ImageData(w, h), src = p.pixels.data, d = out.data;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = (y + y0) * W + (x + x0);
      if (!union[i]) continue;
      const j = (y * w + x) * 4, k = i * 4;
      d[j] = src[k]; d[j + 1] = src[k + 1]; d[j + 2] = src[k + 2]; d[j + 3] = 255;
    }
  }
  const c = el("canvas", { width: w, height: h });
  c.getContext("2d").putImageData(out, 0, 0);
  return c;
}

const stem = () => state.picture.name.replace(/\.[^.]+$/, "") || "picture";
let cutUrl = null;

function showCutout() {
  if (cutUrl) { URL.revokeObjectURL(cutUrl); cutUrl = null; }
  const c = state.objects.length ? cutout(state.objects) : null;
  if (!c) { $("cut").hidden = true; return; }
  const forPicture = state.picture.id;
  c.toBlob((blob) => {
    if (!blob || state.picture.id !== forPicture) return;
    if (cutUrl) URL.revokeObjectURL(cutUrl);
    cutUrl = URL.createObjectURL(blob);
    $("cutImg").src = cutUrl;
    $("saveCut").href = cutUrl;
    $("saveCut").download = `${stem()}.cutout.png`;
    $("cut").hidden = false;
  }, "image/png");
}

function saveOne(o, i) {
  const c = cutout([o]);
  if (!c) return;
  c.toBlob((blob) => {
    const a = el("a", { href: URL.createObjectURL(blob), download: `${stem()}.${i + 1}-${o.prompt.replace(/[^\w-]+/g, "_")}.png` });
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 10000);
  }, "image/png");
}

function showObjects() {
  const list = $("objects");
  list.replaceChildren();
  if (!state.objects.length) { list.append(el("span", { className: "none", text: "None yet." })); return; }
  state.objects.forEach((o, i) => {
    const save = el("button", { type: "button", text: "PNG", title: "Save this object as a PNG" });
    save.onclick = () => saveOne(o, i);
    const drop = el("button", { type: "button", text: "×", title: "Remove this object", ariaLabel: `Remove ${o.prompt}` });
    drop.onclick = () => {
      state.objects.splice(state.objects.indexOf(o), 1);
      if (state.current === o) state.current = null;
      refresh();
    };
    list.append(el("div", { className: "row" },
      el("i", { style: `background: ${css(o.colour)}` }),
      el("span", { className: "what", text: `${i + 1}. ${o.prompt}${o === state.current ? " (editing)" : ""}` }),
      el("em", { text: `${o.score.toFixed(2)} · ${(o.area * 100).toFixed(1)}%` }),
      save, drop));
  });
}

// ── prompts ─────────────────────────────────────────────────────────────────

function at(e) {
  const c = $("canvas"), r = c.getBoundingClientRect();
  const x = (e.clientX - r.left) / r.width * c.width, y = (e.clientY - r.top) / r.height * c.height;
  return [Math.max(0, Math.min(c.width - 1, x)), Math.max(0, Math.min(c.height - 1, y))];
}

function ensureCurrent() {
  if (!state.current) {
    state.current = { prompt: "click", score: 0, mask: null, area: 0, box: null, source: "click",
      colour: colour(state.colours++), points: [], frame: null };
  }
  return state.current;
}

function addPoint(x, y, exclude) {
  const cur = state.current;
  if (exclude && !cur?.points.some((p) => p[2] === 1) && !cur?.frame) {
    setStatus("Click the object first. Leave out is for spots to remove from it.");
    return;
  }
  ensureCurrent().points.push([Math.round(x), Math.round(y), exclude ? 0 : 1]);
  draw();
  schedule({ kind: "click" });
}

function setFrame(box) {
  const cur = ensureCurrent();
  cur.frame = box.map(Math.round);
  cur.points = [];
  draw();
  schedule({ kind: "click" });
}

let down = null;
const canvas = $("canvas");
canvas.addEventListener("contextmenu", (e) => e.preventDefault());
canvas.addEventListener("pointerdown", (e) => {
  if (!state.picture) return;
  canvas.setPointerCapture(e.pointerId);
  down = { at: at(e), exclude: state.exclude || e.shiftKey || e.altKey || e.button === 2, moved: false };
});
canvas.addEventListener("pointermove", (e) => {
  if (!down) return;
  const [x, y] = at(e), [x0, y0] = down.at;
  const far = Math.hypot(x - x0, y - y0) > Math.max(canvas.width, canvas.height) / 60;
  if (!far && !down.moved) return;
  down.moved = true;
  state.drag = [Math.min(x0, x), Math.min(y0, y), Math.max(x0, x), Math.max(y0, y)];
  draw();
});
canvas.addEventListener("pointerup", () => {
  if (!down) return;
  const d = down; down = null;
  if (d.moved) { const box = state.drag; state.drag = null; setFrame(box); return; }
  addPoint(d.at[0], d.at[1], d.exclude);
});
canvas.addEventListener("pointercancel", () => { down = null; state.drag = null; draw(); });

$("findForm").onsubmit = (e) => {
  e.preventDefault();
  const prompts = [...new Set($("text").value.split(",").map((s) => s.trim().toLowerCase()).filter(Boolean))].slice(0, 8);
  if (!prompts.length) { setStatus("Type what to find, for example: mug, spoon"); return; }
  if (!state.picture) return;
  const threshold = Math.min(1, Math.max(0, parseFloat($("threshold").value) || 0.4));
  schedule({ kind: "find", prompts, threshold });
};
$("excludeBtn").onclick = () => {
  state.exclude = !state.exclude;
  $("excludeBtn").setAttribute("aria-pressed", String(state.exclude));
};
$("nextBtn").onclick = () => { state.current = null; refresh(); setStatus("Click or frame the next object."); };
$("undoBtn").onclick = () => {
  const cur = state.current;
  if (!cur) return;
  if (cur.points.length) cur.points.pop(); else cur.frame = null;
  if (cur.points.some((p) => p[2] === 1) || cur.frame) { draw(); schedule({ kind: "click" }); return; }
  const i = state.objects.indexOf(cur);
  if (i >= 0) state.objects.splice(i, 1);
  state.current = null;
  refresh();
};
$("clearBtn").onclick = () => {
  state.objects = []; state.current = null; state.next = null; state.colours = 0;
  refresh(); setStatus("");
};

// ── running ─────────────────────────────────────────────────────────────────

// One run at a time. The newest request waits and replaces any older waiting
// one, so a burst of clicks runs the model twice, not once per click.
function schedule(job) {
  job.picture = state.picture.id;
  job.target = job.kind === "click" ? state.current : null;
  state.next = job;
  if (!state.ready) {
    setStatus(state.cpu || !$("nogpu").hidden ? "This needs WebGPU, or the processor button above." : "Starting…");
    return;
  }
  pump();
}

async function pump() {
  if (state.running || !state.next || !state.ready) return;
  const job = state.next;
  state.next = null;
  state.running = true;
  const first = !(job.kind === "find" ? state.textUsed : state.clickUsed);
  setStatus(first ? "Loading the model…" : "Working…", false);
  try {
    if (job.picture !== state.picture?.id) return;
    let result;
    if (job.kind === "find") {
      state.textUsed = true;
      result = await call("find", { prompts: job.prompts, threshold: job.threshold });
    } else {
      const cur = job.target;
      if (!cur || !state.objects.concat(state.current).includes(cur)) return;
      state.clickUsed = true;
      result = await call("click", { points: cur.points, box: cur.frame });
    }
    if (job.picture !== state.picture?.id) return;   // a new picture came in meanwhile
    apply(job, result);
    const secs = (ms) => (ms / 1000).toFixed(1);
    const n = result.objects.length;
    const what = job.kind === "find"
      ? (n ? `${n} found` : "Nothing found. Try other words or a lower min score.")
      : (n ? "1 object" : "Nothing there. Try another spot.");
    const encode = result.encodeMs > 50 ? ` · read the picture in ${secs(result.encodeMs)} s` : "";
    setStatus(`${what}${encode} · ${secs(result.totalMs)} s in all`);
  } catch (e) {
    setStatus(e.message, true);
  } finally {
    state.running = false;
    if (state.next) pump();
    else { $("load").hidden = true; state.idleWaiters.splice(0).forEach((f) => f()); }
  }
}

function apply(job, result) {
  if (job.kind === "find") {
    state.objects = state.objects.filter((o) => o.source !== "text");
    for (const o of result.objects) state.objects.push({ ...o, source: "text", colour: colour(state.colours++) });
  } else {
    const cur = job.target, o = result.objects[0];
    if (o) {
      Object.assign(cur, { mask: o.mask, area: o.area, box: o.box, score: o.score, prompt: o.prompt });
      if (!state.objects.includes(cur)) state.objects.push(cur);
    } else {
      const i = state.objects.indexOf(cur);
      if (i >= 0) state.objects.splice(i, 1);
      cur.mask = null;
    }
  }
  refresh();
}

function setStatus(text, err = false) {
  $("status").textContent = text;
  $("status").className = err ? "err" : "";
}

// ── a small hook for tests and the console ──────────────────────────────────

function idle() {
  return new Promise((ok) => {
    if (!state.running && !state.next) ok(); else state.idleWaiters.push(ok);
  }).then(summary);
}

function summary() {
  return {
    picture: state.picture && { name: state.picture.name, width: state.picture.width, height: state.picture.height },
    status: $("status").textContent,
    objects: state.objects.map((o) => ({ prompt: o.prompt, score: +o.score.toFixed(3), area: +o.area.toFixed(4), box: o.box })),
  };
}

window.sam3Web = {
  async open(url, name) {
    const blob = await (await fetch(url)).blob();
    await openPicture(blob, name || url.split("/").pop());
    return summary();
  },
  find(text, threshold = 0.4) {
    $("text").value = text; $("threshold").value = threshold;
    $("findForm").requestSubmit();
    return idle();
  },
  click(x, y, exclude = false) { addPoint(x, y, exclude); return idle(); },
  box(x1, y1, x2, y2) { setFrame([x1, y1, x2, y2]); return idle(); },
  next() { $("nextBtn").click(); return summary(); },
  clear() { $("clearBtn").click(); return summary(); },
  idle, summary,
  get info() { return state.info; },
};

start();
