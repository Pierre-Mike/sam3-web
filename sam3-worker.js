// Runs SAM 3 off the main thread with ONNX Runtime Web.
//
// Two halves of SAM 3, each with its own image encoder:
//   text  ai-babai/sam3-text-onnx: vision encoder, text encoder and prompt
//         decoder of Sam3Model. Finds every instance of a concept ("mug").
//   click onnx-community/sam3-tracker-ONNX: vision encoder and prompt
//         encoder/mask decoder of Sam3TrackerModel. One object from points
//         and a box.
// Each half downloads the first time it is used and stays in the Cache API.
//
// Messages in:  {id, type, ...} with type init | image | find | click
// Messages out: {id, ok, result} or {id, ok: false, error}, plus
//               {type: "progress", ...} while a model loads.

import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.webgpu.bundle.min.mjs";
import { Tokenizer } from "https://cdn.jsdelivr.net/npm/@huggingface/tokenizers@0.2.0/dist/tokenizers.mjs";

ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
ort.env.logLevel = "error";

const SIZE = 1008;            // both encoders take a 1008 x 1008 picture
const CACHE = "sam3-web-v1";

const TEXT = {
  repo: "ai-babai/sam3-text-onnx",
  rev: "cc614b50e5dff671232bcf55d69ff0c3e80e57ec",
  files: {
    vision: [["onnx/vision_encoder_q4.onnx", 351934362]],
    text: [["onnx/text_encoder_q4.onnx", 393186836]],
    decoder: [["onnx/prompt_decoder_q4.onnx", 27656616]],
  },
  tokenizer: [["tokenizer.json", 3642073], ["tokenizer_config.json", 799]],
};

// q4f16 needs the GPU's shader-f16 feature; q4 runs everywhere.
function trackerFiles(v) {
  const sizes = {
    q4f16: [1307816, 295622656, 243598, 5121024],
    q4: [1320396, 368954368, 226444, 8244224],
  }[v];
  return {
    repo: "onnx-community/sam3-tracker-ONNX",
    rev: "429305c8a5b3de597243d919a07e4e6bdcd00ef7",
    files: {
      vision: [[`onnx/vision_encoder_${v}.onnx`, sizes[0]], [`onnx/vision_encoder_${v}.onnx_data`, sizes[1]]],
      decoder: [[`onnx/prompt_encoder_mask_decoder_${v}.onnx`, sizes[2]],
                [`onnx/prompt_encoder_mask_decoder_${v}.onnx_data`, sizes[3]]],
    },
  };
}

let device = "webgpu";        // or "wasm" when the person asks for the CPU
let tracker = null;           // trackerFiles(...) once init knows the GPU
const models = { text: null, click: null };   // Promise of the sessions
let picture = null;           // {id, width, height, pixels, text, click}

const url = (m, path) => `https://huggingface.co/${m.repo}/resolve/${m.rev}/${path}`;
const mb = (n) => Math.round(n / 1e6);

// ── downloads ───────────────────────────────────────────────────────────────

async function fetchCached(href, size, onBytes) {
  let cache = null;
  try {
    cache = await caches.open(CACHE);
    const hit = await cache.match(href);
    if (hit) {
      const bytes = new Uint8Array(await hit.arrayBuffer());
      onBytes(bytes.length);
      return bytes;
    }
  } catch { cache = null; }
  const res = await fetch(href);
  if (!res.ok) throw new Error(`The model download failed (HTTP ${res.status}) for ${href}`);
  let buf = new Uint8Array(Number(res.headers.get("content-length")) || size);
  let n = 0;
  const reader = res.body.getReader();
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (n + value.length > buf.length) {
      const bigger = new Uint8Array(Math.max(Math.ceil(buf.length * 1.5), n + value.length));
      bigger.set(buf.subarray(0, n));
      buf = bigger;
    }
    buf.set(value, n);
    n += value.length;
    onBytes(value.length);
  }
  if (n !== buf.length) buf = buf.slice(0, n);
  if (cache) {
    try { await cache.put(href, new Response(buf)); } catch { /* storage full: next visit downloads again */ }
  }
  return buf;
}

function progress(which, label) {
  return (loaded, total) => postMessage({ type: "progress", which, label, loaded, total });
}

async function session(m, list, report, options = {}) {
  // list: [[graph, size], [external data, size]?]
  const [graph, ...data] = list;
  const bytes = await fetchCached(url(m, graph[0]), graph[1], report);
  const externalData = [];
  for (const [path, size] of data) {
    externalData.push({ path: path.split("/").pop(), data: await fetchCached(url(m, path), size, report) });
  }
  return ort.InferenceSession.create(bytes, {
    executionProviders: [device],
    graphOptimizationLevel: "all",
    logSeverityLevel: 3,          // ORT's warnings about CPU shape ops are expected
    ...(externalData.length ? { externalData } : {}),
    ...options,
  });
}

function loader(which, m, name, build) {
  const all = [...Object.values(m.files).flat(), ...(m.tokenizer || [])];
  const total = all.reduce((s, [, size]) => s + size, 0);
  const label = `${name} (${mb(total)} MB)`;
  let loaded = 0;
  const tell = progress(which, label);
  const report = (n) => { loaded += n; tell(Math.min(loaded, total), total); };
  tell(0, total);
  return build(report).then((r) => { postMessage({ type: "progress", which, label, done: true }); return r; });
}

// Keep encoder output on the GPU so the decoder reads it without a round trip.
const onGpu = () => (device === "webgpu" ? { preferredOutputLocation: "gpu-buffer" } : {});

function loadText() {
  models.text ??= loader("text", TEXT, "SAM 3 text model", async (report) => {
    const [json, config] = await Promise.all(TEXT.tokenizer.map(async ([path, size]) =>
      JSON.parse(new TextDecoder().decode(await fetchCached(url(TEXT, path), size, report)))));
    const tokenizer = new Tokenizer(json, config);
    const vision = await session(TEXT, TEXT.files.vision, report, onGpu());
    const text = await session(TEXT, TEXT.files.text, report);
    const decoder = await session(TEXT, TEXT.files.decoder, report);
    return { tokenizer, vision, text, decoder, prompts: new Map() };
  }).catch((e) => { models.text = null; throw e; });
  return models.text;
}

function loadClick() {
  models.click ??= loader("click", tracker, "SAM 3 click model", async (report) => {
    const vision = await session(tracker, tracker.files.vision, report, onGpu());
    const decoder = await session(tracker, tracker.files.decoder, report);
    return { vision, decoder };
  }).catch((e) => { models.click = null; throw e; });
  return models.click;
}

// ── the picture ─────────────────────────────────────────────────────────────

function disposeAll(outputs) {
  if (!outputs) return;
  for (const t of Object.values(outputs)) { try { t.dispose(); } catch { /* already gone */ } }
}

async function dropPicture() {
  if (!picture) return;
  for (const key of ["text", "click"]) {
    const p = picture[key];
    picture[key] = null;
    if (p) disposeAll(await p.catch(() => null));
  }
}

// rgba: the picture stretched to 1008 x 1008, as the processors do.
async function setPicture({ picture: id, width, height, rgba }) {
  await dropPicture();
  const px = new Uint8ClampedArray(rgba);
  const plane = SIZE * SIZE;
  const pixels = new Float32Array(3 * plane);
  for (let i = 0; i < plane; i++) {
    pixels[i] = px[i * 4] / 127.5 - 1;               // (x / 255 - 0.5) / 0.5
    pixels[plane + i] = px[i * 4 + 1] / 127.5 - 1;
    pixels[2 * plane + i] = px[i * 4 + 2] / 127.5 - 1;
  }
  picture = { id, width, height, pixels, text: null, click: null };
}

function encode(key, sessionOf) {
  if (!picture) throw new Error("Open a picture first.");
  picture[key] ??= (async () => {
    const s = sessionOf();
    const input = new ort.Tensor("float32", picture.pixels, [1, 3, SIZE, SIZE]);
    return s.run({ [s.inputNames[0]]: input });
  })().catch((e) => { if (picture) picture[key] = null; throw e; });
  return picture[key];
}

// ── masks ───────────────────────────────────────────────────────────────────

// Bilinear resize of a logit map (align_corners = false, like PyTorch), then
// logit > 0. Also counts the pixels and finds the bounding box.
function upsample(src, offset, sw, sh, W, H) {
  const axis = (n, s) => {
    const i0 = new Int32Array(n), i1 = new Int32Array(n), f = new Float32Array(n);
    for (let d = 0; d < n; d++) {
      const x = Math.max(0, (d + 0.5) * s / n - 0.5);
      const a = Math.min(Math.floor(x), s - 1);
      i0[d] = a; i1[d] = Math.min(a + 1, s - 1); f[d] = x - a;
    }
    return [i0, i1, f];
  };
  const [x0, x1, fx] = axis(W, sw);
  const [y0, y1, fy] = axis(H, sh);
  const mask = new Uint8Array(W * H);
  let area = 0, minX = W, minY = H, maxX = -1, maxY = -1;
  for (let y = 0; y < H; y++) {
    const r0 = offset + y0[y] * sw, r1 = offset + y1[y] * sw, wy = fy[y];
    for (let x = 0; x < W; x++) {
      const a = src[r0 + x0[x]], b = src[r0 + x1[x]], c = src[r1 + x0[x]], d = src[r1 + x1[x]];
      const top = a + (b - a) * fx[x], bottom = c + (d - c) * fx[x];
      if (top + (bottom - top) * wy > 0) {
        mask[y * W + x] = 1; area++;
        if (x < minX) minX = x; if (x > maxX) maxX = x;
        if (y < minY) minY = y; if (y > maxY) maxY = y;
      }
    }
  }
  const box = area ? [minX, minY, maxX + 1, maxY + 1] : null;
  return { mask, area: area / (W * H), box };
}

const sigmoid = (x) => 1 / (1 + Math.exp(-x));

// ── text: every instance of each prompt ─────────────────────────────────────

async function promptFeatures(m, prompt) {
  if (m.prompts.has(prompt)) return m.prompts.get(prompt);
  const enc = m.tokenizer.encode(prompt);
  const n = Math.min(enc.ids.length, 32);
  const ids = new BigInt64Array(32).fill(49407n);    // padded with <|endoftext|>
  const mask = new BigInt64Array(32);
  for (let i = 0; i < n; i++) { ids[i] = BigInt(enc.ids[i]); mask[i] = 1n; }
  if (enc.ids.length > 32) ids[31] = 49407n;
  const attention_mask = new ort.Tensor("int64", mask, [1, 32]);
  const out = await m.text.run({ input_ids: new ort.Tensor("int64", ids, [1, 32]), attention_mask });
  const f = { text_features: out.text_features, attention_mask };
  m.prompts.set(prompt, f);
  return f;
}

async function find({ prompts, threshold }) {
  const m = await loadText();
  const t0 = performance.now();
  const fpn = await encode("text", () => m.vision);
  const tEncode = performance.now() - t0;
  const { width: W, height: H } = picture;
  const objects = [];
  for (const prompt of prompts) {
    const f = await promptFeatures(m, prompt);
    const out = await m.decoder.run({
      fpn_hidden_state_0: fpn.fpn_hidden_state_0,
      fpn_hidden_state_1: fpn.fpn_hidden_state_1,
      fpn_hidden_state_2: fpn.fpn_hidden_state_2,
      text_features: f.text_features,
      attention_mask: f.attention_mask,
    });
    try {
      const logits = await out.pred_logits.getData();
      const presence = sigmoid((await out.presence_logits.getData())[0]);
      const [, , mh, mw] = out.pred_masks.dims;
      let masks = null;
      for (let i = 0; i < logits.length; i++) {
        const score = sigmoid(logits[i]) * presence;
        if (score <= threshold) continue;
        masks ??= await out.pred_masks.getData();
        const r = upsample(masks, i * mh * mw, mw, mh, W, H);
        if (r.area) objects.push({ prompt, score, ...r });
      }
    } finally {
      disposeAll(out);
    }
  }
  objects.sort((a, b) => b.score - a.score);
  return { objects, encodeMs: tEncode, totalMs: performance.now() - t0 };
}

// ── click: one object from points and a box ─────────────────────────────────

async function click({ points, box }) {
  const m = await loadClick();
  const t0 = performance.now();
  const emb = await encode("click", () => m.vision);
  const tEncode = performance.now() - t0;
  const { width: W, height: H } = picture;
  const sx = SIZE / W, sy = SIZE / H;
  const n = points.length;
  const xy = new Float32Array(n * 2), labels = new BigInt64Array(n);
  points.forEach(([x, y, label], i) => { xy[2 * i] = x * sx; xy[2 * i + 1] = y * sy; labels[i] = BigInt(label); });
  const boxes = box ? new Float32Array([box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy]) : new Float32Array(0);
  const out = await m.decoder.run({
    input_points: new ort.Tensor("float32", xy, [1, 1, n, 2]),
    input_labels: new ort.Tensor("int64", labels, [1, 1, n]),
    input_boxes: new ort.Tensor("float32", boxes, [1, box ? 1 : 0, 4]),
    "image_embeddings.0": emb["image_embeddings.0"],
    "image_embeddings.1": emb["image_embeddings.1"],
    "image_embeddings.2": emb["image_embeddings.2"],
  });
  try {
    const iou = await out.iou_scores.getData();
    const masks = await out.pred_masks.getData();
    const dims = out.pred_masks.dims;
    const [mh, mw] = dims.slice(-2);
    let best = 0;
    for (let i = 1; i < iou.length; i++) if (iou[i] > iou[best]) best = i;
    const r = upsample(masks, best * mh * mw, mw, mh, W, H);
    const objects = r.area ? [{ prompt: n ? "click" : "box", score: iou[best], ...r }] : [];
    return { objects, encodeMs: tEncode, totalMs: performance.now() - t0 };
  } finally {
    disposeAll(out);
  }
}

// ── setup ───────────────────────────────────────────────────────────────────

async function init({ cpu }) {
  let f16 = false, adapterInfo = "";
  if (!cpu) {
    const adapter = navigator.gpu ? await navigator.gpu.requestAdapter({ powerPreference: "high-performance" }) : null;
    if (!adapter) return { webgpu: false };
    f16 = adapter.features.has("shader-f16");
    adapterInfo = [adapter.info?.vendor, adapter.info?.architecture].filter(Boolean).join(" ");
  }
  device = cpu ? "wasm" : "webgpu";
  tracker = trackerFiles(f16 && !cpu ? "q4f16" : "q4");
  const clickTotal = Object.values(tracker.files).flat().reduce((s, [, n]) => s + n, 0);
  const textTotal = [...Object.values(TEXT.files).flat(), ...TEXT.tokenizer].reduce((s, [, n]) => s + n, 0);
  return { webgpu: !cpu, device, f16, adapter: adapterInfo, clickMB: mb(clickTotal), textMB: mb(textTotal) };
}

const handlers = { init, image: setPicture, find, click };

let queue = Promise.resolve();
self.onmessage = (e) => {
  const { id, type, ...args } = e.data;
  queue = queue.then(async () => {
    try {
      const result = await handlers[type](args);
      const transfer = (result?.objects || []).map((o) => o.mask.buffer);
      postMessage({ id, ok: true, result }, transfer);
    } catch (err) {
      postMessage({ id, ok: false, error: String(err?.message || err) });
    }
  });
};
