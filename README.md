# SAM 3 in the browser

A static page that cuts objects out of a picture with Meta's [Segment Anything 3](https://huggingface.co/facebook/sam3). The model runs in the browser tab on the GPU through WebGPU. The picture never leaves the device. The page downloads the model from Hugging Face the first time and keeps it in the browser's cache.

Open it at https://pierre-mike.github.io/sam3-web/

## What it does

Drop, paste or pick a picture. Then:

- Type what to cut out and press Find. Several things work, separated by commas: `mug, spoon`. Every match comes back, each tinted its own colour. Lower the min score when nothing comes back.
- Click an object to select it. Shift-click, right-click, or turn on Leave out, then click a spot to remove it from the object. Click again to refine.
- Drag a box around an object to frame it, then click to refine if needed.
- New object keeps the current click object and starts another one.

The Cut-out panel shows every object on a transparent background, cropped to them, with a Save PNG link. Each row in the Objects list also has its own PNG button and a remove button.

Pictures larger than 4096 pixels on the long side are scaled down to 4096 first.

## Models

SAM 3 has two halves, and this page uses an ONNX export of each:

| Used for | Hugging Face model | Files | Download |
|---|---|---|---|
| Text prompts | [ai-babai/sam3-text-onnx](https://huggingface.co/ai-babai/sam3-text-onnx) (Sam3Model: vision encoder, text encoder, prompt decoder) | 4-bit (`q4`) | 776 MB |
| Clicks and boxes | [onnx-community/sam3-tracker-ONNX](https://huggingface.co/onnx-community/sam3-tracker-ONNX) (Sam3TrackerModel) | `q4f16` on GPUs with `shader-f16`, `q4` otherwise | 302 MB or 379 MB |

Each half downloads the first time you use it. Both are pinned to a fixed commit in `sam3-worker.js`. Both repositories are public, so the page fetches them without a Hugging Face login, unlike the gated `facebook/sam3` checkpoint they were converted from. The text export's card reports a check against Meta's FP32 model on WebGPU: the same detections, with mask IoU of 0.995 or better.

The page runs the graphs with [ONNX Runtime Web](https://www.npmjs.com/package/onnxruntime-web) 1.31.1 and tokenizes text prompts with [@huggingface/tokenizers](https://www.npmjs.com/package/@huggingface/tokenizers) 0.2.0, both from jsDelivr. Transformers.js 4.3 can run the tracker but has no `Sam3Model` for text yet, so the page calls ONNX Runtime directly for both. The work runs in a Web Worker, so the page stays responsive.

## License

The weights are Meta's SAM 3 and stay under the [SAM License](https://github.com/facebookresearch/sam3/blob/main/LICENSE). It allows use, copying and redistribution of the model and derivatives such as these ONNX exports, provided the license goes with them. It also bars some uses, including military, nuclear and weapons work and anything that breaks trade controls. Read it before you build on this page. This page is not a Meta product and does not host the weights. Your browser downloads them from the Hugging Face repositories above.

## Browser support

The page needs WebGPU:

- Chrome or Edge 113 or later on Windows, macOS and ChromeOS
- Chrome 121 or later on Android
- Safari 26 or later on macOS, iOS and iPadOS
- Firefox 141 or later on Windows

It was tested in Chromium on an Apple Silicon Mac. Without WebGPU the page says so and offers to run on the processor instead, which takes a minute or more per picture. With both halves loaded the models take about 1.1 GB of GPU memory, so phones and older laptops may run out.

## Run it locally

```bash
git clone https://github.com/pierre-mike/sam3-web.git
cd sam3-web
python3 -m http.server 8000
```

Then open http://localhost:8000/. Any static server works. Opening `index.html` as a file does not, because browsers block module workers on `file://` pages.

For tests and the browser console, the page exposes `window.sam3Web`:

```js
await sam3Web.open("https://example.com/photo.jpg");
await sam3Web.find("mug, spoon");      // resolves with the objects found
await sam3Web.click(330, 220);         // picture pixels; click(x, y, true) leaves a spot out
await sam3Web.box(100, 80, 420, 360);
sam3Web.next(); sam3Web.clear();
```

## Files

- `index.html`, `style.css`: the page.
- `app.js`: the picture, the prompts, the overlay and the cut-outs.
- `sam3-worker.js`: downloads and caches the models and runs them.
