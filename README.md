# vlm-autolabel

Auto-labeling for detection and segmentation training data. A VLM (Qwen-VL, Gemma 4, ...) acts as the
annotator and drives segmentation models on your Triton server through tools:

* **SAM3** finds every instance of a phrase: high recall, many false positives.
* **SAM2.1** segments one object from a box or a point on a high-resolution crop. It gives the tight boxes.
* **The VLM** checks every candidate, finds what is missing, and decides the class.

You provide the class names (plus optional descriptions). You get back COCO, YOLO and YOLO-seg labels,
a list of images that need human review, overlays for QA, and a full trace of every tool call.

```
                 ┌──────────────────────── per image ────────────────────────┐
 image ──► SAM3 prepass (every label prompt, optional tiles) ──► candidates #1..#N
                 │                                                            │
                 ▼                                                            │
        VLM sees: original + overlay with numbered candidates                 │
                 │                                                            │
                 ▼                                                            │
        ┌──── tool loop (max_turns) ────────────────────────────────────┐    │
        │ accept / reject     inspect (close-ups)    zoom (new view)    │    │
        │ segment (SAM3, region, tiles)    segment_at (SAM2.1 box/pt)   │    │
        │ tighten (SAM2.1)    add_box (last resort)    finish           │    │
        └────────────────────────────────────────────────────────────────┘   │
                 │                                                            │
                 ▼                                                            │
        SAM2.1 auto-tighten of every accepted label ──► per_image/<name>.json  │
                 └────────────────────────────────────────────────────────────┘
 all images ──► export: coco/ yolo/ yolo_seg/ review.csv summary.json viz/ traces/
```

## Install

```bash
pip install -e .            # client side: numpy, opencv, pydantic, openai, tritonclient[grpc]
pip install -e .[ui]        # + the web UI (fastapi, uvicorn)
pip install -e .[dev]       # + pytest, pycocotools, torch, tokenizers to run the tests
pytest -q                   # 21 tests, no GPU or servers needed (mock backends)
```

## Web UI

![UI](docs/ui.jpg)

```bash
autolabel serve --workspace ./workspace --template configs/example.yaml --port 8080
# open http://<gpu-machine>:8080
```

The UI is built from tagger-v2: the same dark theme, canvas (draw / move / resize, pan, zoom), class colors
and hotkeys.

* **Projects:** each project is an images folder on the server, a zip upload or a video (sampled at N fps),
  plus labels. The template YAML supplies the VLM and Triton settings; edit them per project under *config*.
  *SAM only* mode skips the VLM. It is fast and good for a first pass.
* **Run:** ▶ run labels the images in the background (to-do / needs review / errors / all, N in parallel). The
  progress bar and log update live. Images you edited or approved are skipped unless you say otherwise.
* **Review:** filter by status (to do, review, auto ok, approved, error). Each image shows why it needs review,
  the VLM's notes, and every label's source (SAM3, SAM2.1, VLM box, you). *Agent trace* shows each turn's tool
  calls with arguments and results. Click a call to expand it.
* **Fix:** drag a box, `1-9` relabel, `S` tighten with SAM2.1, `G` SAM3 prompt (with tiles), `R` re-run the agent
  on this image, `D` delete, `Ctrl+Z` undo, `Enter` approve and go to the next image. Edits save on their own.
* **Export:** COCO, YOLO or YOLO-seg as a zip, with or without images, optionally skipping images that still
  need review.

Everything is stored as files in `workspace/<project>/`, in the same layout as `autolabel run`. The UI and
the CLI can work on the same data. Before a re-run or your first edit, the previous version of an image's
labels is copied to `history/`. The server has no login, so run it on a trusted network.

Frontend development: `cd frontend && npm install && npm run dev` (port 5173, proxied to the server on port 8080).
`npm run build` writes the static UI into `autolabel/web/`, which `autolabel serve` serves.

## 1. Serve the VLM (OpenAI API with tool calling)

vLLM example. Tool calling needs **both** flags:

```bash
# Qwen3-VL
vllm serve Qwen/Qwen3-VL-8B-Instruct --enable-auto-tool-choice --tool-call-parser hermes \
     --max-model-len 32768 --limit-mm-per-prompt '{"image": 8}'

# Gemma 4
vllm serve <your Gemma 4 26B checkpoint> --enable-auto-tool-choice --tool-call-parser gemma4 \
     --max-model-len 32768 --limit-mm-per-prompt '{"image": 8}'
```

For newer Qwen releases, check the model card for the right `--tool-call-parser`. If a model writes tool
calls as text (`<tool_call>{...}</tool_call>` or a JSON block), the agent still parses them, but
native parsing is more reliable. If your chat template rejects `tool` role messages, set
`vlm.tool_results_as_user: true`. `--limit-mm-per-prompt` must be at least
`2 + agent.keep_last_images` (older images are removed from the context automatically).

## 2. Triton models (SAM3 1008 + SAM2.1 Large, TensorRT)

They are part of this repo, in [`triton/`](triton/README.md):

```bash
cp .env.example .env                 # HUGGINGFACE_TOKEN (facebook/sam3 is gated), DATA_DIR
docker compose up -d --build         # Triton on :8001 + the UI on :8080
docker compose logs -f triton        # first start builds the engines into ./models (once)
```

* **SAM3:** engines at 1008×1008 FP16 (usls export, the tagger-v2 recipe), plus `sam3_autolabel_bls`. The
  BLS model is stateless: each request carries its own prompts, so several images can run in parallel. The
  vision encoder runs once per request, and text features are cached per phrase.
* **SAM2.1 Large:** image encoder and mask decoder, FP16 (NVIDIA's exporter, as in tagger-v2's tracker).
  `SAM2_MODEL` switches to tiny, small or base_plus.
* The VLM runs separately, for example vLLM on the host on port 8000. The compose file has a commented
  `vllm` service.
* Already running SAM3 on your own Triton? Copy `triton/model_repo/sam3_autolabel_bls` into it. Or set
  `sam3.backend: ensemble` to use `sam3_1008_ensemble` with the Flask prompt listener on :3004. Calls are then
  serialized, and box exemplars are not available.

## 3. Check, then run

```bash
autolabel check -c configs/example.yaml           # Triton models + a real tool call by the VLM
autolabel run   -c configs/example.yaml -i /data/frames -o runs/frames_v1 -w 4
autolabel run   -c configs/example.yaml -i /data/frames -o runs/frames_v1 --labels "car, truck:pickup or lorry"
autolabel export -o runs/frames_v1 --formats coco,yolo --exclude-review
```

* `run` is resumable: images that already have `per_image/<name>.json` are skipped (use `--overwrite`).
* `-w` sets how many images are labeled in parallel. vLLM batches the requests, and the BLS model handles
  them on Triton.
* `--set key=value` overrides any config key, for example `--set agent.prepass_tiles=3`.

## Output

```
runs/frames_v1/
  per_image/<name>.json     annotations (bbox xyxy px, polygons, score, source, tightened), review flags, stats
  coco/annotations.json     COCO, polygons, category ids 1..N in label order, file_name relative to --images
  yolo/                     images/ (symlinks), labels/, data.yaml          (detect)
  yolo_seg/                 same layout, polygons                           (segment)
  review.csv                images to check by hand, with the reasons
  viz/<name>.jpg            final labels drawn ("?" = box-only label)
  traces/<name>.json        every VLM message and tool call (images omitted)
  summary.json              counts per class, review count, mean seconds per image
```

An image is sent to review when: the VLM asked for it, candidates were left unverified, the turn limit was
reached, the VLM stopped calling tools, a tool crashed, or a label is box-only (`add_box` without SAM2.1
agreement).

## The tools

| tool | what it does |
|---|---|
| `segment(phrase, region?, view?, tiles?, min_score?)` | SAM3: all instances of a short phrase, optionally inside a region and/or on an n×n tile grid |
| `segment_at(phrase, box? / point?, view?)` | one object: SAM2.1 (box or point); without SAM2.1, SAM3 on a crop, best match to the box |
| `tighten(ids)` | SAM2.1 on a crop around each candidate: tighter mask and box |
| `inspect(ids)` | close-up grid with the mask outlined |
| `zoom(region, view?)` | zoomed view with candidates drawn; returns a view name usable for coordinates |
| `overview()` | full image with all non-rejected candidates |
| `accept(ids, label)` / `reject(ids, reason)` | decisions |
| `add_box(box, label, view?)` | last resort; SAM2.1 refines it if it agrees, otherwise the label is box-only and flagged |
| `finish(needs_review?, notes?)` | done; refused once while candidates are still pending |

**Coordinates.** The VLM always uses integers 0-1000 relative to the image it was shown (a *view*).
`full` is the original image. Each `zoom` and each region `segment` creates a new view, such as `z1` or `v2`.
This matches how Qwen-VL grounds natively, so the model never has to do coordinate arithmetic. If boxes come
back transposed (some Gemma prompts answer `[y1, x1, y2, x2]`), set `vlm.box_order: yxyx`.

**Duplicates.** A new detection whose mask overlaps an existing candidate by more than `agent.dedup_iou`
merges into that candidate. That candidate may be pending, accepted or rejected, so a rejected false
positive never comes back. Fragments cut by tile borders are dropped when a whole copy exists.

**Tight boxes.** After the VLM finishes, every accepted label is re-segmented by SAM2.1 on a crop: the box
grown by 30% per side and resized to 1024. For a 40 px object in a 1920 px frame, the mask grid is about 25 times
finer per side than in the full-frame SAM3 pass (288×288 over the whole frame). The new mask is kept only if it agrees with the
original. Agreement means: at least 90% of it lies inside the slightly grown box, and its box area is
0.2-1.3× the original (down to 0.05× for objects under 32 px, whose low-res masks are blobs). The test is
deliberately not mask IoU, because IoU rejects exactly the small objects that need tightening most.

## Tips

* **Small objects (drone footage):** `agent.prepass_tiles: 2` or `3`. The VLM can also call
  `segment(..., tiles=3)` or segment inside a `region`.
* **Rare classes:** prompt SAM3 with a common parent (`sam_prompts: [truck]`) and describe the real class in
  `description`. SAM3 finds the trucks, and the VLM keeps only the launchers.
* **Speed:** most of the time goes to VLM turns. `agent.auto_accept_score: 0.9` pre-accepts confident hits;
  the VLM still sees them and can reject them. Turning thinking off (`extra_body`) also helps.
* **Quality check:** label 100-200 images by hand and compare. The `source` and `tightened` fields per
  annotation show where each label came from.

## Layout

```
autolabel/
  agent.py        per-image loop (prepass -> VLM tools -> auto-tighten)
  tools.py        tool schemas + implementations
  state.py        candidates, views, dedup
  render.py       overlays, crop grids, final viz
  geometry.py     boxes, 0-1000 <-> px, tiles, cropped masks, logits -> masks, polygons
  vlm.py          OpenAI-compatible client, text tool-call fallback, image pruning
  backends/       sam3_triton.py (bls, ensemble), sam2_triton.py, mock.py
  export.py       COCO / YOLO / YOLO-seg / review / summary
  runner.py       folder runner (threads, resume)
  cli.py          autolabel run | export | check | serve
  server.py       web UI API: projects, review/edit, background jobs, SAM2.1/SAM3 on demand, export zip
  web/            built UI (from frontend/)
triton/                      Dockerfile + build scripts + model_repo: SAM3 1008, sam3_autolabel_bls, SAM2.1 (large)
docker-compose.yml           triton + UI (+ commented vLLM)
frontend/                    React + Vite UI (canvas, styles and modals adapted from tagger-v2)
tests/                       mock end-to-end, BLS against a fake python backend, client contracts, API
```
