# Triton: SAM3 1008 + SAM2.1 Large in TensorRT

Everything the labeler calls on the GPU lives here, ready to build:

```
                        ┌────────────────────────── Triton (gRPC :8001) ──────────────────────────┐
 autolabel ── image ───►│ sam3_autolabel_bls (python, BLS)                                         │
            + phrases   │   ├─► sam3_1008_vision_encoder  TRT FP16  (once per request)              │
                        │   ├─► sam3_prompt_text_encoder  TRT FP16  (once per phrase, cached)       │
                        │   └─► sam3_1008_decoder         TRT FP16  (once per phrase)               │
                        │                                                                          │
 autolabel ── crop ────►│ sam2_image_encoder   TRT FP16  SAM2.1 Hiera Large, 1024×1024             │
 autolabel ── box ─────►│ sam2_mask_decoder    TRT FP16  box / points → mask logits + IoU          │
                        └──────────────────────────────────────────────────────────────────────────┘
```

## Run

```bash
cp .env.example .env              # HUGGINGFACE_TOKEN=hf_... (facebook/sam3 is gated)
docker compose up -d --build triton
docker compose logs -f triton     # first start: downloads, exports and builds the engines
```

The engines are built on the first start, on your GPU, into `./models/` on the host. Later starts reuse them.
Expected build times on an RTX 50xx: SAM2.1 Large about 10-15 min, SAM3 about 20-35 min.

| env | default | |
|---|---|---|
| `HUGGINGFACE_TOKEN` | | needed once, for the SAM3 download |
| `SAM2_MODEL` | `large` | `tiny`, `small`, `base_plus` or `large`. Changing it rebuilds the SAM2 engines |
| `SAM2_TRT_FLAGS` / `SAM3_TRT_FLAGS` | `--fp16` | e.g. `--bf16`, or nothing for FP32 |
| `SKIP_BUILD=1` | | only start the server |
| `BUILD_ONLY=1` | | build the engines and exit |
| `KEEP_BUILD_CACHE=1` | | keep the ONNX files after building |

A model whose engine is missing is skipped (`--exit-on-error=false`). For example, without a token SAM2.1
still serves. `autolabel check -c <config>` tests both models plus the VLM.

Rebuild one model: delete its `models/<name>/1/model.plan` and restart the container.

Without Docker (bare metal with TensorRT): `MODEL_REPO=... BUILD_CACHE=... scripts/setup_sam2.sh`, and
the same for `setup_sam3.sh`. Then run `tritonserver --model-repository=...` on a copy of `model_repo/`.

## Where the pieces come from

* **SAM3:** the same recipe as `tagger-v2/sam3_triton` and `sam3-deepstream-app`. The usls `export_v2.py`
  exports ONNX at 1008×1008, then `trtexec --fp16` builds the engines. The three TRT configs are copied
  from `sam3-deepstream-app`, so the BLS model can also be dropped into that repo unchanged.
* **sam3_autolabel_bls:** the stateless multi-prompt model. It is described below.
* **SAM2.1:** NVIDIA's exporter (`deepstream_tools/sam2-onnx-tensorrt`), the one tagger-v2's tracker uses,
  with the same `repeat_interleave → tile` patch. Only the image encoder and the mask decoder are exported
  (`scripts/export_sam2_image.py`). The memory modules are for video tracking and are not needed to label a
  still image. The checkpoint is the official `sam2.1_hiera_large.pt`.

## sam3_autolabel_bls

Why a new model next to `sam3_1008_ensemble`: the ensemble reads its prompt from the Flask listener, which is
global state. Two images with different prompts would race. Here the prompts travel with the request.

| input | type | shape |
|---|---|---|
| `image` | UINT8 | [H, W, 3] RGB, any size |
| `prompts` | BYTES | [P] |
| `score_threshold` (opt) | FP32 | [1] |
| `box_prompts` (opt) | FP32 | [B, 4] xyxy px |
| `box_prompt_labels` (opt) | INT64 | [B] |

| output | type | shape |
|---|---|---|
| `mask_logits` | FP16 | [N, 288, 288] |
| `boxes` | FP32 | [N, 4] normalized xyxy |
| `scores` | FP32 | [N], sigmoid(logit) · sigmoid(presence) |
| `prompt_index` | INT32 | [N] (-1 = "nothing found" placeholder row) |

* The image is resized on the GPU with antialiasing (`ANTIALIAS`), which is better for 4K frames. Set it to
  `false` to match the ensemble exactly.
* **Box exemplars** go into the decoder's `input_boxes`. Before you set `sam3.supports_box_prompts: true`,
  check which encoding your export expects. `BOX_FORMAT` is `cxcywh_norm` (the default) or `xyxy_norm`.
  To check: send one image with the phrase `"car"` and a positive box on one car. The right format returns
  that car with a high score.

## SAM2.1 tensor contract (NVIDIA export)

```
sam2_image_encoder  image [1,3,1024,1024]  (RGB, ImageNet mean/std)
                    -> high_res_feat0 [1,32,256,256], high_res_feat1 [1,64,128,128], vision_feats [1,256,64,64]
                       (+ pix_feat, vision_pos_embed: tracker only)
sam2_mask_decoder   point_coords [1,N,2] in 1024 space, point_labels [1,N]  (box = 2 points labeled 2, 3)
                    image_embed  <- vision_feats,  high_res_feats_0/1 <- high_res_feat0/1
                    -> pred_mask [1,1,256,256] logits (best of 3 by predicted IoU), iou [1,1]
```

The client runs SAM2.1 on a crop around the object: the box grown by 30% per side, resized to 1024. So even
a 20 px object gets a sharp mask. Encoder outputs are cached per crop. The decoder engine accepts 1-8 points
(a box plus up to 6 clicks).

`tests/test_triton_clients.py` checks the client against this contract. During development the export
script also ran here on CPU (tiny end to end through onnxruntime, large export of both parts), with
identical tensor names.

## Using your own Triton instead

If SAM3 / SAM2.1 already run on your Triton, copy `model_repo/sam3_autolabel_bls` into it and point the
config at your model names. With `sam3.backend: ensemble`, the client uses `sam3_1008_ensemble` and the Flask
prompt listener directly, with no new model. For a SAM2 export with other tensor names, see the `sam2:` keys in
`autolabel/config.py` (`encoder_outputs`, `decoder_feature_inputs`, `decoder_mask_input`, ...).
