# Triton side

## SAM3: `sam3_autolabel_bls`

A Python-backend BLS model that calls engines already in your `sam3-deepstream-app` model repo:

```
image + prompts ──► resize 1008, [-1, 1] ──► sam3_1008_vision_encoder (once)
                                               │ fpn_feat_0..2, fpn_pos_2
prompt "car" ──► tokenizer ──► sam3_prompt_text_encoder (cached per phrase)
                                               │ text_features, text_mask
                                               ▼
                                   sam3_1008_decoder (once per prompt)
                                               │ pred_masks/boxes/logits, presence
                                               ▼
                 score = sigmoid(logit) · sigmoid(presence) > threshold
                                               ▼
                 mask_logits [N,288,288] fp16, boxes [N,4] (normalized xyxy), scores, prompt_index
```

Install:

```bash
cp -r triton/sam3_autolabel_bls /triton/model_repo/
# explicit model control: load the sub-models first
curl -X POST localhost:8000/v2/repository/models/sam3_1008_vision_encoder/load
curl -X POST localhost:8000/v2/repository/models/sam3_1008_decoder/load
curl -X POST localhost:8000/v2/repository/models/sam3_prompt_text_encoder/load
curl -X POST localhost:8000/v2/repository/models/sam3_autolabel_bls/load
```

The Triton Python environment needs `torch` and `tokenizers`, which your preprocessors already use. The
tokenizer path, model names, input size and threshold are `parameters` in `config.pbtxt`.

Differences from `sam3_1008_ensemble`:

* The prompts come in the request, not from the Flask listener, so images with different prompts can run at
  the same time.
* Any image size. The image is resized on the GPU with antialiasing (`ANTIALIAS`), which is better for 4K
  frames. Set it to `false` to match your ensemble exactly.
* The postprocess is the same math as `sam3_1008_postprocessor`. Masks stay low-res logits; the client
  upsamples only around each object.

### Box exemplars (optional)

The decoder takes `input_boxes` / `input_boxes_labels`. Your preprocessor always sends the empty padding row
(label -10). Before you enable box exemplars in the client (`sam3.supports_box_prompts: true`), verify the
encoding your export expects. `BOX_FORMAT` is `cxcywh_norm` (the default) or `xyxy_norm`. A quick check: send one image with the phrase `"car"` and a positive box on one car. The
right format returns that car with a high score; the wrong one returns noise. `segment_at` does not need box
exemplars: without SAM2.1 it runs SAM3 on a crop and picks the best match to the box.

### Contract

| input | type | shape |
|---|---|---|
| `image` | UINT8 | [H, W, 3] RGB |
| `prompts` | BYTES | [P] |
| `score_threshold` (opt) | FP32 | [1] |
| `box_prompts` (opt) | FP32 | [B, 4] xyxy px |
| `box_prompt_labels` (opt) | INT64 | [B] |

| output | type | shape |
|---|---|---|
| `mask_logits` | FP16 | [N, 288, 288] |
| `boxes` | FP32 | [N, 4] normalized xyxy |
| `scores` | FP32 | [N] |
| `prompt_index` | INT32 | [N] (-1 = "nothing found" placeholder row) |

`tests/test_triton_bls.py` runs this exact `model.py` against a fake Python backend. It checks names, shapes,
batch dims, the box conversion, the text cache and the score math. It also checks the real client against the
model end to end.

## SAM2.1: two models

The client (`autolabel/backends/sam2_triton.py`) calls an image encoder and then a prompt decoder. It runs on
a crop around the object (the box grown by `crop_margin`, resized to 1024), so masks are sharp even for tiny
objects. Encoder outputs are cached per crop.

Default tensor names follow the common samexporter / sam2-onnx export. Change them in the `sam2:` config
section if your engines differ:

```
encoder  image [1,3,1024,1024] (ImageNet mean/std on 0-1 RGB)
         -> high_res_feats_0 [1,32,256,256], high_res_feats_1 [1,64,128,128], image_embed [1,256,64,64]
decoder  image_embed, high_res_feats_0, high_res_feats_1,
         point_coords [1,N,2] (1024 space), point_labels [1,N], mask_input [1,1,256,256], has_mask_input [1]
         -> masks [1,M,256,256] logits, iou_predictions [1,M]
```

The box is sent as two points with labels 2 (top-left) and 3 (bottom-right). The mask with the best
`iou_predictions` is used. If your decoder takes `orig_im_size`, set `decoder_orig_im_size`. If its
`masks` output is already full resolution, nothing changes: the client upsamples whatever grid it receives.

Your tracker engines (memory attention / memory encoder) are not needed. This is the image predictor only.
