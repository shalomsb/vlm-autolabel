"""
sam3_autolabel_bls - stateless, multi-prompt SAM3 for auto-labeling (Triton Python backend, BLS).

Why a new model next to sam3_1008_ensemble: the ensemble reads its prompt from
the Flask listener (global state), so two images with different prompts would
race. Here the prompts travel with the request.

Per request:
  1. image -> resize 1008 + normalize ([-1, 1], same as sam3_1008_preprocessor)
  2. sam3_1008_vision_encoder            (once per request)
  3. per prompt: text features            (sam3_prompt_text_encoder, cached per phrase)
                 sam3_1008_decoder        (once per prompt, optional box exemplars)
  4. score = sigmoid(logit) * sigmoid(presence), keep > threshold

INPUTS
  image              UINT8  [H, W, 3]  RGB, any size
  prompts            BYTES  [P]        short noun phrases
  score_threshold    FP32   [1]        optional (default 0.3)
  box_prompts        FP32   [B, 4]     optional, xyxy px in image coords, used with every prompt
  box_prompt_labels  INT64  [B]        optional, 1 = positive, 0 = negative
OUTPUTS
  mask_logits        FP16   [N, 288, 288]  low-res logits over the whole image
  boxes              FP32   [N, 4]         normalized xyxy
  scores             FP32   [N]
  prompt_index       INT32  [N]            which prompt produced each detection (-1 = placeholder)
"""
import json
from collections import OrderedDict

import numpy as np
import torch
import torch.nn.functional as F
import triton_python_backend_utils as pb_utils
from tokenizers import Tokenizer
from torch.utils.dlpack import from_dlpack, to_dlpack

PAD_TOKEN_ID = 49407
TEXT_SEQ_LEN = 32


class TritonPythonModel:
    def initialize(self, args):
        cfg = json.loads(args["model_config"])
        params = {k: v.get("string_value", "") for k, v in cfg.get("parameters", {}).items()}
        self.vision_model = params.get("VISION_MODEL", "sam3_1008_vision_encoder")
        self.text_model = params.get("TEXT_MODEL", "sam3_prompt_text_encoder")
        self.decoder_model = params.get("DECODER_MODEL", "sam3_1008_decoder")
        self.size = int(params.get("INPUT_SIZE", "1008"))
        self.box_format = params.get("BOX_FORMAT", "cxcywh_norm")   # or xyxy_norm
        self.antialias = params.get("ANTIALIAS", "true").lower() == "true"
        self.max_prompts = int(params.get("MAX_PROMPTS", "64"))
        self.cache_size = int(params.get("TEXT_CACHE_SIZE", "512"))
        self.default_threshold = float(params.get("DEFAULT_THRESHOLD", "0.3"))
        tok = params.get("TOKENIZER", "/triton/model_repo/sam3_1008_preprocessor/1/tokenizer.json")
        self.tokenizer = Tokenizer.from_file(tok)
        self.tokenizer.enable_padding(length=TEXT_SEQ_LEN, pad_id=PAD_TOKEN_ID)
        self.tokenizer.enable_truncation(max_length=TEXT_SEQ_LEN)
        want = params.get("DEVICE", "cuda")
        self.device = torch.device(want if (want == "cpu" or torch.cuda.is_available()) else "cpu")
        self.text_cache = OrderedDict()
        self.logger = pb_utils.Logger

    # ------------------------------------------------------------------ BLS helper
    def _bls(self, model, inputs, outputs):
        req = pb_utils.InferenceRequest(
            model_name=model,
            requested_output_names=outputs,
            inputs=[pb_utils.Tensor.from_dlpack(n, to_dlpack(t.contiguous())) for n, t in inputs.items()],
        )
        resp = req.exec()
        if resp.has_error():
            raise pb_utils.TritonModelException(f"{model}: {resp.error().message()}")
        out = {}
        for n in outputs:
            t = from_dlpack(pb_utils.get_output_tensor_by_name(resp, n).to_dlpack())
            # copy: the response owns that memory and is released after this call
            out[n] = t.to(self.device) if t.device != self.device else t.clone()
        return out

    def _text(self, prompt):
        hit = self.text_cache.get(prompt)
        if hit is not None:
            self.text_cache.move_to_end(prompt)
            return hit
        enc = self.tokenizer.encode(prompt)
        ids = torch.tensor([enc.ids], dtype=torch.int64, device=self.device)
        am = torch.tensor([enc.attention_mask], dtype=torch.int64, device=self.device)
        out = self._bls(self.text_model, {"input_ids": ids, "attention_mask": am}, ["text_features", "text_mask"])
        val = (out["text_features"], out["text_mask"])
        self.text_cache[prompt] = val
        while len(self.text_cache) > self.cache_size:
            self.text_cache.popitem(last=False)
        return val

    def _preprocess(self, image_np):
        img = torch.from_numpy(np.ascontiguousarray(image_np)).to(self.device)
        if img.dim() == 4:
            img = img[0]
        x = img.permute(2, 0, 1).unsqueeze(0).float()
        x = F.interpolate(x, size=(self.size, self.size), mode="bilinear", align_corners=False,
                          antialias=self.antialias)
        return x / 127.5 - 1.0

    def _box_prompts(self, request, w, h):
        bt = pb_utils.get_input_tensor_by_name(request, "box_prompts")
        if bt is None or bt.as_numpy().size == 0:
            boxes = torch.zeros((1, 1, 4), dtype=torch.float32, device=self.device)
            labels = torch.full((1, 1), -10, dtype=torch.int64, device=self.device)
            return boxes, labels
        b = torch.from_numpy(bt.as_numpy().reshape(-1, 4).astype(np.float32)).to(self.device)
        b = b / torch.tensor([w, h, w, h], dtype=torch.float32, device=self.device)
        b = b.clamp(0, 1)
        if self.box_format == "cxcywh_norm":
            b = torch.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2,
                             b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]], dim=1)
        lt = pb_utils.get_input_tensor_by_name(request, "box_prompt_labels")
        if lt is not None and lt.as_numpy().size == b.shape[0]:
            labels = torch.from_numpy(lt.as_numpy().reshape(-1).astype(np.int64)).to(self.device)
        else:
            labels = torch.ones((b.shape[0],), dtype=torch.int64, device=self.device)
        return b.unsqueeze(0), labels.unsqueeze(0)

    # ------------------------------------------------------------------ main
    def execute(self, requests):
        responses = []
        for request in requests:
            try:
                responses.append(self._run(request))
            except Exception as e:  # report per request, keep the model alive
                self.logger.log_error(f"sam3_autolabel_bls: {e}")
                responses.append(pb_utils.InferenceResponse(error=pb_utils.TritonError(str(e))))
        return responses

    def _run(self, request):
        image = pb_utils.get_input_tensor_by_name(request, "image").as_numpy()
        prompts = [p.decode("utf-8") if isinstance(p, bytes) else str(p)
                   for p in pb_utils.get_input_tensor_by_name(request, "prompts").as_numpy().reshape(-1)]
        prompts = [p.strip() for p in prompts if p and p.strip()][: self.max_prompts]
        thr_t = pb_utils.get_input_tensor_by_name(request, "score_threshold")
        thr = float(thr_t.as_numpy().reshape(-1)[0]) if thr_t is not None else self.default_threshold
        h, w = image.shape[-3], image.shape[-2]

        with torch.no_grad():
            pixels = self._preprocess(image)
            feats = self._bls(self.vision_model, {"images": pixels},
                              ["fpn_feat_0", "fpn_feat_1", "fpn_feat_2", "fpn_pos_2"])
            boxes_in, labels_in = self._box_prompts(request, w, h)
            masks, boxes, scores, pidx = [], [], [], []
            grid = None
            for i, prompt in enumerate(prompts):
                tf, tm = self._text(prompt)
                out = self._bls(self.decoder_model,
                                {**feats, "text_features": tf, "text_mask": tm,
                                 "input_boxes": boxes_in, "input_boxes_labels": labels_in},
                                ["pred_masks", "pred_boxes", "pred_logits", "presence_logits"])
                pm = out["pred_masks"].reshape(-1, *out["pred_masks"].shape[-2:])
                grid = pm.shape[-1]
                s = torch.sigmoid(out["pred_logits"].reshape(-1)) * torch.sigmoid(out["presence_logits"].reshape(-1)[0])
                keep = s > thr
                if keep.any():
                    masks.append(pm[keep].half())
                    boxes.append(out["pred_boxes"].reshape(-1, 4)[keep].float())
                    scores.append(s[keep].float())
                    pidx.append(torch.full((int(keep.sum()),), i, dtype=torch.int32, device=self.device))

        if scores:
            m = torch.cat(masks).cpu().numpy()
            b = torch.cat(boxes).cpu().numpy().astype(np.float32)
            s = torch.cat(scores).cpu().numpy().astype(np.float32)
            p = torch.cat(pidx).cpu().numpy().astype(np.int32)
        else:  # placeholder row (zero-size outputs are awkward for some clients)
            g = grid or 288
            m = np.zeros((1, g, g), np.float16)
            b = np.zeros((1, 4), np.float32)
            s = np.zeros((1,), np.float32)
            p = np.full((1,), -1, np.int32)
        return pb_utils.InferenceResponse(output_tensors=[
            pb_utils.Tensor("mask_logits", m),
            pb_utils.Tensor("boxes", b),
            pb_utils.Tensor("scores", s),
            pb_utils.Tensor("prompt_index", p),
        ])

    def finalize(self):
        self.text_cache.clear()
