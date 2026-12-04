"""SAM2.1 image predictor on Triton: encoder model + prompt/mask decoder model.

Everything runs on a crop around the object, resized to 1024x1024, so a
40 px object gets ~25x more mask resolution than in a full-frame pass. That is
what makes the boxes tight.

Tensor names are configurable (Sam2Config); defaults match the common
samexporter / sam2-onnx exports:
  encoder:  image[1,3,S,S] -> high_res_feats_0, high_res_feats_1, image_embed
  decoder:  image_embed, high_res_feats_0, high_res_feats_1, point_coords[1,N,2],
            point_labels[1,N], mask_input[1,1,S/4,S/4], has_mask_input[1]
            -> masks[1,M,S/4,S/4] (logits), iou_predictions[1,M]
A box is passed as two points with labels 2 (top-left) and 3 (bottom-right).
"""
from __future__ import annotations

import threading
from collections import OrderedDict

import cv2
import numpy as np

from ..geometry import expand_box, int_region, logits_to_mask
from .base import Detection, Sam2Backend, ThreadLocalClient

_DTYPES = {np.float32: "FP32", np.float16: "FP16", np.int32: "INT32", np.int64: "INT64"}


def _grpc():
    import tritonclient.grpc as grpcclient
    return grpcclient


class Sam2Triton(Sam2Backend):
    def __init__(self, cfg):
        self.cfg = cfg
        self._clients = ThreadLocalClient(lambda: _grpc().InferenceServerClient(url=cfg.url))
        self._cache: OrderedDict = OrderedDict()
        self._cache_lock = threading.Lock()

    def health(self) -> str:
        client = self._clients.get()
        for name in (self.cfg.encoder_model, self.cfg.decoder_model):
            if not client.is_model_ready(name):
                return f"model {name} is not loaded"
        return "ok"

    # ------------------------------------------------------------------ helpers
    def _input(self, name, arr):
        g = _grpc()
        arr = np.ascontiguousarray(arr)
        inp = g.InferInput(name, list(arr.shape), _DTYPES[arr.dtype.type])
        inp.set_data_from_numpy(arr)
        return inp

    def _encode(self, crop: np.ndarray, key) -> dict:
        with self._cache_lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
        c, s = self.cfg, self.cfg.input_size
        x = cv2.resize(crop, (s, s), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        x = (x - np.array(c.pixel_mean, np.float32)) / np.array(c.pixel_std, np.float32)
        x = x.transpose(2, 0, 1)[None]
        g = _grpc()
        res = self._clients.get().infer(c.encoder_model, [self._input(c.encoder_input, x)],
                                        outputs=[g.InferRequestedOutput(n) for n in c.encoder_outputs],
                                        client_timeout=c.timeout_s)
        feats = {n: res.as_numpy(n) for n in c.encoder_outputs}
        with self._cache_lock:
            self._cache[key] = feats
            while len(self._cache) > 4:
                self._cache.popitem(last=False)
        return feats

    def _decode(self, feats: dict, coords: np.ndarray, labels: np.ndarray):
        c, s = self.cfg, self.cfg.input_size
        g = _grpc()
        inputs = [self._input(dst, feats[src]) for dst, src in zip(c.decoder_feature_inputs, c.encoder_outputs)]
        inputs.append(self._input(c.decoder_point_coords, coords[None].astype(np.float32)))
        inputs.append(self._input(c.decoder_point_labels, labels[None].astype(np.float32)))
        if c.decoder_mask_input:
            inputs.append(self._input(c.decoder_mask_input, np.zeros((1, 1, s // 4, s // 4), np.float32)))
        if c.decoder_has_mask_input:
            inputs.append(self._input(c.decoder_has_mask_input, np.zeros((1,), np.float32)))
        if c.decoder_orig_im_size:
            inputs.append(self._input(c.decoder_orig_im_size, np.array([s, s], np.int32)))
        res = self._clients.get().infer(c.decoder_model, inputs,
                                        outputs=[g.InferRequestedOutput(c.decoder_masks_output),
                                                 g.InferRequestedOutput(c.decoder_iou_output)],
                                        client_timeout=c.timeout_s)
        m = res.as_numpy(c.decoder_masks_output)
        masks = m.reshape(-1, *m.shape[-2:])
        ious = res.as_numpy(c.decoder_iou_output).reshape(-1)
        return masks, ious

    # ------------------------------------------------------------------ API
    def predict(self, image, box=None, points=None, point_labels=None):
        c = self.cfg
        h, w = image.shape[:2]
        if box is not None:
            region = expand_box(box, c.crop_margin, c.min_crop_px, w, h)
        else:  # point only: object size unknown, use the whole frame
            region = np.array([0, 0, w, h], dtype=np.float64)
        x0, y0, x1, y1 = int_region(region, w, h)
        crop = image[y0:y1, x0:x1]
        cw, ch = x1 - x0, y1 - y0
        sx, sy = c.input_size / cw, c.input_size / ch
        coords, labels = [], []
        if points is not None:
            for (px, py), lab in zip(points, point_labels if point_labels is not None else [1] * len(points)):
                coords.append([(px - x0) * sx, (py - y0) * sy])
                labels.append(lab)
        if box is not None:
            coords += [[(box[0] - x0) * sx, (box[1] - y0) * sy], [(box[2] - x0) * sx, (box[3] - y0) * sy]]
            labels += [2, 3]
        if not coords:
            return None
        fingerprint = hash(image[:: max(1, h // 32), :: max(1, w // 32)].tobytes())
        feats = self._encode(crop, (fingerprint, image.shape, x0, y0, x1, y1))
        masks, ious = self._decode(feats, np.array(coords, np.float32), np.array(labels, np.float32))
        best = int(np.argmax(ious))
        mask = logits_to_mask(masks[best], (x0, y0, x1, y1), w, h, c.mask_threshold)
        if mask is None:
            return None
        return Detection(box=mask.tight_box(), score=float(ious[best]), mask=mask, phrase="")
