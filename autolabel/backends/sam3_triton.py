"""SAM3 on Triton.

Two ways to talk to your server:

* ``bls`` (recommended): the stateless ``sam3_autolabel_bls`` model shipped in
  ``triton/``. One request = one image + any number of phrases (+ optional box
  exemplars). The vision encoder runs once per request, text features are
  cached per phrase, the 1008 decoder runs once per phrase.
* ``ensemble``: your existing ``sam3_1008_ensemble``. The prompt is global
  state set through the Flask listener on :3004, so calls are serialized with
  a process-wide lock and box exemplars are not available.
"""
from __future__ import annotations

import json
import threading
import urllib.request

import cv2
import numpy as np

from .base import Sam3Backend, ThreadLocalClient, raw_to_detections


def _grpc():
    import tritonclient.grpc as grpcclient  # imported lazily so tests run without it
    return grpcclient


class Sam3TritonBLS(Sam3Backend):
    def __init__(self, cfg):
        self.cfg = cfg
        self.supports_boxes = bool(cfg.supports_box_prompts)
        self._clients = ThreadLocalClient(lambda: _grpc().InferenceServerClient(url=cfg.url))

    def health(self) -> str:
        client = self._clients.get()
        if not client.is_server_live():
            return f"Triton at {self.cfg.url} is not live"
        if not client.is_model_ready(self.cfg.model_name):
            return f"model {self.cfg.model_name} is not loaded"
        return "ok"

    def segment(self, image, phrases, boxes=None, box_labels=None, score_threshold=None):
        g = _grpc()
        h, w = image.shape[:2]
        thr = self.cfg.score_threshold if score_threshold is None else score_threshold
        img = np.ascontiguousarray(image, dtype=np.uint8)
        inputs = [g.InferInput("image", list(img.shape), "UINT8"),
                  g.InferInput("prompts", [len(phrases)], "BYTES"),
                  g.InferInput("score_threshold", [1], "FP32")]
        inputs[0].set_data_from_numpy(img)
        inputs[1].set_data_from_numpy(np.array([p.encode("utf-8") for p in phrases], dtype=object))
        inputs[2].set_data_from_numpy(np.array([thr], dtype=np.float32))
        if boxes is not None and len(boxes) and self.supports_boxes:
            b = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
            labels = np.asarray(box_labels if box_labels is not None else [1] * len(b), dtype=np.int64)
            bi = g.InferInput("box_prompts", list(b.shape), "FP32")
            bi.set_data_from_numpy(b)
            li = g.InferInput("box_prompt_labels", list(labels.shape), "INT64")
            li.set_data_from_numpy(labels)
            inputs += [bi, li]
        outputs = [g.InferRequestedOutput(n) for n in ("mask_logits", "boxes", "scores", "prompt_index")]
        res = self._clients.get().infer(self.cfg.model_name, inputs, outputs=outputs,
                                        client_timeout=self.cfg.timeout_s)
        return raw_to_detections(res.as_numpy("mask_logits").astype(np.float32), res.as_numpy("boxes"),
                                 res.as_numpy("scores"), res.as_numpy("prompt_index"), phrases, w, h,
                                 thr, self.cfg.mask_threshold)


class Sam3TritonEnsemble(Sam3Backend):
    _lock = threading.Lock()  # the prompt lives in server state: one request at a time

    def __init__(self, cfg):
        self.cfg = cfg
        self.supports_boxes = False
        self._clients = ThreadLocalClient(lambda: _grpc().InferenceServerClient(url=cfg.url))

    def health(self) -> str:
        client = self._clients.get()
        if not client.is_model_ready(self.cfg.model_name):
            return f"model {self.cfg.model_name} is not loaded"
        return "ok"

    def _set_prompt(self, phrase: str):
        req = urllib.request.Request(f"{self.cfg.flask_url.rstrip('/')}/set_prompt",
                                     data=json.dumps({"prompt": phrase}).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=10) as resp:
            if resp.status != 200:
                raise RuntimeError(f"set_prompt failed: HTTP {resp.status}")

    def segment(self, image, phrases, boxes=None, box_labels=None, score_threshold=None):
        g = _grpc()
        h, w = image.shape[:2]
        thr = self.cfg.score_threshold if score_threshold is None else score_threshold
        send = image
        if self.cfg.ensemble_input_hw:
            eh, ew = self.cfg.ensemble_input_hw
            if (h, w) != (eh, ew):
                # The preprocessor stretches to 1008x1008 anyway, and outputs are
                # normalized, so stretching here changes nothing geometrically.
                send = cv2.resize(image, (ew, eh), interpolation=cv2.INTER_AREA)
        send = np.ascontiguousarray(send[None], dtype=np.uint8)
        results = []
        for phrase in phrases:
            with self._lock:
                self._set_prompt(phrase)
                inp = g.InferInput("original_image", list(send.shape), "UINT8")
                inp.set_data_from_numpy(send)
                outs = [g.InferRequestedOutput(n) for n in ("masks", "boxes", "scores")]
                res = self._clients.get().infer(self.cfg.model_name, [inp], outputs=outs,
                                                client_timeout=self.cfg.timeout_s)
            masks = res.as_numpy("masks")[0]
            bx = res.as_numpy("boxes")[0]
            sc = res.as_numpy("scores")[0]
            if masks.ndim != 3 or masks.shape[-1] < 8:  # "no detection" placeholder
                results.append([])
                continue
            dets = raw_to_detections(masks.astype(np.float32), bx, sc, np.zeros(len(sc), dtype=np.int32),
                                     [phrase], w, h, thr, self.cfg.mask_threshold)
            results.append(dets[0])
        return results
