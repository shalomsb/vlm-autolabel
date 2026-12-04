"""Shared types for segmentation backends."""
from __future__ import annotations

import threading
from dataclasses import dataclass, field

import numpy as np

from ..geometry import CroppedMask, box_area, logits_to_mask


@dataclass
class Detection:
    box: np.ndarray                     # px xyxy (tight box from the mask when there is one)
    score: float
    mask: CroppedMask | None = None
    phrase: str = ""
    extra: dict = field(default_factory=dict)

    def shifted(self, dx: float, dy: float) -> "Detection":
        mask = None
        if self.mask is not None:
            mask = CroppedMask(self.mask.x0 + int(dx), self.mask.y0 + int(dy), self.mask.arr)
        return Detection(self.box + np.array([dx, dy, dx, dy]), self.score, mask, self.phrase, dict(self.extra))


def raw_to_detections(mask_logits: np.ndarray, boxes_norm: np.ndarray, scores: np.ndarray,
                      prompt_index: np.ndarray, phrases: list[str], img_w: int, img_h: int,
                      score_threshold: float, mask_threshold: float = 0.0,
                      min_box_px: float = 2.0) -> list[list[Detection]]:
    """SAM3 decoder output (low-res mask logits over the whole input frame) -> detections per phrase."""
    per_phrase: list[list[Detection]] = [[] for _ in phrases]
    frame = (0.0, 0.0, float(img_w), float(img_h))
    for i in range(len(scores)):
        p = int(prompt_index[i])
        s = float(scores[i])
        if p < 0 or p >= len(phrases) or s < score_threshold:
            continue
        mask = logits_to_mask(mask_logits[i], frame, img_w, img_h, mask_threshold)
        if mask is not None:
            box = mask.tight_box()
        else:  # fall back to the decoder box
            b = np.asarray(boxes_norm[i], dtype=np.float64) * [img_w, img_h, img_w, img_h]
            box = np.clip(b, 0, [img_w, img_h, img_w, img_h])
        if box is None or box[2] - box[0] < min_box_px or box[3] - box[1] < min_box_px or box_area(box) <= 0:
            continue
        per_phrase[p].append(Detection(box=box, score=s, mask=mask, phrase=phrases[p]))
    for dets in per_phrase:
        dets.sort(key=lambda d: -d.score)
    return per_phrase


class Sam3Backend:
    """Open-vocabulary segmentation: all instances of each phrase."""

    supports_boxes: bool = False

    def segment(self, image: np.ndarray, phrases: list[str], boxes: list | None = None,
                box_labels: list[int] | None = None,
                score_threshold: float | None = None) -> list[list[Detection]]:
        raise NotImplementedError

    def health(self) -> str:
        return "ok"


class Sam2Backend:
    """Promptable single-object segmentation (box and/or points)."""

    def predict(self, image: np.ndarray, box=None, points=None, point_labels=None) -> Detection | None:
        raise NotImplementedError

    def health(self) -> str:
        return "ok"


class ThreadLocalClient:
    """One tritonclient per thread (simplest way to be safe under a thread pool)."""

    def __init__(self, factory):
        self._factory = factory
        self._local = threading.local()

    def get(self):
        client = getattr(self._local, "client", None)
        if client is None:
            client = self._factory()
            self._local.client = client
        return client
