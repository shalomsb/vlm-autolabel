"""Color-based fake SAM3 / SAM2 for tests and dry runs without a GPU.

MockSam3 finds connected blobs of given RGB colors and pushes them through the
same low-res-logits path as the real SAM3 (288x288 grid over the input frame),
so small objects get lost on a full frame exactly like they would for real.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..geometry import CroppedMask, box_iou, expand_box, int_region
from .base import Detection, Sam2Backend, Sam3Backend, raw_to_detections

DEFAULT_TABLE = {
    "car": [((220, 30, 30), 0.9), ((30, 160, 30), 0.4)],   # green blobs = false positives
    "vehicle": [((220, 30, 30), 0.8), ((30, 160, 30), 0.45)],
    "person": [((30, 30, 220), 0.85)],
}


class MockSam3(Sam3Backend):
    def __init__(self, table: dict | None = None, grid: int = 288, tol: int = 40, score_threshold: float = 0.3):
        self.table = table or DEFAULT_TABLE
        self.grid = grid
        self.tol = tol
        self.score_threshold = score_threshold
        self.supports_boxes = False
        self.calls = 0

    def segment(self, image, phrases, boxes=None, box_labels=None, score_threshold=None):
        self.calls += 1
        h, w = image.shape[:2]
        thr = self.score_threshold if score_threshold is None else score_threshold
        logits, bxs, scores, pidx = [], [], [], []
        for p, phrase in enumerate(phrases):
            for color, score in self.table.get(phrase.lower().strip(), []):
                hit = (np.abs(image.astype(np.int32) - np.array(color)).max(axis=2) < self.tol).astype(np.uint8)
                n, lab, stats, _ = cv2.connectedComponentsWithStats(hit, connectivity=8)
                for k in range(1, n):
                    comp = (lab == k).astype(np.float32)
                    low = cv2.resize(comp, (self.grid, self.grid), interpolation=cv2.INTER_AREA)
                    if low.max() < 0.5:  # too small for the low-res grid: SAM3 misses it
                        continue
                    logits.append((low - 0.5) * 20.0)
                    x, y, bw, bh, area = stats[k]
                    bxs.append([x / w, y / h, (x + bw) / w, (y + bh) / h])
                    scores.append(score * (0.6 + 0.4 * min(1.0, area / 400.0)))
                    pidx.append(p)
        if not scores:
            return [[] for _ in phrases]
        return raw_to_detections(np.stack(logits), np.array(bxs), np.array(scores), np.array(pidx),
                                 phrases, w, h, thr)


class MockSam2(Sam2Backend):
    """Returns the exact blob under the prompt: a stand-in for a tight SAM2 mask."""

    def __init__(self, crop_margin: float = 0.3, min_crop_px: int = 64):
        self.crop_margin = crop_margin
        self.min_crop_px = min_crop_px
        self.calls = 0

    def predict(self, image, box=None, points=None, point_labels=None):
        self.calls += 1
        h, w = image.shape[:2]
        if box is not None:
            region = expand_box(box, self.crop_margin, self.min_crop_px, w, h)
        else:
            region = np.array([0, 0, w, h], dtype=np.float64)
        x0, y0, x1, y1 = int_region(region, w, h)
        crop = image[y0:y1, x0:x1].astype(np.int32)
        border = np.concatenate([crop[0], crop[-1], crop[:, 0], crop[:, -1]])
        bg = np.median(border, axis=0)
        fg = (np.abs(crop - bg).max(axis=2) > 60).astype(np.uint8)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
        best, best_score = None, 0.0
        for k in range(1, n):
            x, y, bw, bh, _ = stats[k]
            cb = np.array([x0 + x, y0 + y, x0 + x + bw, y0 + y + bh], dtype=np.float64)
            if box is not None:
                s = box_iou(cb, box)
            else:
                px, py = points[0]
                s = 1.0 if cb[0] <= px <= cb[2] and cb[1] <= py <= cb[3] else 0.0
            if s > best_score:
                best, best_score = k, s
        if best is None:
            return None
        mask = CroppedMask(x0, y0, lab == best).trimmed()
        return Detection(box=mask.tight_box(), score=0.95, mask=mask)
