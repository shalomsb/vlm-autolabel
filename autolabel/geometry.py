"""Boxes, masks and coordinate frames.

Conventions used everywhere in this package:
  * Pixel boxes are float xyxy in full-image coordinates.
  * The VLM speaks in integer 0-1000 coordinates relative to a *view*
    (the image it was shown). A view is just a pixel region of the full image.
  * Masks are stored cropped to their bounding box (CroppedMask) so that
    hundreds of candidates on a 4K frame stay cheap in memory.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


# --------------------------------------------------------------------------- boxes

def clip_box(box, w: int, h: int) -> np.ndarray:
    b = np.asarray(box, dtype=np.float64).copy()
    b[[0, 2]] = np.clip(b[[0, 2]], 0, w)
    b[[1, 3]] = np.clip(b[[1, 3]], 0, h)
    return b


def box_area(box) -> float:
    return float(max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1]))


def box_iou(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = box_area(a) + box_area(b) - inter
    return float(inter / union) if union > 0 else 0.0


def expand_box(box, ratio: float, min_side: float, w: int, h: int) -> np.ndarray:
    """Grow a box by `ratio` of its size on every side, with a minimum side length."""
    x1, y1, x2, y2 = [float(v) for v in box]
    bw, bh = x2 - x1, y2 - y1
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    nw = max(bw * (1 + 2 * ratio), min_side)
    nh = max(bh * (1 + 2 * ratio), min_side)
    out = np.array([cx - nw / 2, cy - nh / 2, cx + nw / 2, cy + nh / 2])
    # shift back inside the image instead of just clipping, to keep the size
    if out[0] < 0:
        out[[0, 2]] -= out[0]
    if out[1] < 0:
        out[[1, 3]] -= out[1]
    if out[2] > w:
        out[[0, 2]] -= out[2] - w
    if out[3] > h:
        out[[1, 3]] -= out[3] - h
    return clip_box(out, w, h)


def int_region(box, w: int, h: int) -> tuple[int, int, int, int]:
    """Integer crop window (x0, y0, x1, y1) covering `box`, at least 1 px."""
    x0 = int(np.floor(max(0, box[0])))
    y0 = int(np.floor(max(0, box[1])))
    x1 = int(np.ceil(min(w, box[2])))
    y1 = int(np.ceil(min(h, box[3])))
    return x0, y0, max(x1, x0 + 1), max(y1, y0 + 1)


# --------------------------------------------------------------------------- 0-1000 <-> px

def norm1000_to_px(box1000, region) -> np.ndarray:
    """Map a 0-1000 box relative to `region` (px xyxy) into full-image px."""
    rx0, ry0, rx1, ry1 = region
    rw, rh = rx1 - rx0, ry1 - ry0
    b = np.asarray(box1000, dtype=np.float64) / 1000.0
    return np.array([rx0 + b[0] * rw, ry0 + b[1] * rh, rx0 + b[2] * rw, ry0 + b[3] * rh])


def px_to_norm1000(box_px, region) -> list[int]:
    rx0, ry0, rx1, ry1 = region
    rw, rh = max(rx1 - rx0, 1e-6), max(ry1 - ry0, 1e-6)
    b = np.asarray(box_px, dtype=np.float64)
    out = [(b[0] - rx0) / rw, (b[1] - ry0) / rh, (b[2] - rx0) / rw, (b[3] - ry0) / rh]
    return [int(round(min(1000, max(0, v * 1000)))) for v in out]


def point1000_to_px(pt, region) -> np.ndarray:
    rx0, ry0, rx1, ry1 = region
    return np.array([rx0 + pt[0] / 1000.0 * (rx1 - rx0), ry0 + pt[1] / 1000.0 * (ry1 - ry0)])


def make_tiles(region, n: int, overlap: float) -> list[np.ndarray]:
    """Split a px region into an n x n grid of overlapping tiles."""
    x0, y0, x1, y1 = [float(v) for v in region]
    if n <= 1:
        return [np.array([x0, y0, x1, y1])]
    w, h = x1 - x0, y1 - y0
    tw = w / (n - (n - 1) * overlap)
    th = h / (n - (n - 1) * overlap)
    sx = tw * (1 - overlap)
    sy = th * (1 - overlap)
    tiles = []
    for j in range(n):
        for i in range(n):
            tx0, ty0 = x0 + i * sx, y0 + j * sy
            tiles.append(np.array([tx0, ty0, min(x1, tx0 + tw), min(y1, ty0 + th)]))
    return tiles


# --------------------------------------------------------------------------- masks

@dataclass
class CroppedMask:
    """Boolean mask stored only inside its bounding window."""

    x0: int
    y0: int
    arr: np.ndarray  # bool [h, w]

    @property
    def area(self) -> int:
        return int(self.arr.sum())

    def tight_box(self) -> np.ndarray | None:
        ys, xs = np.nonzero(self.arr)
        if len(xs) == 0:
            return None
        return np.array([self.x0 + xs.min(), self.y0 + ys.min(),
                         self.x0 + xs.max() + 1, self.y0 + ys.max() + 1], dtype=np.float64)

    def trimmed(self) -> "CroppedMask | None":
        ys, xs = np.nonzero(self.arr)
        if len(xs) == 0:
            return None
        return CroppedMask(self.x0 + int(xs.min()), self.y0 + int(ys.min()),
                           self.arr[ys.min():ys.max() + 1, xs.min():xs.max() + 1].copy())

    def to_full(self, w: int, h: int) -> np.ndarray:
        out = np.zeros((h, w), dtype=bool)
        hh, ww = self.arr.shape
        x1, y1 = min(w, self.x0 + ww), min(h, self.y0 + hh)
        out[self.y0:y1, self.x0:x1] = self.arr[: y1 - self.y0, : x1 - self.x0]
        return out

    def window(self, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
        """Mask values inside an arbitrary px window (zeros outside the stored crop)."""
        out = np.zeros((y1 - y0, x1 - x0), dtype=bool)
        hh, ww = self.arr.shape
        sx0, sy0 = max(x0, self.x0), max(y0, self.y0)
        sx1, sy1 = min(x1, self.x0 + ww), min(y1, self.y0 + hh)
        if sx1 > sx0 and sy1 > sy0:
            out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = \
                self.arr[sy0 - self.y0:sy1 - self.y0, sx0 - self.x0:sx1 - self.x0]
        return out


def mask_iou(a: CroppedMask, b: CroppedMask) -> float:
    ah, aw = a.arr.shape
    bh, bw = b.arr.shape
    x0, y0 = min(a.x0, b.x0), min(a.y0, b.y0)
    x1, y1 = max(a.x0 + aw, b.x0 + bw), max(a.y0 + ah, b.y0 + bh)
    # quick reject when windows do not overlap
    if a.x0 >= b.x0 + bw or b.x0 >= a.x0 + aw or a.y0 >= b.y0 + bh or b.y0 >= a.y0 + ah:
        return 0.0
    wa, wb = a.window(x0, y0, x1, y1), b.window(x0, y0, x1, y1)
    inter = np.logical_and(wa, wb).sum()
    union = np.logical_or(wa, wb).sum()
    return float(inter / union) if union else 0.0


def logits_to_mask(logits: np.ndarray, frame, img_w: int, img_h: int,
                   threshold: float = 0.0, pad_cells: int = 2) -> CroppedMask | None:
    """Upsample a low-res mask logit grid that covers `frame` (px xyxy) into a CroppedMask.

    Equivalent to bilinear-resizing the whole grid to the frame size
    (align_corners=False) and thresholding, but only evaluated around the
    positive region, so it is cheap even for 4K frames.
    """
    gh, gw = logits.shape
    fx0, fy0, fx1, fy1 = [float(v) for v in frame]
    fw, fh = fx1 - fx0, fy1 - fy0
    pos = np.nonzero(logits > threshold)
    if len(pos[0]) == 0:
        return None
    gy0, gy1 = max(0, pos[0].min() - pad_cells), min(gh, pos[0].max() + 1 + pad_cells)
    gx0, gx1 = max(0, pos[1].min() - pad_cells), min(gw, pos[1].max() + 1 + pad_cells)
    # px window covered by those grid cells (clipped to the image)
    px0 = int(np.floor(fx0 + gx0 * fw / gw))
    py0 = int(np.floor(fy0 + gy0 * fh / gh))
    px1 = int(np.ceil(fx0 + gx1 * fw / gw))
    py1 = int(np.ceil(fy0 + gy1 * fh / gh))
    px0, py0 = max(px0, 0, int(np.floor(fx0))), max(py0, 0, int(np.floor(fy0)))
    px1, py1 = min(px1, img_w, int(np.ceil(fx1))), min(py1, img_h, int(np.ceil(fy1)))
    if px1 <= px0 or py1 <= py0:
        return None
    # grid sample positions of pixel centres (align_corners=False convention)
    xs = ((np.arange(px0, px1) + 0.5 - fx0) * gw / fw - 0.5).astype(np.float32)
    ys = ((np.arange(py0, py1) + 0.5 - fy0) * gh / fh - 0.5).astype(np.float32)
    map_x, map_y = np.meshgrid(xs, ys)
    up = cv2.remap(logits.astype(np.float32), map_x, map_y, interpolation=cv2.INTER_LINEAR,
                   borderMode=cv2.BORDER_REPLICATE)
    m = CroppedMask(px0, py0, up > threshold)
    return m.trimmed()


def mask_from_box(box, w: int, h: int) -> CroppedMask:
    x0, y0, x1, y1 = int_region(box, w, h)
    return CroppedMask(x0, y0, np.ones((y1 - y0, x1 - x0), dtype=bool))


def mask_polygons(mask: CroppedMask, tolerance: float = 1.0, min_area: float = 4.0) -> list[list[float]]:
    """Mask -> list of flat [x1, y1, x2, y2, ...] polygons in full-image px."""
    arr = np.pad(mask.arr.astype(np.uint8), 1)
    contours, _ = cv2.findContours(arr, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polys = []
    for c in sorted(contours, key=cv2.contourArea, reverse=True):
        if cv2.contourArea(c) < min_area and polys:
            continue
        if tolerance > 0:
            c = cv2.approxPolyDP(c, tolerance, True)
        if len(c) < 3:
            continue
        pts = c.reshape(-1, 2).astype(np.float64)
        pts[:, 0] += mask.x0 - 1  # undo the 1px pad
        pts[:, 1] += mask.y0 - 1
        polys.append(pts.flatten().round(2).tolist())
    return polys
