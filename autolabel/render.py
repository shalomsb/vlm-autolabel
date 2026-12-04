"""Everything the VLM sees: views with numbered candidates, crop grids, final visualizations."""
from __future__ import annotations

import base64
import math

import cv2
import numpy as np

from .geometry import CroppedMask, expand_box, int_region

PENDING = (255, 200, 0)
ACCEPTED = (0, 220, 60)
REJECTED = (230, 40, 40)
NEW = (0, 200, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def status_color(status: str) -> tuple[int, int, int]:
    return {"accepted": ACCEPTED, "rejected": REJECTED}.get(status, PENDING)


def label_color(i: int) -> tuple[int, int, int]:
    hue = (i * 47) % 180
    hsv = np.uint8([[[hue, 220, 255]]])
    return tuple(int(v) for v in cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)[0, 0])


def to_data_url(img: np.ndarray, quality: int = 90) -> str:
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("jpeg encode failed")
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def render_region(image: np.ndarray, region, max_side: int, max_upscale: float = 1.0):
    """Crop `region` (px xyxy) and scale so the long side is max_side. Returns (canvas, scale, (x0, y0))."""
    h, w = image.shape[:2]
    x0, y0, x1, y1 = int_region(region, w, h)
    crop = image[y0:y1, x0:x1]
    ch, cw = crop.shape[:2]
    scale = min(max_side / max(ch, cw), max_upscale)
    nw, nh = max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    canvas = cv2.resize(crop, (nw, nh), interpolation=interp) if (nw, nh) != (cw, ch) else crop.copy()
    return canvas, scale, (x0, y0)


def _mask_piece(mask: CroppedMask, origin, scale: float, canvas_shape):
    """Scaled mask piece for drawing: (bool array, ox, oy) in canvas coords, or None."""
    ox0, oy0 = origin
    ch, cw = canvas_shape[:2]
    mh, mw = mask.arr.shape
    x0 = int(math.floor((mask.x0 - ox0) * scale))
    y0 = int(math.floor((mask.y0 - oy0) * scale))
    nw = max(1, int(round(mw * scale)))
    nh = max(1, int(round(mh * scale)))
    if x0 >= cw or y0 >= ch or x0 + nw <= 0 or y0 + nh <= 0:
        return None
    piece = cv2.resize(mask.arr.astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST)
    # clip to canvas
    sx0, sy0 = max(0, -x0), max(0, -y0)
    sx1, sy1 = min(nw, cw - x0), min(nh, ch - y0)
    piece = piece[sy0:sy1, sx0:sx1]
    return piece.astype(bool), x0 + sx0, y0 + sy0


def _draw_tag(canvas, text: str, x: int, y: int, color, scale: float = 0.5):
    (tw, th), base = cv2.getTextSize(text, FONT, scale, 1)
    h, w = canvas.shape[:2]
    x = int(min(max(0, x), max(0, w - tw - 4)))
    y = int(y - th - 4) if y - th - 4 >= 0 else int(min(h - th - 4, y + 2))
    cv2.rectangle(canvas, (x, y), (x + tw + 4, y + th + base + 2), color, -1)
    cv2.putText(canvas, text, (x + 2, y + th + 1), FONT, scale, (0, 0, 0), 1, cv2.LINE_AA)


def draw_items(canvas: np.ndarray, origin, scale: float, items, fill_alpha: float = 0.25,
               font_scale: float = 0.5) -> np.ndarray:
    """items: iterable of (tag_text, box_px, mask_or_None, color)."""
    overlay = canvas.copy()
    contours_to_draw = []
    ox0, oy0 = origin
    for tag, box, mask, color in items:
        # small on screen: no fill/contour, it would hide the very pixels the VLM must judge
        if mask is not None and min(box[2] - box[0], box[3] - box[1]) * scale >= 24:
            res = _mask_piece(mask, origin, scale, canvas.shape)
            if res is not None:
                piece, px, py = res
                region = overlay[py:py + piece.shape[0], px:px + piece.shape[1]]
                region[piece] = color
                cs, _ = cv2.findContours(piece.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                contours_to_draw.append(([c + np.array([px, py]) for c in cs], color))
    out = cv2.addWeighted(overlay, fill_alpha, canvas, 1 - fill_alpha, 0)
    for cs, color in contours_to_draw:
        cv2.drawContours(out, cs, -1, color, 2, cv2.LINE_AA)
    for tag, box, mask, color in items:
        b = [(box[0] - ox0) * scale, (box[1] - oy0) * scale, (box[2] - ox0) * scale, (box[3] - oy0) * scale]
        # box drawn 2 px outside the object so it never covers object pixels
        p1 = (int(round(b[0])) - 2, int(round(b[1])) - 2)
        p2 = (int(round(b[2])) + 1, int(round(b[3])) + 1)
        cv2.rectangle(out, p1, p2, color, 1, cv2.LINE_AA)
        if tag:
            _draw_tag(out, tag, p1[0], p1[1], color, font_scale)
    return out


def candidate_items(cands, highlight: set[int] | None = None):
    items = []
    for c in cands:
        color = NEW if highlight and c.id in highlight else status_color(c.status)
        tag = f"#{c.id}" + (f" {c.label}" if c.status == "accepted" and c.label else "")
        items.append((tag, c.box, c.mask, color))
    return items


def render_view(image, region, cands, max_side: int, max_upscale: float = 1.0, highlight=None):
    canvas, scale, origin = render_region(image, region, max_side, max_upscale)
    rx0, ry0, rx1, ry1 = region
    inside = [c for c in cands if c.box[2] > rx0 and c.box[0] < rx1 and c.box[3] > ry0 and c.box[1] < ry1]
    return draw_items(canvas, origin, scale, candidate_items(inside, highlight))


def crop_grid(image, cands, cell: int = 256, margin: float = 0.4, min_crop: int = 48, cols: int | None = None):
    """One cell per candidate: crop with context, mask contour, '#id' tag."""
    h, w = image.shape[:2]
    n = len(cands)
    cols = cols or min(4, n)
    rows = math.ceil(n / cols)
    grid = np.full((rows * (cell + 4), cols * (cell + 4), 3), 32, dtype=np.uint8)
    for k, c in enumerate(cands):
        region = expand_box(c.box, margin, min_crop, w, h)
        canvas, scale, origin = render_region(image, region, cell, max_upscale=8.0)
        tag = f"#{c.id} {c.score:.2f}" + (f" {c.label}" if c.label else "")
        canvas = draw_items(canvas, origin, scale, [(tag, c.box, c.mask, status_color(c.status))],
                            fill_alpha=0.15, font_scale=0.45)
        r, q = divmod(k, cols)
        ch, cw = canvas.shape[:2]
        y = r * (cell + 4) + (cell - ch) // 2
        x = q * (cell + 4) + (cell - cw) // 2
        grid[y:y + ch, x:x + cw] = canvas
    return grid


def draw_final(image, annotations: list[dict], label_names: list[str], max_side: int = 1600):
    """Visualization of the exported labels (for QA)."""
    canvas, scale, origin = render_region(image, (0, 0, image.shape[1], image.shape[0]), max_side)
    items = []
    for a in annotations:
        idx = label_names.index(a["label"]) if a["label"] in label_names else 0
        color = label_color(idx)
        items.append((a["label"] + (" ?" if a.get("needs_review") else ""), np.array(a["bbox"]), None, color))
    out = canvas.copy()
    for a, (_, _, _, color) in zip(annotations, items):
        for poly in a.get("polygons", []):
            pts = (np.array(poly).reshape(-1, 2) * scale).round().astype(np.int32)
            cv2.polylines(out, [pts], True, color, 2, cv2.LINE_AA)
    return draw_items(out, origin, scale, items, fill_alpha=0.0)
