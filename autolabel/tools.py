"""Tools the VLM can call, their JSON schemas and their implementations."""
from __future__ import annotations

import ast
import json
import time
from dataclasses import dataclass, field

import numpy as np

from .backends.base import Detection
from .geometry import (box_area, box_iou, expand_box, int_region, make_tiles,
                       norm1000_to_px, point1000_to_px, px_to_norm1000)
from .render import crop_grid, render_view
from .state import Candidate, ImageSession, ToolError


@dataclass
class ToolResult:
    text: str
    images: list[tuple[str, np.ndarray]] = field(default_factory=list)  # (caption, RGB image)


@dataclass
class ToolContext:
    cfg: object
    sam3: object
    sam2: object | None
    session: ImageSession
    sam_seconds: float = 0.0

    @property
    def image(self):
        return self.session.image


# =========================================================================== schemas

_BOX = {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4,
        "description": "[x1, y1, x2, y2], integers 0-1000 relative to the image named by `view`"}
_POINT = {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2,
          "description": "[x, y], integers 0-1000 relative to the image named by `view`"}
_VIEW = {"type": "string", "description": "Which image the coordinates refer to. Default 'full' (the original image)."}
_IDS = {"type": "array", "items": {"type": "integer"}, "description": "Candidate ids, e.g. [3, 7, 12]"}


def _fn(name, description, properties, required):
    return {"type": "function", "function": {"name": name, "description": description,
                                             "parameters": {"type": "object", "properties": properties,
                                                            "required": required}}}


def tool_schemas(cfg, label_names: list[str], has_sam2: bool) -> list[dict]:
    label_prop = {"type": "string", "enum": label_names, "description": "One of the class names"}
    tools = [
        _fn("segment",
            "Run SAM3 open-vocabulary segmentation: finds ALL instances of a short English noun phrase "
            "(1-3 words, e.g. 'car', 'white van', 'person'). Results become pending candidates you must "
            "verify. Use `region` to search only part of the image (zoomed = better for small objects) and "
            "`tiles` (2 or 3) to split the area into an overlapping grid for tiny objects.",
            {"phrase": {"type": "string"}, "region": _BOX, "view": _VIEW,
             "tiles": {"type": "integer", "minimum": 1, "maximum": 4, "description": "1 = no tiling"},
             "min_score": {"type": "number", "description": "Optional SAM3 score threshold (default from config)"}},
            ["phrase"]),
        _fn("segment_at",
            "Segment ONE specific object you can see, from a rough box around it (preferred) or a point on "
            "it. Use it for an object that `segment` missed or merged with its neighbours. Returns a candidate.",
            {"box": _BOX, "point": _POINT, "view": _VIEW,
             "phrase": {"type": "string", "description": "What the object is, e.g. 'truck'"}},
            ["phrase"]),
    ]
    if has_sam2:
        tools.append(_fn(
            "tighten",
            "Re-segment candidates with SAM2.1 on a high-resolution crop to get a tighter mask and box. Useful "
            "for small objects or blobby masks. Accepted labels are tightened automatically at the end.",
            {"ids": _IDS}, ["ids"]))
    tools += [
        _fn("inspect", "Show close-up crops of candidates (mask outlined) to verify them.",
            {"ids": _IDS}, ["ids"]),
        _fn("zoom", "Show a zoomed-in view of a region, with existing candidates drawn. Returns a new view name "
            "you can use as `view` for coordinates in later calls.",
            {"region": _BOX, "view": _VIEW}, ["region"]),
        _fn("overview", "Show the full image with all non-rejected candidates drawn "
            "(yellow = pending, green = accepted).", {}, []),
        _fn("accept", "Accept candidates as final labels of ONE class. Pass all ids of that class at once.",
            {"ids": _IDS, "label": label_prop}, ["ids", "label"]),
        _fn("reject", "Reject candidates (wrong class, background, duplicate, partial or merged mask).",
            {"ids": _IDS, "reason": {"type": "string"}}, ["ids"]),
        _fn("add_box", "LAST RESORT when segmentation keeps failing: add a label from your own box.",
            {"box": _BOX, "view": _VIEW, "label": label_prop, "reason": {"type": "string"}},
            ["box", "label"]),
        _fn("finish", "Finish this image when every object of the listed classes is labeled and nothing is "
            "pending. Set needs_review if you are unsure about anything.",
            {"needs_review": {"type": "boolean"}, "notes": {"type": "string"}}, []),
    ]
    return tools


# =========================================================================== argument parsing

def parse_arguments(raw) -> dict:
    if isinstance(raw, dict):
        return raw
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return {}
    try:
        val = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        try:
            val = ast.literal_eval(raw)
        except (ValueError, SyntaxError) as e:
            raise ToolError(f"arguments are not valid JSON: {raw[:200]}") from e
    if not isinstance(val, dict):
        raise ToolError("arguments must be a JSON object")
    return val


def _ids(args) -> list[int]:
    raw = args.get("ids", args.get("id"))
    if raw is None:
        raise ToolError("missing `ids`")
    if isinstance(raw, (int, float, str)):
        raw = str(raw).replace("#", " ").replace(",", " ").split()
    out = []
    for v in raw:
        try:
            out.append(int(str(v).strip().lstrip("#")))
        except ValueError as e:
            raise ToolError(f"bad id {v!r}") from e
    if not out:
        raise ToolError("`ids` is empty")
    return list(dict.fromkeys(out))


def _numbers(raw, n: int, what: str) -> list[float]:
    if isinstance(raw, dict):
        keys = ["x1", "y1", "x2", "y2"] if n == 4 else ["x", "y"]
        raw = [raw.get(k) for k in keys]
    if isinstance(raw, str):
        raw = raw.replace("[", " ").replace("]", " ").replace(",", " ").split()
    flat = list(np.asarray(raw, dtype=np.float64).reshape(-1)) if raw is not None else []
    if len(flat) != n:
        raise ToolError(f"`{what}` must have {n} numbers, got {raw!r}")
    return flat


def _box(ctx: ToolContext, args, key="box", view_key="view") -> np.ndarray:
    b = _numbers(args.get(key), 4, key)
    if ctx.cfg.vlm.box_order == "yxyx":
        b = [b[1], b[0], b[3], b[2]]
    if max(b) <= 1.0 + 1e-6 and min(b) >= 0:  # model answered in 0-1: be forgiving
        b = [v * 1000 for v in b]
    x1, x2 = sorted([min(1000, max(0, b[0])), min(1000, max(0, b[2]))])
    y1, y2 = sorted([min(1000, max(0, b[1])), min(1000, max(0, b[3]))])
    if x2 - x1 < 1 or y2 - y1 < 1:
        raise ToolError(f"`{key}` is empty: {b}")
    region = ctx.session.view(args.get(view_key))
    return norm1000_to_px([x1, y1, x2, y2], region)


def _point(ctx: ToolContext, args) -> np.ndarray:
    p = _numbers(args.get("point"), 2, "point")
    if ctx.cfg.vlm.box_order == "yxyx":
        p = [p[1], p[0]]
    p = [min(1000, max(0, v)) for v in p]
    return point1000_to_px(p, ctx.session.view(args.get("view")))


def _fmt_ids(ids, limit=40) -> str:
    s = ", ".join(f"#{i}" for i in ids[:limit])
    return s + (f" ... (+{len(ids) - limit})" if len(ids) > limit else "")


def _describe(ctx: ToolContext, ids: list[int], limit: int = 30) -> str:
    s = ctx.session
    lines = [s.candidates[i].short(s.W, s.H) for i in ids[:limit]]
    if len(ids) > limit:
        lines.append(f"... and {len(ids) - limit} more")
    return "\n".join(lines)


def _view_caption(name: str, ctx: ToolContext) -> str:
    r = ctx.session.views[name]
    return (f"view '{name}' = region {px_to_norm1000(r, ctx.session.views['full'])} of the full image "
            f"(coordinates with view='{name}' are 0-1000 of THIS image)")


# =========================================================================== SAM helpers

def _sam3(ctx: ToolContext, crop, phrases, **kw):
    t = time.perf_counter()
    try:
        return ctx.sam3.segment(crop, phrases, **kw)
    finally:
        ctx.sam_seconds += time.perf_counter() - t


def _sam2(ctx: ToolContext, **kw):
    t = time.perf_counter()
    try:
        return ctx.sam2.predict(ctx.image, **kw)
    finally:
        ctx.sam_seconds += time.perf_counter() - t


def run_sam3_region(ctx: ToolContext, phrases: list[str], region, tiles: int = 1,
                    score_threshold: float | None = None) -> list[list[Detection]]:
    """SAM3 on a region (optionally tiled), results in full-image px, tile fragments removed."""
    s, cfg = ctx.session, ctx.cfg
    tiles_px = make_tiles(region, tiles, cfg.agent.tile_overlap)
    per_phrase: list[list[tuple[Detection, tuple]]] = [[] for _ in phrases]
    for t in tiles_px:
        x0, y0, x1, y1 = int_region(t, s.W, s.H)
        if x1 - x0 < 16 or y1 - y0 < 16:
            continue
        res = _sam3(ctx, s.image[y0:y1, x0:x1], phrases, score_threshold=score_threshold)
        for p, dets in enumerate(res):
            per_phrase[p] += [(d.shifted(x0, y0), (x0, y0, x1, y1)) for d in dets]
    out = []
    for items in per_phrase:
        out.append(_drop_tile_fragments(items, region) if len(tiles_px) > 1 else [d for d, _ in items])
    return out


def _drop_tile_fragments(items, region) -> list[Detection]:
    """A detection touching an inner tile edge that lies inside a bigger detection is a fragment."""
    rx0, ry0, rx1, ry1 = region
    items = sorted(items, key=lambda it: -box_area(it[0].box))
    kept: list[Detection] = []
    for d, (x0, y0, x1, y1) in items:
        b = d.box
        touches_cut = ((b[0] <= x0 + 2 and x0 > rx0 + 2) or (b[1] <= y0 + 2 and y0 > ry0 + 2) or
                       (b[2] >= x1 - 2 and x1 < rx1 - 2) or (b[3] >= y1 - 2 and y1 < ry1 - 2))
        if touches_cut:
            inside = False
            for k in kept:
                ix = max(0.0, min(b[2], k.box[2]) - max(b[0], k.box[0]))
                iy = max(0.0, min(b[3], k.box[3]) - max(b[1], k.box[1]))
                if box_area(b) > 0 and ix * iy / box_area(b) > 0.8:
                    inside = True
                    break
            if inside:
                continue
        kept.append(d)
    return kept


def sam2_agrees(cfg, box, det: Detection) -> tuple[bool, str]:
    """Does a box-prompted SAM2.1 mask describe the same object as `box`?

    Mask IoU is a bad test here: for small objects the low-res SAM3 blob is much
    bigger than the true object, which is exactly when tightening helps most.
    Instead: the new mask must lie inside the (slightly grown) box and its box
    must not be much smaller or bigger.
    """
    if det is None or det.mask is None:
        return False, "no mask"
    grown = np.asarray(box, dtype=np.float64) + np.array([-1, -1, 1, 1]) * (
        0.1 * max(box[2] - box[0], box[3] - box[1]) + 2)
    m = det.mask
    x0, y0, x1, y1 = int(np.floor(grown[0])), int(np.floor(grown[1])), int(np.ceil(grown[2])), int(np.ceil(grown[3]))
    inside = m.window(max(0, x0), max(0, y0), max(x1, x0 + 1), max(y1, y0 + 1)).sum() / max(1, m.area)
    ratio = box_area(det.box) / max(1e-6, box_area(box))
    # low-res masks of tiny objects are blobs much larger than the object itself
    min_ratio = cfg.min_area_ratio if max(box[2] - box[0], box[3] - box[1]) >= 32 else cfg.min_area_ratio / 4
    ok = inside >= cfg.min_inside and min_ratio <= ratio <= cfg.max_area_ratio
    return ok, f"inside {inside:.2f}, area ratio {ratio:.2f}"


def tighten_candidate(ctx: ToolContext, c: Candidate) -> str:
    det = _sam2(ctx, box=c.box)
    ok, info = sam2_agrees(ctx.cfg.sam2, c.box, det)
    if not ok:
        return f"#{c.id}: kept original (SAM2.1 result rejected: {info})"
    before = px_to_norm1000(c.box, ctx.session.views["full"])
    c.box, c.mask, c.tightened = det.box, det.mask, True
    after = px_to_norm1000(c.box, ctx.session.views["full"])
    return f"#{c.id}: tightened {before} -> {after} ({info})"


# =========================================================================== tools

def t_segment(ctx: ToolContext, args) -> ToolResult:
    s, cfg = ctx.session, ctx.cfg
    phrase = str(args.get("phrase", "")).strip()
    if not phrase:
        raise ToolError("`phrase` is required")
    if len(phrase.split()) > 6:
        raise ToolError("SAM3 needs a SHORT noun phrase (1-3 words). Describe the object, not the scene.")
    view_name = (args.get("view") or "full").strip()
    region = _box(ctx, args, "region") if args.get("region") is not None else s.view(view_name)
    tiles = int(min(4, max(1, int(args.get("tiles") or 1))))
    min_score = args.get("min_score")
    dets = run_sam3_region(ctx, [phrase], region, tiles, float(min_score) if min_score is not None else None)[0]
    new_ids, matched = s.add_detections(dets, "segment")
    vname = s.new_view(region) if args.get("region") is not None else view_name
    lines = [f"SAM3 '{phrase}' on {'region ' + vname if args.get('region') is not None else 'view ' + vname}"
             f"{f' ({tiles}x{tiles} tiles)' if tiles > 1 else ''}: {len(dets)} detections, "
             f"{len(new_ids)} new, {len(matched)} already known ({_fmt_ids(matched)})."]
    if new_ids:
        lines.append("New candidates:\n" + _describe(ctx, new_ids))
    img = render_view(s.image, s.views[vname], s.visible(), cfg.vlm.max_image_side,
                      max_upscale=4.0, highlight=set(new_ids))
    return ToolResult("\n".join(lines), [(f"segment '{phrase}': {_view_caption(vname, ctx)}. "
                                          f"New candidates in cyan.", img)])


def t_segment_at(ctx: ToolContext, args) -> ToolResult:
    s, cfg = ctx.session, ctx.cfg
    phrase = str(args.get("phrase") or "object").strip()
    box = _box(ctx, args) if args.get("box") is not None else None
    point = _point(ctx, args) if args.get("point") is not None else None
    if box is None and point is None:
        raise ToolError("give a `box` (preferred) or a `point`")
    det, how = None, ""
    if ctx.sam2 is not None:
        pts = [point] if point is not None else None
        det = _sam2(ctx, box=box, points=pts, point_labels=[1] if pts else None)
        if det is not None and box is None:  # point only: refine on a crop around what we found
            refined = _sam2(ctx, box=det.box, points=pts, point_labels=[1])
            det = refined or det
        how = "SAM2.1"
    else:
        if box is None:
            raise ToolError("point prompts need SAM2.1, which is not enabled. Give a `box`.")
        region = expand_box(box, cfg.agent.segment_at_margin, 128, s.W, s.H)
        x0, y0, x1, y1 = int_region(region, s.W, s.H)
        kw = {}
        if ctx.sam3.supports_boxes:
            kw = {"boxes": [[box[0] - x0, box[1] - y0, box[2] - x0, box[3] - y0]], "box_labels": [1]}
        res = _sam3(ctx, s.image[y0:y1, x0:x1], [phrase], score_threshold=0.05, **kw)[0]
        best = max(res, key=lambda d: box_iou(d.shifted(x0, y0).box, box), default=None)
        if best is not None and box_iou(best.shifted(x0, y0).box, box) >= 0.3:
            det = best.shifted(x0, y0)
        how = "SAM3 on a crop"
    if det is None:
        return ToolResult(f"{how} found nothing there. Try a different box or phrase, or use add_box.")
    det.phrase = phrase
    if box is not None and box_iou(det.box, box) < 0.2:
        warn = (f" WARNING: the mask box {px_to_norm1000(det.box, s.views['full'])} barely overlaps your box - "
                f"check it.")
    else:
        warn = ""
    new_ids, matched = s.add_detections([det], "segment_at")
    cid = (new_ids or matched)[0]
    c = s.candidates[cid]
    if not new_ids:
        msg = f"{how}: this is the same object as existing candidate #{cid} ({c.status})."
    else:
        msg = f"{how}: new candidate #{cid}.{warn}"
    grid = crop_grid(s.image, [c], cfg.agent.grid_cell_px * 2, cfg.agent.crop_margin, cfg.agent.min_crop_px)
    return ToolResult(msg + "\n" + c.short(s.W, s.H), [(f"close-up of #{cid}", grid)])


def t_tighten(ctx: ToolContext, args) -> ToolResult:
    if ctx.sam2 is None:
        raise ToolError("SAM2.1 is not enabled")
    s, cfg = ctx.session, ctx.cfg
    ids = _ids(args)[: cfg.agent.inspect_max]
    cands = [s.get(i) for i in ids]
    lines = [tighten_candidate(ctx, c) for c in cands]
    grid = crop_grid(s.image, cands, cfg.agent.grid_cell_px, cfg.agent.crop_margin, cfg.agent.min_crop_px)
    return ToolResult("\n".join(lines), [("after tighten: " + _fmt_ids(ids), grid)])


def t_inspect(ctx: ToolContext, args) -> ToolResult:
    s, cfg = ctx.session, ctx.cfg
    ids = _ids(args)
    extra = ""
    if len(ids) > cfg.agent.inspect_max:
        extra = f"\n(only the first {cfg.agent.inspect_max} shown; call inspect again for the rest)"
        ids = ids[: cfg.agent.inspect_max]
    cands = [s.get(i) for i in ids]
    grid = crop_grid(s.image, cands, cfg.agent.grid_cell_px, cfg.agent.crop_margin, cfg.agent.min_crop_px)
    return ToolResult(_describe(ctx, ids) + extra, [("close-ups of " + _fmt_ids(ids), grid)])


def t_zoom(ctx: ToolContext, args) -> ToolResult:
    s, cfg = ctx.session, ctx.cfg
    region = _box(ctx, args, "region")
    # keep at least 32 px so the zoom stays meaningful
    region = expand_box(region, 0.0, 64, s.W, s.H)
    name = s.new_view(region, "z")
    img = render_view(s.image, region, s.visible(), cfg.vlm.max_image_side, max_upscale=6.0)
    inside = [c.id for c in s.visible() if c.box[2] > region[0] and c.box[0] < region[2]
              and c.box[3] > region[1] and c.box[1] < region[3]]
    return ToolResult(f"Zoomed: {_view_caption(name, ctx)}. Candidates here: {_fmt_ids(inside) or 'none'}.",
                      [(_view_caption(name, ctx), img)])


def t_overview(ctx: ToolContext, args) -> ToolResult:
    s, cfg = ctx.session, ctx.cfg
    img = render_view(s.image, s.views["full"], s.visible(), cfg.vlm.max_image_side)
    pend = [c.id for c in s.by_status("pending")]
    txt = "Overview of view 'full'."
    if pend:
        txt += "\nPending:\n" + _describe(ctx, pend)
    return ToolResult(txt, [("overview: view 'full' with candidates", img)])


def t_accept(ctx: ToolContext, args) -> ToolResult:
    s, cfg = ctx.session, ctx.cfg
    label = str(args.get("label", "")).strip()
    names = {n.lower(): n for n in cfg.label_names}
    if label.lower() not in names:
        raise ToolError(f"unknown label '{label}'. Valid labels: {', '.join(cfg.label_names)}")
    label = names[label.lower()]
    ok, missing = [], []
    for i in _ids(args):
        if i not in s.candidates:
            missing.append(i)
            continue
        c = s.candidates[i]
        c.status, c.label = "accepted", label
        ok.append(i)
    msg = f"Accepted as '{label}': {_fmt_ids(ok) or 'nothing'}."
    if missing:
        msg += f" Unknown ids: {_fmt_ids(missing)}."
    return ToolResult(msg)


def t_reject(ctx: ToolContext, args) -> ToolResult:
    s = ctx.session
    reason = str(args.get("reason", "")).strip()
    ok, missing = [], []
    for i in _ids(args):
        if i not in s.candidates:
            missing.append(i)
            continue
        c = s.candidates[i]
        c.status, c.label, c.note = "rejected", None, reason
        ok.append(i)
    msg = f"Rejected: {_fmt_ids(ok) or 'nothing'}."
    if missing:
        msg += f" Unknown ids: {_fmt_ids(missing)}."
    return ToolResult(msg)


def t_add_box(ctx: ToolContext, args) -> ToolResult:
    s, cfg = ctx.session, ctx.cfg
    label = str(args.get("label", "")).strip()
    names = {n.lower(): n for n in cfg.label_names}
    if label.lower() not in names:
        raise ToolError(f"unknown label '{label}'. Valid labels: {', '.join(cfg.label_names)}")
    label = names[label.lower()]
    box = _box(ctx, args)
    reason = str(args.get("reason", "")).strip()
    det, source = None, "vlm_box"
    if ctx.sam2 is not None:
        d2 = _sam2(ctx, box=box)
        if sam2_agrees(cfg.sam2, box, d2)[0]:
            det, source = d2, "vlm_box+sam2"
    if det is None:
        det = Detection(box=box, score=0.0, mask=None)
    new_ids, matched = s.add_detections([det], source)
    cid = (new_ids or matched)[0]
    c = s.candidates[cid]
    c.status, c.label, c.note = "accepted", label, reason
    if source == "vlm_box" and cfg.agent.flag_vlm_boxes:
        c.needs_review = True
    how = "refined by SAM2.1" if source.endswith("sam2") else "box only, flagged for review"
    return ToolResult(f"Added #{cid} as '{label}' ({how}).")


def t_finish(ctx: ToolContext, args) -> ToolResult:
    s, cfg = ctx.session, ctx.cfg
    pend = [c.id for c in s.by_status("pending")]
    if pend and s.finish_attempts == 0:
        s.finish_attempts += 1
        return ToolResult(f"Not finished: {len(pend)} candidates are still pending ({_fmt_ids(pend)}). "
                          f"Accept or reject them, then call finish again.")
    finalize_pending(s, cfg)
    if bool(args.get("needs_review")):
        s.review_reasons.append("VLM asked for review")
    s.notes = str(args.get("notes", "") or "")
    s.finished = True
    return ToolResult("Finished.")


def finalize_pending(s: ImageSession, cfg):
    pend = s.by_status("pending")
    if not pend:
        return
    if cfg.agent.pending_at_finish == "reject":
        for c in pend:
            c.status, c.note = "rejected", "auto: left pending"
    else:
        s.review_reasons.append(f"{len(pend)} candidates left unverified")


TOOLS = {
    "segment": t_segment, "segment_at": t_segment_at, "tighten": t_tighten, "inspect": t_inspect,
    "zoom": t_zoom, "overview": t_overview, "accept": t_accept, "reject": t_reject,
    "add_box": t_add_box, "finish": t_finish,
}


def execute_tool(ctx: ToolContext, name: str, raw_args) -> ToolResult:
    ctx.session.tool_counts[name] += 1
    fn = TOOLS.get(name)
    if fn is None:
        return ToolResult(f"ERROR: unknown tool '{name}'. Available: {', '.join(TOOLS)}")
    try:
        res = fn(ctx, parse_arguments(raw_args))
    except ToolError as e:
        res = ToolResult(f"ERROR: {e}")
    except Exception as e:  # backend failure: tell the model, keep going
        res = ToolResult(f"ERROR: tool failed ({type(e).__name__}: {e})")
        ctx.session.review_reasons.append(f"tool {name} crashed: {type(e).__name__}")
    if name not in ("finish",):
        res.text += "\n" + ctx.session.summary()
    return res
