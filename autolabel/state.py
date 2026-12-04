"""Per-image labeling state: candidates, views and the final annotations."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from .backends.base import Detection
from .geometry import CroppedMask, box_iou, mask_iou, mask_polygons, px_to_norm1000


@dataclass
class Candidate:
    id: int
    box: np.ndarray
    score: float
    mask: CroppedMask | None
    phrases: list[str]
    source: str
    status: str = "pending"          # pending | accepted | rejected
    label: str | None = None
    note: str = ""
    tightened: bool = False
    needs_review: bool = False

    def short(self, w: int, h: int) -> str:
        b = px_to_norm1000(self.box, (0, 0, w, h))
        phr = "/".join(self.phrases) if self.phrases else self.source
        lab = f" label={self.label}" if self.label else ""
        return f"#{self.id} [{self.status}{lab}] sam='{phr}' score={self.score:.2f} box={b}"


class ToolError(Exception):
    """Raised by tools; the message is returned to the VLM so it can correct itself."""


@dataclass
class ImageSession:
    path: str
    image: np.ndarray
    dedup_iou: float = 0.7
    candidates: dict[int, Candidate] = field(default_factory=dict)
    views: dict[str, np.ndarray] = field(default_factory=dict)
    finished: bool = False
    finish_attempts: int = 0
    review_reasons: list[str] = field(default_factory=list)
    notes: str = ""
    tool_counts: Counter = field(default_factory=Counter)
    _next_id: int = 1
    _next_view: int = 1

    def __post_init__(self):
        self.H, self.W = self.image.shape[:2]
        self.views["full"] = np.array([0.0, 0.0, float(self.W), float(self.H)])

    # ------------------------------------------------------------------ views
    def new_view(self, region, prefix: str = "v") -> str:
        name = f"{prefix}{self._next_view}"
        self._next_view += 1
        self.views[name] = np.asarray(region, dtype=np.float64)
        return name

    def view(self, name: str | None) -> np.ndarray:
        name = (name or "full").strip()
        if name not in self.views:
            raise ToolError(f"unknown view '{name}'. Known views: {', '.join(self.views)}")
        return self.views[name]

    # ------------------------------------------------------------------ candidates
    def get(self, cid: int) -> Candidate:
        if cid not in self.candidates:
            raise ToolError(f"no candidate #{cid}")
        return self.candidates[cid]

    def find_duplicate(self, det: Detection) -> int | None:
        best, best_iou = None, 0.0
        for c in self.candidates.values():
            if box_iou(c.box, det.box) < 0.3:
                continue
            if c.mask is not None and det.mask is not None:
                iou = mask_iou(c.mask, det.mask)
            else:
                iou = box_iou(c.box, det.box)
            if iou >= self.dedup_iou and iou > best_iou:
                best, best_iou = c.id, iou
        return best

    def add_detections(self, dets: list[Detection], source: str) -> tuple[list[int], list[int]]:
        """Add detections as pending candidates. Returns (new_ids, ids_of_existing_matches)."""
        new_ids, matched = [], []
        for d in dets:
            dup = self.find_duplicate(d)
            if dup is not None:
                c = self.candidates[dup]
                if d.phrase and d.phrase not in c.phrases:
                    c.phrases.append(d.phrase)
                if c.status == "pending" and d.score > c.score and not c.tightened:
                    c.box, c.mask, c.score = d.box, d.mask, d.score
                if dup not in matched:
                    matched.append(dup)
                continue
            cid = self._next_id
            self._next_id += 1
            self.candidates[cid] = Candidate(cid, np.asarray(d.box, dtype=np.float64), float(d.score), d.mask,
                                             [d.phrase] if d.phrase else [], source)
            new_ids.append(cid)
        return new_ids, matched

    def by_status(self, status: str) -> list[Candidate]:
        return [c for c in self.candidates.values() if c.status == status]

    def visible(self) -> list[Candidate]:
        return [c for c in self.candidates.values() if c.status != "rejected"]

    def summary(self) -> str:
        pend = self.by_status("pending")
        acc = self.by_status("accepted")
        rej = self.by_status("rejected")
        per = Counter(c.label for c in acc)
        acc_txt = ", ".join(f"{k} x{v}" for k, v in sorted(per.items())) or "none"
        ids = ", ".join(f"#{c.id}" for c in pend[:30]) + (" ..." if len(pend) > 30 else "")
        return (f"STATUS: {len(pend)} pending [{ids}] | {len(acc)} accepted ({acc_txt}) | "
                f"{len(rej)} rejected")

    # ------------------------------------------------------------------ output
    def annotations(self, polygon_tolerance: float = 1.0) -> list[dict]:
        out = []
        for c in sorted(self.by_status("accepted"), key=lambda c: c.id):
            polys = mask_polygons(c.mask, polygon_tolerance) if c.mask is not None else []
            area = float(c.mask.area) if c.mask is not None else float((c.box[2] - c.box[0]) * (c.box[3] - c.box[1]))
            out.append({
                "id": c.id,
                "label": c.label,
                "bbox": [round(float(v), 2) for v in c.box],
                "score": round(c.score, 4),
                "source": c.source,
                "sam_phrases": c.phrases,
                "tightened": c.tightened,
                "needs_review": c.needs_review,
                "area": area,
                "polygons": polys,
            })
        return out
