"""The per-image labeling loop: SAM3 prepass -> VLM with tools -> SAM2.1 auto-tighten."""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from .prompts import NUDGE, system_prompt
from .render import render_view, to_data_url, render_region
from .state import ImageSession
from .tools import (ToolContext, execute_tool, finalize_pending, run_sam3_region, tighten_candidate,
                    tool_schemas)
from .vlm import image_part, parse_text_tool_calls, prune_images, strip_images_for_trace


def load_rgb(path: str | Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"cannot read image {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


class LabelingAgent:
    def __init__(self, cfg, sam3, sam2, vlm):
        self.cfg, self.sam3, self.sam2, self.vlm = cfg, sam3, sam2, vlm
        self.tools = tool_schemas(cfg, cfg.label_names, sam2 is not None)
        self.tool_names = {t["function"]["name"] for t in self.tools}
        self.system = system_prompt(cfg, sam2 is not None)

    # ------------------------------------------------------------------ prepass
    def _prepass(self, ctx: ToolContext) -> str:
        s, cfg = ctx.session, self.cfg
        lines = []
        full = s.views["full"]
        phrases, owners = [], []
        for spec in cfg.labels:
            for p in spec.sam_prompts:
                if p not in phrases:
                    phrases.append(p)
                    owners.append(spec)
        passes = [1] + ([cfg.agent.prepass_tiles] if cfg.agent.prepass_tiles > 1 else [])
        for tiles in passes:
            results = run_sam3_region(ctx, phrases, full, tiles)
            for phrase, spec, dets in zip(phrases, owners, results):
                if spec.min_score is not None:
                    dets = [d for d in dets if d.score >= spec.min_score]
                new_ids, _ = s.add_detections(dets, "prepass")
                if tiles == 1:
                    lines.append(f"'{phrase}' (for {spec.name}): {len(dets)} hits")
                elif new_ids:
                    lines.append(f"'{phrase}' {tiles}x{tiles} tiles: +{len(new_ids)} new")
        thr = cfg.agent.auto_accept_score
        if thr is not None:
            phrase_owner = {}
            for spec in cfg.labels:
                for p in spec.sam_prompts:
                    phrase_owner.setdefault(p, set()).add(spec.name)
            for c in s.by_status("pending"):
                owners_c = set().union(*[phrase_owner.get(p, set()) for p in c.phrases]) if c.phrases else set()
                if c.score >= thr and len(owners_c) == 1:
                    c.status, c.label = "accepted", next(iter(owners_c))
        return "; ".join(lines)

    # ------------------------------------------------------------------ first message
    def _first_message(self, ctx: ToolContext, prepass_txt: str) -> dict:
        s, cfg = ctx.session, self.cfg
        q = cfg.vlm.jpeg_quality
        clean, _, _ = render_region(s.image, s.views["full"], cfg.vlm.max_image_side)
        parts = [{"type": "text", "text": f"Label image '{Path(s.path).name}' ({s.W}x{s.H} px).\n"
                                          f"Image 1: the original (view 'full')."},
                 image_part(to_data_url(clean, q))]
        if cfg.agent.prepass:
            cands = sorted(s.candidates.values(), key=lambda c: -c.score)
            n = cfg.agent.max_candidates_listed
            table = "\n".join(c.short(s.W, s.H) for c in cands[:n])
            more = f"\n... {len(cands) - n} more (see the overlay, use inspect)" if len(cands) > n else ""
            overlay = render_view(s.image, s.views["full"], s.visible(), cfg.vlm.max_image_side)
            parts += [{"type": "text", "text": f"SAM3 prepass: {prepass_txt}.\n"
                                               f"Image 2: same view 'full' with the {len(cands)} candidates drawn."},
                      image_part(to_data_url(overlay, q)),
                      {"type": "text", "text": f"Candidates:\n{table or '(none)'}{more}\n\n{s.summary()}\n"
                                               f"Verify them, find anything missing, then finish."}]
        else:
            parts.append({"type": "text", "text": "No candidates yet. Start with `segment` for each class."})
        return {"role": "user", "content": parts}

    # ------------------------------------------------------------------ main loop
    def run(self, path: str | Path, image: np.ndarray | None = None) -> dict:
        cfg = self.cfg
        t_start = time.perf_counter()
        image = load_rgb(path) if image is None else image
        session = ImageSession(str(path), image, dedup_iou=cfg.agent.dedup_iou)
        ctx = ToolContext(cfg, self.sam3, self.sam2, session)
        sam_only = self.vlm is None
        prepass_txt = self._prepass(ctx) if (cfg.agent.prepass or sam_only) else ""
        if sam_only:
            self._sam_only(session)
            messages = []
        else:
            messages = [{"role": "system", "content": self.system}, self._first_message(ctx, prepass_txt)]
        trace, vlm_seconds, tokens = [], 0.0, [0, 0]
        nudges, turn = 0, 0
        for turn in range(1, (0 if sam_only else cfg.agent.max_turns) + 1):
            prune_images(messages, cfg.agent.keep_last_images)
            t0 = time.perf_counter()
            reply = self.vlm.chat(messages, self.tools)
            vlm_seconds += time.perf_counter() - t0
            tokens[0] += reply.prompt_tokens
            tokens[1] += reply.completion_tokens
            calls = reply.tool_calls or parse_text_tool_calls(reply.content, self.tool_names)
            if not calls:
                nudges += 1
                trace.append({"turn": turn, "text": reply.content, "calls": []})
                messages.append({"role": "assistant", "content": reply.content or ""})
                if nudges > cfg.agent.max_nudges:
                    session.review_reasons.append("VLM stopped calling tools")
                    break
                messages.append({"role": "user", "content": NUDGE + "\n" + session.summary()})
                continue
            native = all(c.native for c in calls) and not cfg.vlm.tool_results_as_user
            if native:
                messages.append({"role": "assistant", "content": reply.content or None, "tool_calls": [
                    {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}}
                    for c in calls]})
            else:
                content = reply.content or ""
                if all(c.native for c in calls):  # native calls replayed as text
                    content += "".join(f'\n<tool_call>{{"name": "{c.name}", "arguments": {c.arguments}}}</tool_call>'
                                       for c in calls)
                messages.append({"role": "assistant", "content": content})
            images, texts, step = [], [], {"turn": turn, "text": reply.content, "calls": []}
            for call in calls:
                if session.finished:
                    break
                res = execute_tool(ctx, call.name, call.arguments)
                step["calls"].append({"name": call.name, "arguments": call.arguments, "result": res.text})
                if native:
                    messages.append({"role": "tool", "tool_call_id": call.id, "content": res.text})
                else:
                    texts.append(f"[{call.name}] {res.text}")
                images += res.images
            trace.append(step)
            if not native:
                messages.append({"role": "user", "content": "Tool results:\n" + "\n\n".join(texts)})
            if images and not session.finished:
                parts = [{"type": "text", "text": "Images returned by the tools:"}]
                for caption, img in images:
                    parts += [{"type": "text", "text": caption},
                              image_part(to_data_url(img, cfg.vlm.jpeg_quality))]
                messages.append({"role": "user", "content": parts})
            if session.finished:
                break
        if not session.finished:
            if turn >= cfg.agent.max_turns:
                session.review_reasons.append("max turns reached")
            finalize_pending(session, cfg)

        tighten_log = self._auto_tighten(ctx)
        annotations = session.annotations(cfg.output.polygon_tolerance)
        if any(a["needs_review"] for a in annotations):
            session.review_reasons.append("contains box-only labels")
        return {
            "image": str(path),
            "width": session.W,
            "height": session.H,
            "status": "done",
            "mode": "sam_only" if sam_only else "vlm",
            "finished_by_vlm": session.finished and not sam_only,
            "review": bool(session.review_reasons),
            "review_reasons": sorted(set(session.review_reasons)),
            "notes": session.notes,
            "annotations": annotations,
            "rejected": [{"id": c.id, "bbox": [round(float(v), 1) for v in c.box], "phrases": c.phrases,
                          "reason": c.note} for c in session.by_status("rejected")],
            "stats": {
                "turns": turn,
                "tool_calls": dict(session.tool_counts),
                "vlm_seconds": round(vlm_seconds, 2),
                "sam_seconds": round(ctx.sam_seconds, 2),
                "total_seconds": round(time.perf_counter() - t_start, 2),
                "prompt_tokens": tokens[0],
                "completion_tokens": tokens[1],
                "auto_tighten": tighten_log,
            },
            "_trace": trace,
            "_messages": strip_images_for_trace(messages),
        }

    def _sam_only(self, s: ImageSession) -> None:
        """No VLM: keep prepass hits whose phrase belongs to exactly one label."""
        cfg = self.cfg
        thr = cfg.agent.auto_accept_score if cfg.agent.auto_accept_score is not None else cfg.sam3.score_threshold
        owners_of: dict[str, set] = {}
        for spec in cfg.labels:
            for p in spec.sam_prompts:
                owners_of.setdefault(p, set()).add(spec.name)
        ambiguous = 0
        for c in s.by_status("pending"):
            owners = set().union(*[owners_of.get(p, set()) for p in c.phrases]) if c.phrases else set()
            if len(owners) == 1 and c.score >= thr:
                c.status, c.label = "accepted", next(iter(owners))
            elif len(owners) > 1:
                ambiguous += 1
            else:
                c.status, c.note = "rejected", "sam-only: below threshold"
        if ambiguous:
            s.review_reasons.append(f"{ambiguous} candidates match several labels")
        s.notes = "SAM-only mode (no VLM)"
        s.finished = True

    def _auto_tighten(self, ctx: ToolContext) -> list[str]:
        cfg = self.cfg
        if self.sam2 is None or cfg.sam2.auto_tighten == "off":
            return []
        log = []
        for c in ctx.session.by_status("accepted"):
            if c.tightened:
                continue
            side = max(c.box[2] - c.box[0], c.box[3] - c.box[1])
            if cfg.sam2.auto_tighten == "small" and side > cfg.sam2.small_max_side_px:
                continue
            try:
                log.append(tighten_candidate(ctx, c))
            except Exception as e:  # never lose a label because refinement failed
                log.append(f"#{c.id}: tighten failed ({type(e).__name__}: {e})")
        return log
