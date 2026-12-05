import React, { useCallback, useEffect, useRef, useState } from "react";

// Same palette as tagger-v2, so classes keep their colors across both tools.
const PALETTE = [
  "#5eb1ff", "#4ade80", "#facc15", "#f87171", "#a78bfa",
  "#fb923c", "#22d3ee", "#f472b6", "#34d399", "#fbbf24",
];
export const labelColor = (idx) => (idx < 0 ? "#6b7280" : PALETTE[idx % PALETTE.length]);

const HANDLE = 6; // px

/**
 * Canvas (from tagger-v2, extended):
 *   - renders the image, boxes and mask polygons
 *   - draw new boxes, select / move / resize existing ones
 *   - pan (shift+drag or middle mouse) and zoom (wheel), F = fit
 * Annotations are in IMAGE pixels: { id, labelIdx, x1, y1, x2, y2, polygons, needs_review }.
 */
export default function Canvas({
  imageUrl, imageWidth, imageHeight, annotations, selectedId, onSelect, onCreate, onUpdate,
  activeLabel, showMasks, showTags, labels, busyText, hint,
}) {
  const canvasRef = useRef(null);
  const wrapRef = useRef(null);
  const imgRef = useRef(new Image());
  const [imgReady, setImgReady] = useState(false);
  const [view, setView] = useState({ scale: 1, tx: 0, ty: 0 });
  const interaction = useRef({ mode: "idle" });

  useEffect(() => {
    if (!imageUrl) return;
    setImgReady(false);
    const img = new Image();
    img.onload = () => {
      imgRef.current = img;
      setImgReady(true);
    };
    img.src = imageUrl;
  }, [imageUrl]);

  const fitView = useCallback(() => {
    if (!wrapRef.current || !imageWidth) return;
    const r = wrapRef.current.getBoundingClientRect();
    const s = Math.min(r.width / imageWidth, r.height / imageHeight) * 0.95;
    setView({ scale: s, tx: (r.width - imageWidth * s) / 2, ty: (r.height - imageHeight * s) / 2 });
  }, [imageWidth, imageHeight]);

  useEffect(() => {
    if (imgReady) fitView();
  }, [imgReady, fitView]);

  // ------------------------------------------------------------------ drawing
  const draw = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const { width, height } = canvas;
    ctx.clearRect(0, 0, width, height);
    if (!imgReady) return;

    ctx.save();
    ctx.translate(view.tx, view.ty);
    ctx.scale(view.scale, view.scale);
    ctx.imageSmoothingEnabled = view.scale < 2;
    ctx.drawImage(imgRef.current, 0, 0);

    for (const a of annotations) {
      const color = labelColor(a.labelIdx);
      const isSel = a.id === selectedId;
      if (showMasks && a.polygons && a.polygons.length) {
        ctx.beginPath();
        for (const poly of a.polygons) {
          for (let i = 0; i < poly.length; i += 2) {
            if (i === 0) ctx.moveTo(poly[i] + 0.5, poly[i + 1] + 0.5);
            else ctx.lineTo(poly[i] + 0.5, poly[i + 1] + 0.5);
          }
          ctx.closePath();
        }
        ctx.globalAlpha = isSel ? 0.35 : 0.2;
        ctx.fillStyle = color;
        ctx.fill("evenodd");
        ctx.globalAlpha = 0.9;
        ctx.lineWidth = 1 / view.scale;
        ctx.strokeStyle = color;
        ctx.stroke();
        ctx.globalAlpha = 1;
      }
      ctx.lineWidth = (isSel ? 2.5 : 1.5) / view.scale;
      ctx.strokeStyle = color;
      ctx.setLineDash(a.needs_review ? [6 / view.scale, 4 / view.scale] : []);
      ctx.strokeRect(a.x1, a.y1, a.x2 - a.x1, a.y2 - a.y1);
      ctx.setLineDash([]);
      if (isSel) {
        ctx.fillStyle = color;
        const hs = HANDLE / view.scale;
        for (const [cx, cy] of [[a.x1, a.y1], [a.x2, a.y1], [a.x1, a.y2], [a.x2, a.y2]]) {
          ctx.fillRect(cx - hs / 2, cy - hs / 2, hs, hs);
        }
      }
    }

    const ia = interaction.current;
    if (ia.mode === "drawing") {
      ctx.strokeStyle = labelColor(activeLabel);
      ctx.lineWidth = 1.5 / view.scale;
      ctx.setLineDash([4 / view.scale, 3 / view.scale]);
      ctx.strokeRect(Math.min(ia.x1, ia.x2), Math.min(ia.y1, ia.y2),
        Math.abs(ia.x2 - ia.x1), Math.abs(ia.y2 - ia.y1));
      ctx.setLineDash([]);
    }
    ctx.restore();

    // label tags in screen space (constant size)
    if (showTags) {
      ctx.font = "500 11px Inter, sans-serif";
      for (const a of annotations) {
        const sx = a.x1 * view.scale + view.tx;
        const sy = a.y1 * view.scale + view.ty;
        if ((a.x2 - a.x1) * view.scale < 14) continue;
        const name = labels[a.labelIdx]?.name ?? a.label;
        const text = name + (a.needs_review ? " ?" : "");
        const tw = ctx.measureText(text).width + 8;
        const y = sy - 16 < 0 ? sy + 1 : sy - 16;
        ctx.fillStyle = labelColor(a.labelIdx);
        ctx.fillRect(sx, y, tw, 15);
        ctx.fillStyle = "#0c0d10";
        ctx.fillText(text, sx + 4, y + 11);
      }
    }

    if (busyText) {
      ctx.fillStyle = "rgba(255, 120, 71, 0.08)";
      ctx.fillRect(0, 0, width, height);
      ctx.fillStyle = "#ff7847";
      ctx.font = "600 12px JetBrains Mono, monospace";
      ctx.fillText(busyText, 12, height - 14);
    }
  }, [annotations, selectedId, view, imgReady, activeLabel, showMasks, showTags, labels, busyText]);

  useEffect(() => {
    const onResize = () => {
      const canvas = canvasRef.current;
      const wrap = wrapRef.current;
      if (!canvas || !wrap) return;
      const r = wrap.getBoundingClientRect();
      canvas.width = r.width;
      canvas.height = r.height;
      draw();
    };
    onResize();
    const ro = new ResizeObserver(onResize);
    if (wrapRef.current) ro.observe(wrapRef.current);
    return () => ro.disconnect();
  }, [draw]);

  useEffect(() => { draw(); }, [draw]);

  // ------------------------------------------------------------------ helpers
  const screenToImage = (sx, sy) => {
    const r = canvasRef.current.getBoundingClientRect();
    return { x: (sx - r.left - view.tx) / view.scale, y: (sy - r.top - view.ty) / view.scale };
  };

  const hitTest = (x, y) => {
    // smallest box under the cursor first: small objects sit inside big ones
    const sel = annotations.find((a) => a.id === selectedId);
    if (sel) {
      const hs = HANDLE / view.scale / 2 + 2 / view.scale;
      for (const [hx, hy, name] of [[sel.x1, sel.y1, "tl"], [sel.x2, sel.y1, "tr"],
        [sel.x1, sel.y2, "bl"], [sel.x2, sel.y2, "br"]]) {
        if (Math.abs(x - hx) < hs && Math.abs(y - hy) < hs) return { ann: sel, handle: name };
      }
    }
    const pad = 3 / view.scale;
    const hits = annotations.filter((a) => x >= a.x1 - pad && x <= a.x2 + pad && y >= a.y1 - pad && y <= a.y2 + pad);
    if (!hits.length) return null;
    hits.sort((a, b) => (a.x2 - a.x1) * (a.y2 - a.y1) - (b.x2 - b.x1) * (b.y2 - b.y1));
    return { ann: hits[0], handle: null };
  };

  // ------------------------------------------------------------------ mouse
  const onWheel = (e) => {
    const { x, y } = screenToImage(e.clientX, e.clientY);
    const factor = e.deltaY < 0 ? 1.15 : 1 / 1.15;
    const ns = Math.max(0.02, Math.min(60, view.scale * factor));
    const r = canvasRef.current.getBoundingClientRect();
    setView({ scale: ns, tx: e.clientX - r.left - x * ns, ty: e.clientY - r.top - y * ns });
  };

  const onMouseDown = (e) => {
    if (!imgReady) return;
    const { x, y } = screenToImage(e.clientX, e.clientY);
    if (e.button === 1 || (e.button === 0 && e.shiftKey)) {
      interaction.current = { mode: "panning", sx: e.clientX, sy: e.clientY, tx0: view.tx, ty0: view.ty };
      return;
    }
    if (e.button !== 0) return;
    const hit = hitTest(x, y);
    if (hit && hit.handle) {
      interaction.current = { mode: "resizing", ann: hit.ann, handle: hit.handle, orig: { ...hit.ann } };
    } else if (hit) {
      onSelect(hit.ann.id);
      interaction.current = { mode: "moving", ann: hit.ann, dx: x - hit.ann.x1, dy: y - hit.ann.y1, orig: { ...hit.ann } };
    } else {
      onSelect(null);
      interaction.current = { mode: "drawing", x1: x, y1: y, x2: x, y2: y };
    }
    draw();
  };

  const onMouseMove = (e) => {
    const ia = interaction.current;
    if (ia.mode === "idle") return;
    if (ia.mode === "panning") {
      setView((v) => ({ ...v, tx: ia.tx0 + (e.clientX - ia.sx), ty: ia.ty0 + (e.clientY - ia.sy) }));
      return;
    }
    const { x, y } = screenToImage(e.clientX, e.clientY);
    const cx = Math.max(0, Math.min(imageWidth, x));
    const cy = Math.max(0, Math.min(imageHeight, y));
    if (ia.mode === "drawing") {
      ia.x2 = cx;
      ia.y2 = cy;
      draw();
    } else if (ia.mode === "moving") {
      const w = ia.orig.x2 - ia.orig.x1;
      const h = ia.orig.y2 - ia.orig.y1;
      const nx1 = Math.max(0, Math.min(imageWidth - w, cx - ia.dx));
      const ny1 = Math.max(0, Math.min(imageHeight - h, cy - ia.dy));
      if (Math.abs(nx1 - ia.orig.x1) + Math.abs(ny1 - ia.orig.y1) < 0.5) return;
      ia.moved = true;
      onUpdate(ia.ann.id, { x1: nx1, y1: ny1, x2: nx1 + w, y2: ny1 + h, polygons: [], tightened: false }, false);
    } else if (ia.mode === "resizing") {
      let { x1, y1, x2, y2 } = ia.orig;
      if (ia.handle.includes("l")) x1 = cx;
      if (ia.handle.includes("r")) x2 = cx;
      if (ia.handle.includes("t")) y1 = cy;
      if (ia.handle.includes("b")) y2 = cy;
      ia.moved = true;
      onUpdate(ia.ann.id, {
        x1: Math.min(x1, x2), y1: Math.min(y1, y2), x2: Math.max(x1, x2), y2: Math.max(y1, y2),
        polygons: [], tightened: false,
      }, false);
    }
  };

  const onMouseUp = () => {
    const ia = interaction.current;
    if (ia.mode === "drawing") {
      const x1 = Math.min(ia.x1, ia.x2), y1 = Math.min(ia.y1, ia.y2);
      const x2 = Math.max(ia.x1, ia.x2), y2 = Math.max(ia.y1, ia.y2);
      if ((x2 - x1) * view.scale > 3 && (y2 - y1) * view.scale > 3) onCreate({ x1, y1, x2, y2 });
    } else if ((ia.mode === "moving" || ia.mode === "resizing") && ia.moved) {
      onUpdate(ia.ann.id, {}, true);
    }
    interaction.current = { mode: "idle" };
    draw();
  };

  useEffect(() => {
    const el = wrapRef.current;
    if (!el) return;
    const prevent = (e) => e.preventDefault();
    el.addEventListener("wheel", prevent, { passive: false });
    return () => el.removeEventListener("wheel", prevent);
  }, []);

  useEffect(() => {
    const onKey = (e) => {
      if (["INPUT", "SELECT", "TEXTAREA"].includes(e.target.tagName)) return;
      if (e.key === "f" || e.key === "F") fitView();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [fitView]);

  return (
    <div
      ref={wrapRef}
      className={`canvas-wrap ${interaction.current.mode === "panning" ? "panning" : ""}`}
      onWheel={onWheel}
      onMouseDown={onMouseDown}
      onMouseMove={onMouseMove}
      onMouseUp={onMouseUp}
      onMouseLeave={onMouseUp}
      onContextMenu={(e) => e.preventDefault()}
    >
      <canvas ref={canvasRef} />
      <div className="canvas-overlay">
        <div className="pill">zoom {(view.scale * 100).toFixed(0)}%</div>
        <div className="pill">{imageWidth} × {imageHeight}</div>
        {hint && <div className="pill">{hint}</div>}
      </div>
    </div>
  );
}
