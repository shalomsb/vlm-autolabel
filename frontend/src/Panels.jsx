import React, { useEffect, useMemo, useRef, useState } from "react";

export const STATUS = {
  todo: { label: "to do", color: "var(--text-2)" },
  review: { label: "review", color: "var(--warn)" },
  ok: { label: "auto ok", color: "var(--accent-2)" },
  verified: { label: "approved", color: "var(--ok)" },
  error: { label: "error", color: "var(--err)" },
};

const ROW_H = 26;

// ---------------------------------------------------------------------------- image list (virtualized)
export function ImageList({ images, currentKey, onPick }) {
  const ref = useRef(null);
  const [scroll, setScroll] = useState(0);
  const [height, setHeight] = useState(400);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setHeight(el.clientHeight));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  // keep the current image in view
  useEffect(() => {
    const i = images.findIndex((im) => im.key === currentKey);
    const el = ref.current;
    if (i < 0 || !el) return;
    const top = i * ROW_H;
    if (top < el.scrollTop || top + ROW_H > el.scrollTop + el.clientHeight) {
      el.scrollTop = Math.max(0, top - el.clientHeight / 2);
    }
  }, [currentKey, images]);
  const first = Math.max(0, Math.floor(scroll / ROW_H) - 5);
  const last = Math.min(images.length, Math.ceil((scroll + height) / ROW_H) + 5);
  return (
    <div className="image-list" ref={ref} onScroll={(e) => setScroll(e.currentTarget.scrollTop)}>
      <div style={{ height: images.length * ROW_H, position: "relative" }}>
        {images.slice(first, last).map((im, k) => {
          const i = first + k;
          return (
            <div key={im.key} className={`image-row ${im.key === currentKey ? "active" : ""}`}
              style={{ top: i * ROW_H }} onClick={() => onPick(im.key)} title={im.rel}>
              <span className="dot" style={{ background: STATUS[im.status].color }} />
              <span className="name">{im.rel}</span>
              {im.edited && <span className="badge edited" title="edited by you">✎</span>}
              {im.status !== "todo" && <span className="count">{im.n}</span>}
            </div>
          );
        })}
      </div>
      {!images.length && <div className="empty-state">no images match</div>}
    </div>
  );
}

// ---------------------------------------------------------------------------- status timeline (from tagger-v2)
export function StatusBar({ images, currentKey, onPick }) {
  const canvasRef = useRef(null);
  useEffect(() => {
    const c = canvasRef.current;
    if (!c) return;
    const r = c.getBoundingClientRect();
    c.width = r.width;
    c.height = r.height;
    const ctx = c.getContext("2d");
    ctx.clearRect(0, 0, c.width, c.height);
    const n = images.length || 1;
    const w = Math.max(1, c.width / n);
    const css = getComputedStyle(document.documentElement);
    const col = (s) => {
      const v = STATUS[s].color.match(/var\((.*)\)/);
      return v ? css.getPropertyValue(v[1]).trim() : STATUS[s].color;
    };
    const colors = Object.fromEntries(Object.keys(STATUS).map((s) => [s, col(s)]));
    images.forEach((im, i) => {
      if (im.status === "todo") return;
      ctx.fillStyle = colors[im.status];
      ctx.fillRect(Math.floor((i / n) * c.width), 6, Math.ceil(w), c.height - 12);
    });
    const ci = images.findIndex((im) => im.key === currentKey);
    if (ci >= 0) {
      ctx.fillStyle = "#ff7847";
      ctx.fillRect(Math.floor(((ci + 0.5) / n) * c.width) - 1, 0, 2, c.height);
    }
  }, [images, currentKey]);
  return (
    <canvas ref={canvasRef} className="tl-bar" onClick={(e) => {
      const r = e.currentTarget.getBoundingClientRect();
      const i = Math.floor(((e.clientX - r.left) / r.width) * images.length);
      if (images[i]) onPick(images[i].key);
    }} />
  );
}

// ---------------------------------------------------------------------------- agent trace
const shortArgs = (raw) => {
  try {
    const o = typeof raw === "string" ? JSON.parse(raw) : raw;
    return Object.entries(o).map(([k, v]) => `${k}=${JSON.stringify(v)}`).join(" ");
  } catch {
    return String(raw);
  }
};

export function TracePanel({ trace }) {
  const [open, setOpen] = useState({});
  if (!trace) return <div className="dim pad">loading...</div>;
  if (!trace.length) return <div className="dim pad">no agent trace for this image</div>;
  return (
    <div className="trace">
      {trace.map((step) => (
        <div key={step.turn} className="trace-turn">
          <div className="trace-head mono">turn {step.turn}</div>
          {step.text && <div className="trace-text">{step.text}</div>}
          {step.calls.map((c, i) => {
            const id = `${step.turn}-${i}`;
            const first = (c.result || "").split("\n")[0];
            return (
              <div key={id} className={`trace-call ${c.result?.startsWith("ERROR") ? "bad" : ""}`}
                onClick={() => setOpen((o) => ({ ...o, [id]: !o[id] }))}>
                <div className="mono"><span className="fn">{c.name}</span> <span className="dim">{shortArgs(c.arguments)}</span></div>
                <div className="res">{open[id] ? <pre>{c.result}</pre> : first}</div>
              </div>
            );
          })}
        </div>
      ))}
    </div>
  );
}

// ---------------------------------------------------------------------------- health pills
export function Health({ health }) {
  if (!health) return null;
  const items = [["VLM", health.vlm], ["SAM3", health.sam3], ["SAM2.1", health.sam2]];
  return (
    <div className="health">
      {items.map(([n, h]) => (
        <span key={n} className="health-pill" title={h?.msg}>
          <span className="dot" style={{
            background: h?.ok === true ? "var(--ok)" : h?.ok === false ? "var(--err)" : "var(--text-2)",
          }} />
          {n}
        </span>
      ))}
    </div>
  );
}

export function useFiltered(images, filter, query) {
  return useMemo(() => {
    const q = query.trim().toLowerCase();
    return images.filter((im) => (filter === "all" || im.status === filter) && (!q || im.rel.toLowerCase().includes(q)));
  }, [images, filter, query]);
}
