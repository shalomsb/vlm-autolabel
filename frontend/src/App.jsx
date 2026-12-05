import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import Canvas, { labelColor } from "./Canvas.jsx";
import { api } from "./api.js";
import {
  ConfigModal, ExportModal, HelpModal, JobModal, LabelsModal, NewProjectModal, RunModal, Sam3Modal, fmtTime,
} from "./Modals.jsx";
import { Health, ImageList, STATUS, StatusBar, TracePanel, useFiltered } from "./Panels.jsx";

const ACTIVE_JOB = ["starting", "running", "stopping"];
const SOURCE_NAMES = {
  prepass: "sam3", segment: "sam3", segment_at: "sam2", "vlm_box+sam2": "vlm+sam2", vlm_box: "vlm box",
  human: "you", sam3: "sam3",
};

const iou = (a, b) => {
  const ix = Math.max(0, Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1));
  const iy = Math.max(0, Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1));
  const inter = ix * iy;
  const u = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter;
  return u > 0 ? inter / u : 0;
};

export default function App() {
  const [projects, setProjects] = useState([]);
  const [project, setProject] = useState(null);
  const [health, setHealth] = useState(null);
  const [images, setImages] = useState([]);
  const [filter, setFilter] = useState(localStorage.getItem("al.filter") || "all");
  const [query, setQuery] = useState("");
  const [currentKey, setCurrentKey] = useState(null);
  const [info, setInfo] = useState(null);
  const [anns, setAnns] = useState([]);
  const [selectedId, setSelectedId] = useState(null);
  const [activeLabel, setActiveLabel] = useState(0);
  const [trace, setTrace] = useState(null);
  const [rightTab, setRightTab] = useState("labels");
  const [showMasks, setShowMasks] = useState(true);
  const [showTags, setShowTags] = useState(true);
  const [busyText, setBusyText] = useState(null);
  const [job, setJob] = useState(null);
  const [modal, setModal] = useState(null);
  const [toast, setToast] = useState(null);

  const nextId = useRef(1);
  const saveTimer = useRef(null);
  const pending = useRef(null); // {pid, key, anns} waiting to be saved
  const undo = useRef([]);
  const dragBase = useRef(null);
  const annsRef = useRef(anns);
  annsRef.current = anns;

  const labels = project?.labels || [];
  const filtered = useFiltered(images, filter, query);
  const counts = useMemo(() => {
    const c = { all: images.length, todo: 0, review: 0, ok: 0, verified: 0, error: 0 };
    images.forEach((im) => { c[im.status] += 1; });
    return c;
  }, [images]);

  const showToast = (msg, kind = "ok") => {
    setToast({ msg, kind });
    setTimeout(() => setToast(null), 2600);
  };

  // ------------------------------------------------------------------ conversions
  const fromServer = useCallback((a) => ({
    id: nextId.current++,
    label: a.label,
    labelIdx: labels.findIndex((l) => l.name === a.label),
    x1: a.bbox[0], y1: a.bbox[1], x2: a.bbox[2], y2: a.bbox[3],
    polygons: a.polygons || [], score: a.score ?? 1, source: a.source || "human",
    tightened: !!a.tightened, needs_review: !!a.needs_review,
  }), [labels]);

  const toServer = (a) => ({
    label: labels[a.labelIdx]?.name ?? a.label,
    bbox: [a.x1, a.y1, a.x2, a.y2], polygons: a.polygons || [], score: a.score ?? 1,
    source: a.source || "human", tightened: !!a.tightened, needs_review: !!a.needs_review,
  });

  // ------------------------------------------------------------------ loading
  const loadProjects = useCallback(async (selectId) => {
    const ps = await api.projects();
    setProjects(ps);
    const want = selectId || localStorage.getItem("al.project");
    setProject(ps.find((p) => p.id === want) || ps[0] || null);
  }, []);

  useEffect(() => { loadProjects().catch((e) => showToast(e.message, "err")); }, [loadProjects]);

  const refreshImages = useCallback(async (pid, refresh = false) => {
    const list = await api.images(pid, refresh);
    setImages(list);
    return list;
  }, []);

  useEffect(() => {
    if (!project) return;
    localStorage.setItem("al.project", project.id);
    setInfo(null);
    setAnns([]);
    setCurrentKey(null);
    undo.current = [];
    refreshImages(project.id).then((list) => {
      const saved = localStorage.getItem(`al.key.${project.id}`);
      setCurrentKey((list.find((i) => i.key === saved) || list[0])?.key ?? null);
    });
    api.health(project.id).then(setHealth).catch(() => setHealth(null));
    api.job(project.id).then(setJob).catch(() => setJob(null));
  }, [project?.id]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => { localStorage.setItem("al.filter", filter); }, [filter]);

  // ------------------------------------------------------------------ saving
  const flush = useCallback(async () => {
    if (saveTimer.current) clearTimeout(saveTimer.current);
    saveTimer.current = null;
    const p = pending.current;
    pending.current = null;
    if (!p) return;
    try {
      const r = await api.save(p.pid, p.key, p.anns);
      setImages((list) => list.map((im) => (im.key === p.key ? { ...im, status: r.status, n: r.n, edited: true } : im)));
    } catch (e) {
      showToast(`save failed: ${e.message}`, "err");
    }
  }, []);

  const scheduleSave = useCallback((next) => {
    if (!project || !currentKey) return;
    pending.current = { pid: project.id, key: currentKey, anns: next.map(toServer) };
    if (saveTimer.current) clearTimeout(saveTimer.current);
    saveTimer.current = setTimeout(flush, 400);
  }, [project, currentKey, flush, labels]); // eslint-disable-line react-hooks/exhaustive-deps

  const commit = useCallback((next, pushUndo = true) => {
    if (pushUndo) undo.current = [...undo.current.slice(-49), annsRef.current];
    setAnns(next);
    scheduleSave(next);
  }, [scheduleSave]);

  // ------------------------------------------------------------------ open an image
  const loadImage = useCallback(async (key) => {
    if (!project || !key) return;
    const r = await api.image(project.id, key);
    nextId.current = 1;
    setInfo(r);
    setAnns((r.result.annotations || []).map(fromServer));
    setSelectedId(null);
    setTrace(null);
    api.trace(project.id, key).then((t) => setTrace(t.trace)).catch(() => setTrace([]));
  }, [project, fromServer]);

  useEffect(() => {
    if (!currentKey) return;
    localStorage.setItem(`al.key.${project?.id}`, currentKey);
    undo.current = [];
    flush().then(() => loadImage(currentKey)).catch((e) => showToast(e.message, "err"));
  }, [currentKey]); // eslint-disable-line react-hooks/exhaustive-deps

  const go = useCallback((delta) => {
    if (!filtered.length) return;
    const i = filtered.findIndex((im) => im.key === currentKey);
    const j = i < 0 ? 0 : Math.max(0, Math.min(filtered.length - 1, i + delta));
    setCurrentKey(filtered[j].key);
  }, [filtered, currentKey]);

  // ------------------------------------------------------------------ jobs
  useEffect(() => {
    if (!project || !job || !ACTIVE_JOB.includes(job.state)) return;
    let n = 0;
    const t = setInterval(async () => {
      try {
        const j = await api.job(project.id);
        setJob(j);
        n += 1;
        if (n % 2 === 0 || !ACTIVE_JOB.includes(j?.state)) {
          const list = await refreshImages(project.id);
          const cur = list.find((im) => im.key === currentKey);
          const was = images.find((im) => im.key === currentKey);
          if (cur && was && (cur.status !== was.status || cur.n !== was.n) && !pending.current) loadImage(currentKey);
        }
        if (j && !ACTIVE_JOB.includes(j.state)) {
          showToast(`job ${j.state}: ${j.done}/${j.total} · ${j.review} to review · ${j.errors} errors`,
            j.errors ? "err" : "ok");
          if (currentKey && j.total === 1) loadImage(currentKey);
        }
      } catch {
        /* server restarting: keep polling */
      }
    }, 1500);
    return () => clearInterval(t);
  }, [project?.id, job?.id, job?.state, currentKey, images]); // eslint-disable-line react-hooks/exhaustive-deps

  const startJob = async (body) => {
    await flush();
    const j = await api.startJob(project.id, body);
    setJob(j);
    setModal(null);
    showToast(`started: ${j.total} image${j.total === 1 ? "" : "s"}`);
  };

  // ------------------------------------------------------------------ annotation actions
  const createAnn = (box) => {
    const a = { id: nextId.current++, labelIdx: activeLabel, label: labels[activeLabel]?.name, ...box,
      polygons: [], score: 1, source: "human", tightened: false, needs_review: false };
    commit([...anns, a]);
    setSelectedId(a.id);
  };

  const updateAnn = (id, patch, persist = true) => {
    if (!persist && !dragBase.current) dragBase.current = annsRef.current;
    const next = annsRef.current.map((a) => (a.id === id ? { ...a, ...patch,
      ...(patch.x1 !== undefined ? { source: "human", needs_review: false } : {}) } : a));
    if (persist) {
      const base = dragBase.current;
      dragBase.current = null;
      if (base) undo.current = [...undo.current.slice(-49), base];
      commit(next, !base);
    } else {
      setAnns(next);
    }
  };

  const deleteAnn = (id) => {
    commit(anns.filter((a) => a.id !== id));
    if (selectedId === id) setSelectedId(null);
  };

  const relabel = (id, idx) => commit(anns.map((a) => (a.id === id ? { ...a, labelIdx: idx, label: labels[idx].name } : a)));

  const doUndo = () => {
    const prev = undo.current.pop();
    if (!prev) return;
    setAnns(prev);
    scheduleSave(prev);
  };

  const tighten = async () => {
    const a = anns.find((x) => x.id === selectedId);
    if (!a || !project?.sam2_enabled) {
      if (!project?.sam2_enabled) showToast("SAM2.1 is disabled in this project's config", "err");
      return;
    }
    setBusyText("SAM2.1 tightening...");
    try {
      const r = await api.sam2(project.id, currentKey, [a.x1, a.y1, a.x2, a.y2]);
      const [x1, y1, x2, y2] = r.bbox;
      commit(annsRef.current.map((x) => (x.id === a.id ? { ...x, x1, y1, x2, y2, polygons: r.polygons,
        tightened: true, needs_review: false } : x)));
      showToast(`tightened (score ${r.score.toFixed(2)})`);
    } catch (e) {
      showToast(e.message, "err");
    } finally {
      setBusyText(null);
    }
  };

  const runSam3 = async (rows, conf, tiles, replace) => {
    const phrases = [...new Set(rows.map((r) => r.prompt.trim()))];
    const r = await api.sam3(project.id, currentKey, phrases, conf, tiles);
    const toLabel = {};
    rows.forEach((row) => { if (!(row.prompt.trim() in toLabel)) toLabel[row.prompt.trim()] = row.labelIdx; });
    const labelSet = new Set(Object.values(toLabel));
    let base = replace ? anns.filter((a) => !labelSet.has(a.labelIdx)) : [...anns];
    let added = 0;
    for (const d of r.detections) {
      const idx = toLabel[d.phrase];
      const box = { x1: d.bbox[0], y1: d.bbox[1], x2: d.bbox[2], y2: d.bbox[3] };
      if (base.some((a) => a.labelIdx === idx && iou(a, box) > 0.7)) continue;
      base = [...base, { id: nextId.current++, labelIdx: idx, label: labels[idx].name, ...box, polygons: d.polygons,
        score: d.score, source: "sam3", tightened: false, needs_review: false }];
      added += 1;
    }
    commit(base);
    setModal(null);
    showToast(`SAM3: +${added} labels (${r.detections.length} found, ${r.seconds}s)`);
  };

  const approve = async () => {
    if (!project || !currentKey) return;
    if (saveTimer.current) clearTimeout(saveTimer.current);
    pending.current = null;
    const i = filtered.findIndex((im) => im.key === currentKey);
    const nextKey = filtered[i + 1]?.key ?? filtered[i - 1]?.key ?? currentKey;
    try {
      const r = await api.save(project.id, currentKey, anns.map(toServer), true);
      setImages((list) => list.map((im) => (im.key === currentKey ? { ...im, status: r.status, n: r.n, edited: true } : im)));
      showToast(`approved · ${r.n} labels`);
      if (nextKey !== currentKey) setCurrentKey(nextKey);
      else loadImage(currentKey);
    } catch (e) {
      showToast(e.message, "err");
    }
  };

  const unapprove = async () => {
    const r = await api.unverify(project.id, currentKey);
    setImages((list) => list.map((im) => (im.key === currentKey ? { ...im, ...r } : im)));
    loadImage(currentKey);
  };

  const rerun = async () => {
    if (!currentKey) return;
    if (job && ACTIVE_JOB.includes(job.state)) return showToast("a job is already running", "err");
    if ((info?.edited || info?.status === "verified") &&
      !window.confirm("You edited this image. Re-run the agent and replace your labels? (the old version is kept in history/)")) return;
    try {
      await startJob({ scope: "keys", keys: [currentKey], workers: 1, force: true });
    } catch (e) {
      showToast(e.message, "err");
    }
  };

  // ------------------------------------------------------------------ hotkeys
  useEffect(() => {
    const onKey = (e) => {
      if (["INPUT", "SELECT", "TEXTAREA"].includes(e.target.tagName) || modal) return;
      const k = e.key.toLowerCase();
      if ((e.ctrlKey || e.metaKey) && k === "z") { doUndo(); e.preventDefault(); return; }
      if (k >= "1" && k <= "9") {
        const idx = parseInt(k, 10) - 1;
        if (idx < labels.length) {
          setActiveLabel(idx);
          if (selectedId != null) relabel(selectedId, idx);
        }
        return;
      }
      if (k === "arrowright" || (k === "d" && selectedId == null)) { go(1); return; }
      if (k === "arrowleft" || k === "a") { go(-1); return; }
      if (k === "delete" || k === "backspace" || k === "d") {
        if (selectedId != null) deleteAnn(selectedId);
        e.preventDefault();
        return;
      }
      if (k === "enter") { approve(); e.preventDefault(); return; }
      if (k === "s" && selectedId != null) { tighten(); return; }
      if (k === "g" && currentKey) { setModal("sam3"); e.preventDefault(); return; }
      if (k === "r" && currentKey) { rerun(); return; }
      if (k === "m") { setShowMasks((v) => !v); return; }
      if (k === "l") { setShowTags((v) => !v); return; }
      if (k === "?") { setModal("help"); return; }
      if (k === "escape") setSelectedId(null);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  // ------------------------------------------------------------------ render helpers
  const perLabel = useMemo(() => {
    const c = {};
    anns.forEach((a) => { c[a.labelIdx] = (c[a.labelIdx] || 0) + 1; });
    return c;
  }, [anns]);

  const jobActive = job && ACTIVE_JOB.includes(job.state);
  const res = info?.result;
  const st = res?.stats || {};
  const posInList = filtered.findIndex((im) => im.key === currentKey);

  return (
    <div className="app">
      {/* ----------------------------------------------------------- top bar */}
      <div className="topbar">
        <div className="brand"><span className="dot" />autolabel</div>
        <span className="sep">/</span>
        <select className="project-select" value={project?.id || ""} onChange={(e) => {
          if (e.target.value === "__new") setModal("new");
          else setProject(projects.find((p) => p.id === e.target.value));
        }}>
          {!project && <option value="">no project</option>}
          {projects.map((p) => <option key={p.id} value={p.id}>{p.name}</option>)}
          <option value="__new">+ new project…</option>
        </select>
        {project && <Health health={health} />}
        <div className="right">
          {project && (
            <>
              <button onClick={() => setModal("labels")}>labels</button>
              <button onClick={() => setModal("config")}>config</button>
              {jobActive ? (
                <div className="job-pill" onClick={() => setModal("job")} title="open the job log">
                  <div className="job-bar"><div style={{ width: `${(100 * job.done) / Math.max(1, job.total)}%` }} /></div>
                  <span className="mono">{job.state === "stopping" ? "stopping" : "running"} {job.done}/{job.total}
                    {job.eta ? ` · ${fmtTime(job.eta)}` : ""}</span>
                  <button className="icon danger" title="stop" onClick={(e) => {
                    e.stopPropagation();
                    api.stopJob(project.id).then(setJob);
                  }}>■</button>
                </div>
              ) : (
                <>
                  {job && <button onClick={() => setModal("job")} title="last job log">log</button>}
                  <button className="primary" onClick={() => setModal("run")}>▶ run</button>
                </>
              )}
              <button onClick={() => setModal("export")}>export</button>
            </>
          )}
          <button onClick={() => setModal("help")} title="keys">?</button>
        </div>
      </div>

      {/* ----------------------------------------------------------- workspace */}
      <div className="workspace">
        <div className="sidebar">
          <div className="section-title">Images</div>
          <div className="chips">
            {["all", "todo", "review", "ok", "verified", "error"].map((f) => (
              <button key={f} className={`chip ${filter === f ? "active" : ""}`} onClick={() => setFilter(f)}>
                {f !== "all" && <span className="dot" style={{ background: STATUS[f].color }} />}
                {f === "all" ? "all" : STATUS[f].label} <span className="dim">{counts[f]}</span>
              </button>
            ))}
          </div>
          <div className="search">
            <input placeholder="filter by name" value={query} onChange={(e) => setQuery(e.target.value)} />
          </div>
          <ImageList images={filtered} currentKey={currentKey} onPick={setCurrentKey} />
        </div>

        {info && currentKey ? (
          <Canvas
            imageUrl={api.imageUrl(project.id, currentKey)}
            imageWidth={res.width}
            imageHeight={res.height}
            annotations={anns}
            selectedId={selectedId}
            onSelect={setSelectedId}
            onCreate={createAnn}
            onUpdate={updateAnn}
            activeLabel={activeLabel}
            showMasks={showMasks}
            showTags={showTags}
            labels={labels}
            busyText={busyText || (jobActive && job.current.includes(currentKey) ? "agent is labeling this image..." : null)}
            hint={selectedId != null ? "S tighten · D delete · 1-9 relabel" : "drag = box · Enter = approve · G = SAM3"}
          />
        ) : (
          <div className="canvas-wrap">
            <div className="empty-state">
              {!project ? (
                <>
                  <div className="big">no project yet</div>
                  <button className="primary" style={{ marginTop: 16 }} onClick={() => setModal("new")}>+ new project</button>
                  <div style={{ marginTop: 24, lineHeight: 1.8 }}>
                    <div>1. point it at a folder of images, a zip or a video</div>
                    <div>2. type the labels you want (+ a short description)</div>
                    <div>3. ▶ run: the VLM labels with SAM3 + SAM2.1</div>
                    <div>4. review, fix, approve (Enter) · export COCO / YOLO</div>
                  </div>
                </>
              ) : images.length ? "loading..." : "no images in this project"}
            </div>
          </div>
        )}

        {/* --------------------------------------------------------- right panel */}
        <div className="sidebar right">
          <div className="section-title">Labels <span className="dim">· drag to draw</span></div>
          <div className="classes">
            {labels.map((l, i) => (
              <div key={l.name} className={`class-row ${activeLabel === i ? "active" : ""}`}
                onClick={() => { setActiveLabel(i); if (selectedId != null) relabel(selectedId, i); }}
                title={l.description}>
                <div className="class-swatch" style={{ background: labelColor(i) }} />
                <div>{l.name}</div>
                <div className="class-count mono">{perLabel[i] || ""}</div>
                <div className="class-key">{i + 1}</div>
              </div>
            ))}
          </div>

          {info && (
            <div className="image-box">
              <div className="image-status">
                <span className="status-badge" style={{ borderColor: STATUS[info.status].color, color: STATUS[info.status].color }}>
                  {STATUS[info.status].label}
                </span>
                {info.edited && <span className="status-badge muted">edited</span>}
                {res?.mode && <span className="dim mono">{res.mode === "sam_only" ? "sam-only" : res.mode}</span>}
              </div>
              {info.reasons?.length > 0 && info.status !== "verified" && (
                <ul className="reasons">{info.reasons.map((r) => <li key={r}>{r}</li>)}</ul>
              )}
              {res?.notes && <div className="notes">“{res.notes}”</div>}
              {res?.error && <div className="err-text">{res.error}</div>}
              {st.total_seconds !== undefined && (
                <div className="stats mono dim">
                  {st.turns} turns · {st.total_seconds}s
                  {st.prompt_tokens ? ` · ${Math.round(st.prompt_tokens / 1000)}k tok` : ""}
                </div>
              )}
              <div className="image-actions">
                {info.status === "verified" ? (
                  <button onClick={unapprove}>un-approve</button>
                ) : (
                  <button className="ok" onClick={approve} title="Enter">✓ approve</button>
                )}
                <button onClick={rerun} disabled={jobActive} title="R">↻ agent</button>
                <button onClick={() => setModal("sam3")} title="G">SAM3</button>
              </div>
            </div>
          )}

          <div className="tabs right-tabs">
            <button className={rightTab === "labels" ? "active" : ""} onClick={() => setRightTab("labels")}>
              Annotations · {anns.length}
            </button>
            <button className={rightTab === "trace" ? "active" : ""} onClick={() => setRightTab("trace")}>
              Agent trace{trace?.length ? ` · ${trace.length}` : ""}
            </button>
          </div>
          {rightTab === "labels" ? (
            <div className="anns-list">
              {anns.map((a) => {
                const w = a.x2 - a.x1, h = a.y2 - a.y1;
                return (
                  <div key={a.id} className={`ann-row ${selectedId === a.id ? "selected" : ""}`} onClick={() => setSelectedId(a.id)}>
                    <div className="swatch" style={{ background: labelColor(a.labelIdx) }} />
                    <div className="ann-label">{labels[a.labelIdx]?.name ?? `${a.label} (removed)`}</div>
                    <span className={`src src-${a.source.replace(/[^a-z0-9]/g, "")}`}>{SOURCE_NAMES[a.source] || a.source}</span>
                    {a.tightened && <span className="src tight" title="tightened by SAM2.1">T</span>}
                    {a.needs_review && <span className="src warn" title="box only, check it">?</span>}
                    {(w < 8 || h < 8) && <span className="src warn">tiny</span>}
                    <div className="dims">{a.source !== "human" ? `${a.score.toFixed(2)} · ` : ""}{w.toFixed(0)}×{h.toFixed(0)}</div>
                    <button className="icon row-del" title="delete" onClick={(e) => { e.stopPropagation(); deleteAnn(a.id); }}>✕</button>
                  </div>
                );
              })}
              {!anns.length && <div className="dim pad">no labels on this image</div>}
            </div>
          ) : (
            <div className="anns-list"><TracePanel trace={trace} /></div>
          )}
        </div>
      </div>

      {/* ----------------------------------------------------------- bottom bar */}
      <div className="timeline">
        <div className="tl-info">
          {currentKey ? (
            <>
              <span className="frame-num">{posInList + 1}</span>
              <span className="dim"> / {filtered.length}</span>
              <div className="dim ellipsis" title={info?.name}>{info?.name}</div>
            </>
          ) : "—"}
        </div>
        <StatusBar images={filtered} currentKey={currentKey} onPick={setCurrentKey} />
        <div className="tl-nav">
          <button onClick={() => go(-10)}>«</button>
          <button onClick={() => go(-1)}>‹</button>
          <button onClick={() => go(1)}>›</button>
          <button onClick={() => go(10)}>»</button>
          <button onClick={() => setShowMasks((v) => !v)} className={showMasks ? "active" : ""} title="M">masks</button>
          <button onClick={() => setShowTags((v) => !v)} className={showTags ? "active" : ""} title="L">tags</button>
        </div>
      </div>

      {/* ----------------------------------------------------------- modals */}
      {modal === "new" && (
        <NewProjectModal onClose={() => setModal(null)} onCreated={async (p) => {
          setModal(null);
          await loadProjects(p.id);
          showToast(`project created · ${p.counts.total} images`);
        }} />
      )}
      {modal === "labels" && project && (
        <LabelsModal project={project} onClose={() => setModal(null)} onSaved={(p) => {
          setProject(p);
          setProjects((ps) => ps.map((x) => (x.id === p.id ? p : x)));
          setModal(null);
          setAnns((list) => list.map((a) => ({ ...a, labelIdx: p.labels.findIndex((l) => l.name === (a.label)) })));
        }} />
      )}
      {modal === "config" && project && (
        <ConfigModal project={project} onClose={() => setModal(null)} onSaved={(p) => {
          setProject(p);
          setProjects((ps) => ps.map((x) => (x.id === p.id ? p : x)));
          setModal(null);
          api.health(p.id).then(setHealth).catch(() => setHealth(null));
          showToast("config saved");
        }} onDelete={async () => {
          await api.deleteProject(project.id);
          setModal(null);
          setProject(null);
          await loadProjects();
        }} />
      )}
      {modal === "run" && project && (
        <RunModal project={{ ...project, counts: { ...counts, error: counts.error, total: counts.all } }}
          onClose={() => setModal(null)} onStart={startJob} />
      )}
      {modal === "export" && project && <ExportModal project={project} onClose={() => setModal(null)} />}
      {modal === "job" && job && (
        <JobModal job={job} onClose={() => setModal(null)} onStop={() => api.stopJob(project.id).then(setJob)} />
      )}
      {modal === "sam3" && project && currentKey && (
        <Sam3Modal labels={labels} defaultLabel={activeLabel} onClose={() => setModal(null)} onRun={runSam3} />
      )}
      {modal === "help" && <HelpModal onClose={() => setModal(null)} />}

      {toast && <div className={`toast ${toast.kind}`}>{toast.msg}</div>}
    </div>
  );
}
