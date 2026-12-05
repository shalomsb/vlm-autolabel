import React, { useEffect, useState } from "react";
import { api } from "./api.js";
import { labelColor } from "./Canvas.jsx";

export function Modal({ title, wide, onClose, busy, children, actions }) {
  return (
    <div className="modal-bg" onMouseDown={busy ? undefined : onClose}>
      <div className={`modal ${wide ? "wide" : ""}`} onMouseDown={(e) => e.stopPropagation()}>
        <h3>{title}</h3>
        {children}
        {actions && <div className="actions">{actions}</div>}
      </div>
    </div>
  );
}

const Err = ({ err }) => (err ? <div className="err-text">{err}</div> : null);

// ---------------------------------------------------------------------------- labels editor
const emptyLabel = () => ({ name: "", description: "", sam_prompts: "" });

export const toEditable = (labels) =>
  labels.map((l) => ({ name: l.name, description: l.description || "", sam_prompts: (l.sam_prompts || []).join(", ") }));

export const fromEditable = (rows) =>
  rows
    .filter((r) => r.name.trim())
    .map((r) => ({
      name: r.name.trim(),
      description: r.description.trim(),
      sam_prompts: r.sam_prompts.split(",").map((s) => s.trim()).filter(Boolean),
    }));

export function LabelsEditor({ rows, setRows, disabled }) {
  const upd = (i, patch) => setRows((prev) => prev.map((r, j) => (j === i ? { ...r, ...patch } : r)));
  return (
    <div className="labels-editor">
      <div className="labels-head mono dim">
        <span />
        <span>name</span>
        <span>description for the VLM</span>
        <span>SAM3 prompts (comma)</span>
        <span />
      </div>
      {rows.map((r, i) => (
        <div key={i} className="labels-row">
          <div className="class-swatch" style={{ background: labelColor(i) }} />
          <input value={r.name} placeholder="car" disabled={disabled} onChange={(e) => upd(i, { name: e.target.value })} />
          <input value={r.description} placeholder="what counts / what does not" disabled={disabled}
            onChange={(e) => upd(i, { description: e.target.value })} />
          <input value={r.sam_prompts} placeholder={r.name || "default: the name"} disabled={disabled}
            onChange={(e) => upd(i, { sam_prompts: e.target.value })} />
          <button className="icon" disabled={disabled || rows.length <= 1} title="remove"
            onClick={() => setRows((prev) => prev.filter((_, j) => j !== i))}>✕</button>
        </div>
      ))}
      <button className="small" disabled={disabled} onClick={() => setRows((prev) => [...prev, emptyLabel()])}>
        + add label
      </button>
    </div>
  );
}

// ---------------------------------------------------------------------------- new project
export function NewProjectModal({ onClose, onCreated }) {
  const [name, setName] = useState("");
  const [source, setSource] = useState("folder");
  const [folder, setFolder] = useState("");
  const [file, setFile] = useState(null);
  const [fps, setFps] = useState(2);
  const [rows, setRows] = useState([{ name: "car", description: "", sam_prompts: "" }, emptyLabel()]);
  const [mode, setMode] = useState("vlm");
  const [extra, setExtra] = useState("");
  const [showAdv, setShowAdv] = useState(false);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState(null);

  const submit = async () => {
    const labels = fromEditable(rows);
    if (!name.trim()) return setErr("name the project");
    if (!labels.length) return setErr("add at least one label");
    const f = new FormData();
    f.append("name", name);
    f.append("labels", JSON.stringify(labels));
    let yaml = extra.trim();
    if (mode === "sam") yaml = `vlm:\n  backend: none\n${yaml}`;
    f.append("config_yaml", yaml);
    if (source === "folder") {
      if (!folder.trim()) return setErr("give the images folder (a path on the server)");
      f.append("images_dir", folder);
    } else {
      if (!file) return setErr("choose a file");
      f.append(source === "zip" ? "images_zip" : "video", file);
      f.append("fps", String(fps));
    }
    setBusy(true);
    setErr(null);
    try {
      onCreated(await api.createProject(f));
    } catch (e) {
      setErr(e.message);
      setBusy(false);
    }
  };

  return (
    <Modal title="New project" wide onClose={onClose} busy={busy} actions={<>
      <button onClick={onClose} disabled={busy}>Cancel</button>
      <button className="primary" onClick={submit} disabled={busy}>{busy ? "creating..." : "Create"}</button>
    </>}>
      <div className="row">
        <label>Name</label>
        <input value={name} onChange={(e) => setName(e.target.value)} placeholder="e.g. drone-dec-batch1" autoFocus />
      </div>
      <div className="row">
        <label>Images</label>
        <div className="tabs">
          {[["folder", "folder on server"], ["zip", "zip upload"], ["video", "video"]].map(([k, t]) => (
            <button key={k} className={source === k ? "active" : ""} onClick={() => setSource(k)}>{t}</button>
          ))}
        </div>
        {source === "folder" && (
          <input value={folder} onChange={(e) => setFolder(e.target.value)} placeholder="/data/frames/batch1"
            className="mono" />
        )}
        {source !== "folder" && (
          <input type="file" accept={source === "zip" ? ".zip" : "video/*"} onChange={(e) => setFile(e.target.files[0])} />
        )}
        {source === "video" && (
          <div className="inline">
            <span className="dim mono">frames per second</span>
            <input type="number" value={fps} min={0.1} step={0.5} style={{ width: 80 }}
              onChange={(e) => setFps(Number(e.target.value))} />
          </div>
        )}
        {source === "folder" && (
          <div className="hint">The folder is read in place (subfolders too). Nothing is copied or deleted.</div>
        )}
      </div>
      <div className="row">
        <label>Labels</label>
        <LabelsEditor rows={rows} setRows={setRows} disabled={busy} />
        <div className="hint">
          Rare class? Prompt SAM3 with a common parent ("truck") and describe the real class for the VLM.
        </div>
      </div>
      <div className="row">
        <label>Mode</label>
        <div className="tabs">
          <button className={mode === "vlm" ? "active" : ""} onClick={() => setMode("vlm")}>VLM agent + SAM3 + SAM2.1</button>
          <button className={mode === "sam" ? "active" : ""} onClick={() => setMode("sam")}>SAM only (fast, no VLM)</button>
        </div>
      </div>
      <div className="row">
        <button className="link" onClick={() => setShowAdv((v) => !v)}>
          {showAdv ? "▾" : "▸"} config overrides (YAML, merged into the server template)
        </button>
        {showAdv && (
          <textarea rows={6} className="mono" value={extra} onChange={(e) => setExtra(e.target.value)}
            placeholder={"agent:\n  prepass_tiles: 3\nvlm:\n  model: Qwen/Qwen3-VL-8B-Instruct"} />
        )}
      </div>
      <Err err={err} />
    </Modal>
  );
}

// ---------------------------------------------------------------------------- labels / settings
export function LabelsModal({ project, onClose, onSaved }) {
  const [rows, setRows] = useState(toEditable(project.labels));
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState(null);
  const save = async () => {
    setBusy(true);
    try {
      onSaved(await api.putLabels(project.id, fromEditable(rows)));
    } catch (e) {
      setErr(e.message);
      setBusy(false);
    }
  };
  return (
    <Modal title="Labels" wide onClose={onClose} busy={busy} actions={<>
      <button onClick={onClose}>Cancel</button>
      <button className="primary" onClick={save} disabled={busy}>Save</button>
    </>}>
      <LabelsEditor rows={rows} setRows={setRows} disabled={busy} />
      <div className="hint">Order = class ids in the export and the 1-9 keys. Renaming does not rename existing labels.</div>
      <Err err={err} />
    </Modal>
  );
}

export function ConfigModal({ project, onClose, onSaved, onDelete }) {
  const [text, setText] = useState("loading...");
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState(null);
  useEffect(() => {
    api.getConfig(project.id).then((r) => setText(r.yaml)).catch((e) => setErr(e.message));
  }, [project.id]);
  const save = async () => {
    setBusy(true);
    setErr(null);
    try {
      onSaved(await api.putConfig(project.id, text));
    } catch (e) {
      setErr(e.message);
      setBusy(false);
    }
  };
  return (
    <Modal title="Project config (YAML)" wide onClose={onClose} busy={busy} actions={<>
      <button className="danger" style={{ marginRight: "auto" }} disabled={busy} onClick={() => {
        if (window.confirm(`Delete project "${project.name}"? Its labels, traces and uploaded images are removed. A folder you pointed it at is not touched.`)) onDelete();
      }}>delete project</button>
      <button onClick={onClose}>Cancel</button>
      <button className="primary" onClick={save} disabled={busy}>Save</button>
    </>}>
      <textarea className="mono config-text" spellCheck={false} value={text} onChange={(e) => setText(e.target.value)} />
      <div className="hint">VLM endpoint, Triton models, agent and export settings. Validated on save.</div>
      <Err err={err} />
    </Modal>
  );
}

// ---------------------------------------------------------------------------- SAM3 (from tagger-v2)
export function Sam3Modal({ labels, defaultLabel, onClose, onRun }) {
  const [rows, setRows] = useState([{ prompt: labels[defaultLabel]?.sam_prompts?.[0] || labels[defaultLabel]?.name || "", labelIdx: defaultLabel }]);
  const [conf, setConf] = useState(0.3);
  const [tiles, setTiles] = useState(1);
  const [replace, setReplace] = useState(false);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState(null);
  const valid = rows.filter((r) => r.prompt.trim());
  const upd = (i, patch) => setRows((prev) => prev.map((r, j) => (j === i ? { ...r, ...patch } : r)));

  const run = async () => {
    setBusy(true);
    setErr(null);
    try {
      await onRun(valid, conf, tiles, replace);
    } catch (e) {
      setErr(e.message);
      setBusy(false);
    }
  };
  return (
    <Modal title="SAM3 text prompt on this image" onClose={onClose} busy={busy} actions={<>
      <button onClick={onClose} disabled={busy}>Cancel</button>
      <button className="primary" onClick={run} disabled={busy || !valid.length}>{busy ? "running..." : "Run"}</button>
    </>}>
      <div className="row">
        <label>Prompts → labels</label>
        {rows.map((r, i) => (
          <div key={i} className="inline">
            <input style={{ flex: 1 }} value={r.prompt} placeholder='e.g. "car"' disabled={busy} autoFocus={i === 0}
              onChange={(e) => upd(i, { prompt: e.target.value })} />
            <select value={r.labelIdx} disabled={busy} onChange={(e) => upd(i, { labelIdx: Number(e.target.value) })}>
              {labels.map((l, li) => <option key={li} value={li}>{li + 1}: {l.name}</option>)}
            </select>
            <button className="icon" disabled={busy || rows.length <= 1}
              onClick={() => setRows((prev) => prev.filter((_, j) => j !== i))}>✕</button>
          </div>
        ))}
        <button className="small" disabled={busy}
          onClick={() => setRows((prev) => [...prev, { prompt: "", labelIdx: prev[prev.length - 1].labelIdx }])}>
          + add prompt
        </button>
      </div>
      <div className="inline">
        <div className="row grow">
          <label>Score threshold</label>
          <input type="number" value={conf} min={0.05} max={0.95} step={0.05} disabled={busy}
            onChange={(e) => setConf(Number(e.target.value))} />
        </div>
        <div className="row grow">
          <label>Tiles (small objects)</label>
          <select value={tiles} disabled={busy} onChange={(e) => setTiles(Number(e.target.value))}>
            <option value={1}>1 (full frame)</option>
            <option value={2}>2 × 2</option>
            <option value={3}>3 × 3</option>
          </select>
        </div>
      </div>
      <label className="check">
        <input type="checkbox" checked={replace} disabled={busy} onChange={(e) => setReplace(e.target.checked)} />
        replace existing labels of these classes
      </label>
      <div className="hint">New boxes that overlap an existing label of the same class are skipped.</div>
      <Err err={err} />
    </Modal>
  );
}

// ---------------------------------------------------------------------------- run / export / log / help
export function RunModal({ project, onClose, onStart }) {
  const c = project.counts;
  const [scope, setScope] = useState(c.todo ? "todo" : c.review ? "review" : "all");
  const [workers, setWorkers] = useState(2);
  const [force, setForce] = useState(false);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState(null);
  const options = [
    ["todo", `not labeled yet (${c.todo})`],
    ["review", `needs review (${c.review})`],
    ["errors", `errors (${c.error})`],
    ["all", `all images (${c.total})`],
  ];
  const start = async () => {
    setBusy(true);
    setErr(null);
    try {
      await onStart({ scope, workers, force });
    } catch (e) {
      setErr(e.message);
      setBusy(false);
    }
  };
  return (
    <Modal title={`Run ${project.vlm_backend === "none" ? "SAM-only labeling" : "the agent"}`} onClose={onClose} busy={busy}
      actions={<>
        <button onClick={onClose} disabled={busy}>Cancel</button>
        <button className="primary" onClick={start} disabled={busy}>Start</button>
      </>}>
      <div className="row">
        <label>Images</label>
        {options.map(([k, t]) => (
          <label key={k} className="check">
            <input type="radio" name="scope" checked={scope === k} onChange={() => setScope(k)} /> {t}
          </label>
        ))}
      </div>
      <div className="row">
        <label>Parallel images</label>
        <input type="number" min={1} max={16} value={workers} onChange={(e) => setWorkers(Number(e.target.value))} />
        <div className="hint">vLLM batches parallel requests; 2-6 is usually best.</div>
      </div>
      <label className="check">
        <input type="checkbox" checked={force} onChange={(e) => setForce(e.target.checked)} />
        also relabel images you edited or approved (their old version goes to history/)
      </label>
      {project.vlm_backend !== "none" && <div className="hint mono">model: {project.vlm_model}</div>}
      <Err err={err} />
    </Modal>
  );
}

export function ExportModal({ project, onClose }) {
  const [format, setFormat] = useState("coco");
  const [excl, setExcl] = useState(false);
  const [images, setImages] = useState(true);
  return (
    <Modal title="Export" onClose={onClose} actions={<>
      <button onClick={onClose}>Close</button>
      <a href={api.exportUrl(project.id, format, excl, images)} onClick={() => setTimeout(onClose, 300)}>
        <button className="primary">Download zip</button>
      </a>
    </>}>
      <div className="row">
        <label>Format</label>
        <div className="tabs">
          {[["coco", "COCO (RF-DETR)"], ["yolo", "YOLO detect"], ["yolo_seg", "YOLO seg"]].map(([k, t]) => (
            <button key={k} className={format === k ? "active" : ""} onClick={() => setFormat(k)}>{t}</button>
          ))}
        </div>
      </div>
      <label className="check">
        <input type="checkbox" checked={images} onChange={(e) => setImages(e.target.checked)} /> include images
      </label>
      <label className="check">
        <input type="checkbox" checked={excl} onChange={(e) => setExcl(e.target.checked)} /> skip images that still need review
      </label>
      <div className="hint">Unlabeled images are not exported. Approved and edited images use your version.</div>
    </Modal>
  );
}

export function JobModal({ job, onClose, onStop }) {
  return (
    <Modal title={`Job ${job.id} · ${job.state}`} wide onClose={onClose} actions={<>
      {["running", "starting"].includes(job.state) && (
        <button className="danger" onClick={onStop}>Stop after current images</button>
      )}
      <button onClick={onClose}>Close</button>
    </>}>
      <div className="mono muted" style={{ marginBottom: 8 }}>
        {job.done}/{job.total} done · {job.review} to review · {job.errors} errors · {Math.round(job.elapsed)}s
        {job.eta ? ` · ETA ${fmtTime(job.eta)}` : ""}
      </div>
      {job.error && <div className="err-text">{job.error}</div>}
      <pre className="log">{job.log.slice().reverse().join("\n")}</pre>
    </Modal>
  );
}

export const fmtTime = (s) => (s > 3600 ? `${(s / 3600).toFixed(1)}h` : s > 90 ? `${Math.round(s / 60)}m` : `${Math.round(s)}s`);

export function HelpModal({ onClose }) {
  const keys = [
    ["drag", "draw a box with the active label"],
    ["1-9", "active label / relabel the selected box"],
    ["S", "tighten the selected box with SAM2.1"],
    ["G", "SAM3 text prompt on this image"],
    ["R", "re-run the agent on this image"],
    ["Enter", "approve the image and go to the next one"],
    ["D / Delete", "delete the selected box"],
    ["Ctrl+Z", "undo"],
    ["← → (A / D)", "previous / next image in the list"],
    ["M / L", "masks on/off · label tags on/off"],
    ["F", "fit to view"],
    ["Shift+drag · wheel", "pan · zoom"],
    ["Esc", "deselect"],
  ];
  return (
    <Modal title="Keys" onClose={onClose} actions={<button onClick={onClose}>Close</button>}>
      <table className="keys">
        <tbody>
          {keys.map(([k, t]) => (
            <tr key={k}><td className="mono">{k}</td><td>{t}</td></tr>
          ))}
        </tbody>
      </table>
    </Modal>
  );
}
