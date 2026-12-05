"""Web server for the labeling UI: projects, review/edit, background runs, export.

Run:  autolabel serve --workspace ./workspace --template configs/example.yaml

Storage (no database; plain files you can also use from the CLI):
    workspace/<project_id>/
        project.json       name, images_root, created_at
        config.yaml        full config (labels + backends)
        images/            only when images were uploaded (zip / video)
        per_image/         one JSON per labeled image (agent result, then human edits)
        history/           previous versions of a per_image JSON (before a rerun or first edit)
        traces/ viz/       agent traces and QA drawings
"""
from __future__ import annotations

import json
import shutil
import tempfile
import threading
import time
import traceback
import uuid
import zipfile
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import yaml
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.background import BackgroundTask

from .agent import load_rgb
from .backends import make_sam2, make_sam3
from .config import Config, LabelSpec
from .export import export_all, image_key
from .geometry import mask_polygons
from .runner import IMAGE_EXT, build_agent, label_one, list_images
from .state import ImageSession
from .tools import ToolContext, run_sam3_region

WEB_DIR = Path(__file__).parent / "web"


# =========================================================================== project

def _status(res: dict | None) -> str:
    if res is None:
        return "todo"
    if res.get("status") != "done":
        return "error"
    if res.get("human_verified"):
        return "verified"
    if res.get("review"):
        return "review"
    return "ok"


def _summary(res: dict | None) -> dict:
    return {
        "status": _status(res),
        "n": len(res.get("annotations", [])) if res else 0,
        "reasons": (res or {}).get("review_reasons", []),
        "edited": bool((res or {}).get("human_edited")),
    }


class Project:
    def __init__(self, path: Path):
        self.dir = path
        self.meta = json.loads((path / "project.json").read_text(encoding="utf-8"))
        self.id = self.meta["id"]
        self.lock = threading.RLock()
        self._cfg: Config | None = None
        self._images: dict[str, Path] | None = None
        self._index: dict[str, dict] | None = None
        self._backends: dict = {}
        self.job: Job | None = None

    # ------------------------------------------------------------------ config
    @property
    def cfg(self) -> Config:
        if self._cfg is None:
            data = yaml.safe_load((self.dir / "config.yaml").read_text(encoding="utf-8"))
            self._cfg = Config.model_validate(data)
        return self._cfg

    def save_config(self, cfg: Config):
        text = yaml.safe_dump(json.loads(cfg.model_dump_json()), sort_keys=False, allow_unicode=True)
        (self.dir / "config.yaml").write_text(text, encoding="utf-8")
        self._cfg = cfg
        self._backends = {}

    @property
    def images_root(self) -> Path:
        return Path(self.meta["images_root"])

    # ------------------------------------------------------------------ images
    def images(self, refresh: bool = False) -> dict[str, Path]:
        with self.lock:
            if self._images is None or refresh:
                root = self.images_root
                self._images = {image_key(p, root): p for p in list_images(root)} if root.exists() else {}
                self._index = None
            return self._images

    def path_of(self, key: str) -> Path:
        p = self.images().get(key)
        if p is None:
            raise HTTPException(404, f"unknown image {key}")
        return p

    def result_path(self, key: str) -> Path:
        return self.dir / "per_image" / f"{key}.json"

    def result(self, key: str) -> dict | None:
        p = self.result_path(key)
        if not p.exists():
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return None

    def index(self) -> dict[str, dict]:
        with self.lock:
            if self._index is None:
                self._index = {k: _summary(self.result(k)) for k in self.images()}
            return self._index

    def touch(self, key: str):
        with self.lock:
            if self._index is not None:
                self._index[key] = _summary(self.result(key))

    def counts(self) -> dict:
        out = {"todo": 0, "ok": 0, "review": 0, "verified": 0, "error": 0}
        for s in self.index().values():
            out[s["status"]] += 1
        out["total"] = sum(out.values())
        return out

    def backup(self, key: str, tag: str):
        src = self.result_path(key)
        if src.exists():
            dst = self.dir / "history" / f"{key}.{int(time.time())}.{tag}.json"
            dst.parent.mkdir(exist_ok=True)
            shutil.copy2(src, dst)

    # ------------------------------------------------------------------ backends for interactive tools
    def sam3(self):
        if "sam3" not in self._backends:
            self._backends["sam3"] = make_sam3(self.cfg.sam3)
        return self._backends["sam3"]

    def sam2(self):
        if "sam2" not in self._backends:
            self._backends["sam2"] = make_sam2(self.cfg.sam2)
        return self._backends["sam2"]

    def describe(self) -> dict:
        return {"id": self.id, "name": self.meta["name"], "images_root": self.meta["images_root"],
                "created_at": self.meta.get("created_at"), "counts": self.counts(),
                "labels": [s.model_dump() for s in self.cfg.labels],
                "vlm_backend": self.cfg.vlm.backend, "vlm_model": self.cfg.vlm.model,
                "sam2_enabled": self.cfg.sam2.enabled}


# =========================================================================== jobs

class Job:
    """Labels a list of images in background threads; can be stopped between images."""

    def __init__(self, project: Project, keys: list[str], workers: int):
        self.id = uuid.uuid4().hex[:8]
        self.project = project
        self.keys = keys
        self.workers = max(1, workers)
        self.state = "starting"
        self.total, self.done, self.errors, self.review = len(keys), 0, 0, 0
        self.current: set[str] = set()
        self.log: deque = deque(maxlen=300)
        self.started_at, self.finished_at = time.time(), None
        self.error: str | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._it = iter(keys)

    def to_dict(self) -> dict:
        elapsed = (self.finished_at or time.time()) - self.started_at
        eta = elapsed / self.done * (self.total - self.done) if self.done and self.state == "running" else None
        return {"id": self.id, "state": self.state, "total": self.total, "done": self.done,
                "errors": self.errors, "review": self.review, "current": sorted(self.current),
                "elapsed": round(elapsed, 1), "eta": round(eta, 1) if eta else None,
                "log": list(self.log)[-50:], "error": self.error}

    def start(self):
        threading.Thread(target=self._run, daemon=True).start()

    def stop(self):
        self._stop.set()
        if self.state == "running":
            self.state = "stopping"

    def _run(self):
        p = self.project
        try:
            cfg = p.cfg
            agent = build_agent(cfg)
        except Exception as e:
            self.state, self.error, self.finished_at = "error", f"{type(e).__name__}: {e}", time.time()
            return
        self.state = "running"
        self.log.append(f"started: {self.total} images, {self.workers} workers")

        def worker():
            while not self._stop.is_set():
                with self._lock:
                    key = next(self._it, None)
                    if key is None:
                        return
                    self.current.add(key)
                try:
                    path = p.images()[key]
                    p.backup(key, "rerun")
                    res = label_one(agent, cfg, path, p.images_root, p.dir)
                    p.touch(key)
                    with self._lock:
                        self.done += 1
                        if res["status"] != "done":
                            self.errors += 1
                            self.log.append(f"{path.name}: ERROR {res.get('error')}")
                        else:
                            self.review += int(bool(res.get("review")))
                            st = res.get("stats", {})
                            self.log.append(f"{path.name}: {len(res['annotations'])} labels, "
                                            f"{'review' if res.get('review') else 'ok'}, "
                                            f"{st.get('turns', 0)} turns, {st.get('total_seconds', 0)}s")
                except Exception as e:  # keep going with the other images
                    with self._lock:
                        self.done += 1
                        self.errors += 1
                        self.log.append(f"{key}: crash {type(e).__name__}: {e}")
                        traceback.print_exc()
                finally:
                    with self._lock:
                        self.current.discard(key)

        threads = [threading.Thread(target=worker, daemon=True) for _ in range(self.workers)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.finished_at = time.time()
        self.state = "stopped" if self._stop.is_set() and self.done < self.total else "done"
        self.log.append(f"{self.state}: {self.done}/{self.total} in {self.finished_at - self.started_at:.0f}s")


# =========================================================================== API models

class AnnIn(BaseModel):
    label: str
    bbox: list[float]
    polygons: list[list[float]] = []
    score: float = 1.0
    source: str = "human"
    tightened: bool = False
    needs_review: bool = False


class SaveIn(BaseModel):
    annotations: list[AnnIn]
    approve: bool = False


class ConfigIn(BaseModel):
    yaml: str


class JobIn(BaseModel):
    scope: str = "todo"            # todo | review | errors | all | keys
    keys: list[str] = []
    workers: int = 2
    force: bool = False            # also relabel images a human has edited


class Sam2In(BaseModel):
    box: list[float]


class Sam3In(BaseModel):
    phrases: list[str]
    score_threshold: float | None = None
    tiles: int = 1


def _poly_area(polys: list[list[float]]) -> float:
    total = 0.0
    for poly in polys:
        pts = np.asarray(poly, dtype=np.float64).reshape(-1, 2)
        if len(pts) >= 3:
            x, y = pts[:, 0], pts[:, 1]
            total += 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
    return float(total)


def _det_json(det, tolerance: float) -> dict:
    polys = mask_polygons(det.mask, tolerance) if det.mask is not None else []
    return {"bbox": [round(float(v), 2) for v in det.box], "polygons": polys, "score": round(float(det.score), 4),
            "area": float(det.mask.area) if det.mask is not None else None, "phrase": det.phrase}


# =========================================================================== app

def create_app(workspace: str | Path, template: str | Path | None = None) -> FastAPI:
    ws = Path(workspace).resolve()
    ws.mkdir(parents=True, exist_ok=True)
    template_data = yaml.safe_load(Path(template).read_text(encoding="utf-8")) if template else {}
    projects: dict[str, Project] = {}
    plock = threading.Lock()

    def load_all():
        for d in sorted(ws.iterdir()):
            if (d / "project.json").exists() and d.name not in projects:
                try:
                    projects[d.name] = Project(d)
                except Exception:
                    traceback.print_exc()

    load_all()

    def get(pid: str) -> Project:
        p = projects.get(pid)
        if p is None:
            raise HTTPException(404, f"unknown project {pid}")
        return p

    app = FastAPI(title="vlm-autolabel")

    # ------------------------------------------------------------------ projects
    @app.get("/api/projects")
    def list_projects():
        return [p.describe() for p in sorted(projects.values(), key=lambda p: p.meta.get("created_at", 0),
                                              reverse=True)]

    @app.get("/api/template")
    def get_template():
        return {"yaml": yaml.safe_dump(template_data or {}, sort_keys=False, allow_unicode=True)}

    @app.post("/api/projects")
    async def create_project(name: str = Form(...), labels: str = Form(...),
                             images_dir: str = Form(""), fps: float = Form(2.0),
                             config_yaml: str = Form(""),
                             images_zip: UploadFile | None = File(None),
                             video: UploadFile | None = File(None)):
        try:
            label_specs = [LabelSpec.model_validate(x) for x in json.loads(labels)]
        except Exception as e:
            raise HTTPException(400, f"bad labels: {e}")
        if not label_specs:
            raise HTTPException(400, "add at least one label")
        data = json.loads(json.dumps(template_data or {}))
        if config_yaml.strip():
            try:
                _deep_merge(data, yaml.safe_load(config_yaml) or {})
            except yaml.YAMLError as e:
                raise HTTPException(400, f"bad YAML: {e}")
        data["labels"] = [s.model_dump() for s in label_specs]
        try:
            cfg = Config.model_validate(data)
        except Exception as e:
            raise HTTPException(400, f"bad config: {e}")

        pid = uuid.uuid4().hex[:10]
        pdir = ws / pid
        pdir.mkdir()
        try:
            if images_zip is not None and images_zip.filename:
                root = pdir / "images"
                root.mkdir()
                with tempfile.TemporaryFile() as tmp:
                    shutil.copyfileobj(images_zip.file, tmp)
                    tmp.seek(0)
                    with zipfile.ZipFile(tmp) as zf:
                        for m in zf.infolist():
                            mp = Path(m.filename)
                            if m.is_dir() or mp.parts[0] == "__MACOSX" or mp.suffix.lower() not in IMAGE_EXT:
                                continue
                            safe = Path(*[part for part in mp.parts if part not in ("..", "/", "")])
                            dst = root / safe
                            dst.parent.mkdir(parents=True, exist_ok=True)
                            with zf.open(m) as src, open(dst, "wb") as out:
                                shutil.copyfileobj(src, out)
            elif video is not None and video.filename:
                root = pdir / "images"
                root.mkdir()
                vpath = pdir / ("input_" + Path(video.filename).name)
                with open(vpath, "wb") as f:
                    shutil.copyfileobj(video.file, f)
                n = _extract_frames(vpath, root, fps)
                vpath.unlink()
                if n == 0:
                    raise HTTPException(400, "no frames could be read from the video")
            elif images_dir.strip():
                root = Path(images_dir.strip()).expanduser().resolve()
                if not root.exists():
                    raise HTTPException(400, f"folder not found on the server: {root}")
            else:
                raise HTTPException(400, "give an images folder, a zip or a video")
            meta = {"id": pid, "name": name.strip() or pid, "images_root": str(root),
                    "created_at": time.time()}
            (pdir / "project.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
            proj = Project(pdir)
            proj.save_config(cfg)
            if not proj.images():
                raise HTTPException(400, "no images found")
        except HTTPException:
            shutil.rmtree(pdir, ignore_errors=True)
            raise
        except Exception as e:
            shutil.rmtree(pdir, ignore_errors=True)
            raise HTTPException(400, f"{type(e).__name__}: {e}")
        with plock:
            projects[pid] = proj
        return proj.describe()

    @app.get("/api/projects/{pid}")
    def project_info(pid: str):
        return get(pid).describe()

    @app.delete("/api/projects/{pid}")
    def delete_project(pid: str):
        p = get(pid)
        if p.job and p.job.state in ("starting", "running", "stopping"):
            raise HTTPException(409, "stop the running job first")
        with plock:
            projects.pop(pid, None)
        shutil.rmtree(p.dir, ignore_errors=True)  # uploaded images live inside; a folder path is untouched
        return {"deleted": pid}

    @app.get("/api/projects/{pid}/config")
    def get_config(pid: str):
        return {"yaml": (get(pid).dir / "config.yaml").read_text(encoding="utf-8")}

    @app.put("/api/projects/{pid}/config")
    def put_config(pid: str, body: ConfigIn):
        p = get(pid)
        try:
            cfg = Config.model_validate(yaml.safe_load(body.yaml) or {})
        except Exception as e:
            raise HTTPException(400, str(e))
        p.save_config(cfg)
        return p.describe()

    @app.put("/api/projects/{pid}/labels")
    def put_labels(pid: str, labels: list[LabelSpec]):
        p = get(pid)
        try:
            cfg = p.cfg.model_copy(update={"labels": labels})
            cfg = Config.model_validate(json.loads(cfg.model_dump_json()))
        except Exception as e:
            raise HTTPException(400, str(e))
        p.save_config(cfg)
        return p.describe()

    @app.get("/api/projects/{pid}/health")
    def health(pid: str):
        p = get(pid)
        out = {}
        for name, fn in (("sam3", p.sam3), ("sam2", p.sam2)):
            try:
                b = fn()
                if b is None:
                    out[name] = {"ok": None, "msg": "off"}
                else:
                    msg = b.health()
                    out[name] = {"ok": msg == "ok", "msg": msg}
            except Exception as e:
                out[name] = {"ok": False, "msg": f"{type(e).__name__}: {e}"}
        if p.cfg.vlm.backend == "none":
            out["vlm"] = {"ok": None, "msg": "off (SAM-only)"}
        else:
            try:
                from openai import OpenAI
                c = OpenAI(base_url=p.cfg.vlm.base_url, api_key=p.cfg.vlm.api_key, timeout=3, max_retries=0)
                ids = [m.id for m in c.models.list().data]
                ok = p.cfg.vlm.model in ids
                out["vlm"] = {"ok": ok, "msg": "ok" if ok else f"model not served; server has {ids[:3]}"}
            except Exception as e:
                out["vlm"] = {"ok": False, "msg": f"{type(e).__name__}: {e}"}
        return out

    # ------------------------------------------------------------------ images
    @app.get("/api/projects/{pid}/images")
    def list_project_images(pid: str, refresh: bool = False):
        p = get(pid)
        imgs = p.images(refresh)
        idx = p.index()
        return [{"key": k, "name": path.name, "rel": str(path.relative_to(p.images_root))
                 if path.is_relative_to(p.images_root) else path.name, **idx.get(k, _summary(None))}
                for k, path in imgs.items()]

    @app.get("/api/projects/{pid}/images/{key}")
    def image_info(pid: str, key: str):
        p = get(pid)
        path = p.path_of(key)
        res = p.result(key)
        if res is None or "width" not in res:
            img = cv2.imread(str(path), cv2.IMREAD_COLOR)
            h, w = (img.shape[:2] if img is not None else (0, 0))
            base = {"width": w, "height": h, "annotations": []}
            res = {**base, **(res or {})}
        return {"key": key, "name": path.name, **_summary(p.result(key)), "result": res}

    @app.get("/api/projects/{pid}/images/{key}/file")
    def image_file(pid: str, key: str):
        return FileResponse(get(pid).path_of(key))

    @app.get("/api/projects/{pid}/images/{key}/trace")
    def image_trace(pid: str, key: str):
        p = get(pid)
        f = p.dir / "traces" / f"{key}.json"
        if not f.exists():
            return {"trace": []}
        return {"trace": json.loads(f.read_text(encoding="utf-8")).get("trace", [])}

    @app.put("/api/projects/{pid}/images/{key}/annotations")
    def save_annotations(pid: str, key: str, body: SaveIn):
        p = get(pid)
        path = p.path_of(key)
        names = set(p.cfg.label_names)
        with p.lock:
            res = p.result(key)
            if res is None or res.get("status") != "done":
                img = cv2.imread(str(path), cv2.IMREAD_COLOR)
                h, w = img.shape[:2]
                res = {"image": str(path), "width": w, "height": h, "status": "done", "mode": "human",
                       "review": False, "review_reasons": [], "notes": "", "annotations": [], "stats": {}}
            elif not res.get("human_edited"):
                p.backup(key, "agent")
            anns = []
            for i, a in enumerate(body.annotations, start=1):
                if a.label not in names:
                    raise HTTPException(400, f"unknown label {a.label}")
                x1, y1, x2, y2 = a.bbox
                x1, x2 = sorted([max(0.0, x1), min(float(res["width"]), x2)])
                y1, y2 = sorted([max(0.0, y1), min(float(res["height"]), y2)])
                anns.append({"id": i, "label": a.label, "bbox": [round(v, 2) for v in (x1, y1, x2, y2)],
                             "score": a.score, "source": a.source, "sam_phrases": [], "tightened": a.tightened,
                             "needs_review": a.needs_review, "polygons": a.polygons,
                             "area": _poly_area(a.polygons) if a.polygons else (x2 - x1) * (y2 - y1)})
            res["annotations"] = anns
            res["human_edited"] = True
            res["edited_at"] = time.time()
            if body.approve:
                res["human_verified"] = True
                res["review"] = False
            p.result_path(key).parent.mkdir(exist_ok=True)
            p.result_path(key).write_text(json.dumps(res, indent=1), encoding="utf-8")
            p.touch(key)
        return {"key": key, **_summary(res), "result": res}

    @app.post("/api/projects/{pid}/images/{key}/unverify")
    def unverify(pid: str, key: str):
        p = get(pid)
        with p.lock:
            res = p.result(key)
            if res is None:
                raise HTTPException(404, "not labeled")
            res["human_verified"] = False
            p.result_path(key).write_text(json.dumps(res, indent=1), encoding="utf-8")
            p.touch(key)
        return _summary(res)

    # ------------------------------------------------------------------ interactive models
    @app.post("/api/projects/{pid}/images/{key}/sam2")
    def sam2_refine(pid: str, key: str, body: Sam2In):
        p = get(pid)
        sam2 = p.sam2()
        if sam2 is None:
            raise HTTPException(400, "SAM2.1 is disabled in this project's config")
        img = load_rgb(p.path_of(key))
        det = sam2.predict(img, box=np.asarray(body.box, dtype=np.float64))
        if det is None:
            raise HTTPException(422, "SAM2.1 found nothing in that box")
        return _det_json(det, p.cfg.output.polygon_tolerance)

    @app.post("/api/projects/{pid}/images/{key}/sam3")
    def sam3_predict(pid: str, key: str, body: Sam3In):
        p = get(pid)
        phrases = [x.strip() for x in body.phrases if x.strip()]
        if not phrases:
            raise HTTPException(400, "no phrases")
        img = load_rgb(p.path_of(key))
        session = ImageSession(str(p.path_of(key)), img)
        ctx = ToolContext(p.cfg, p.sam3(), p.sam2(), session)
        results = run_sam3_region(ctx, phrases, session.views["full"], max(1, min(4, body.tiles)),
                                  body.score_threshold)
        out = []
        for phrase, dets in zip(phrases, results):
            for d in dets:
                d.phrase = phrase
                out.append(_det_json(d, p.cfg.output.polygon_tolerance))
        return {"detections": out, "seconds": round(ctx.sam_seconds, 2)}

    # ------------------------------------------------------------------ jobs
    @app.post("/api/projects/{pid}/jobs")
    def start_job(pid: str, body: JobIn):
        p = get(pid)
        if p.job and p.job.state in ("starting", "running", "stopping"):
            raise HTTPException(409, "a job is already running in this project")
        idx = p.index()
        if body.scope == "keys":
            keys = [k for k in body.keys if k in idx]
        elif body.scope == "all":
            keys = list(idx)
        else:
            want = {"todo": {"todo"}, "review": {"review"}, "errors": {"error"}}.get(body.scope)
            if want is None:
                raise HTTPException(400, f"bad scope {body.scope}")
            keys = [k for k, s in idx.items() if s["status"] in want]
        if not body.force:
            keys = [k for k in keys if not idx[k]["edited"] and idx[k]["status"] != "verified"]
        if not keys:
            raise HTTPException(400, "nothing to label for that selection")
        p.job = Job(p, keys, body.workers)
        p.job.start()
        return p.job.to_dict()

    @app.get("/api/projects/{pid}/jobs/current")
    def job_status(pid: str):
        p = get(pid)
        return p.job.to_dict() if p.job else None

    @app.post("/api/projects/{pid}/jobs/current/stop")
    def job_stop(pid: str):
        p = get(pid)
        if p.job:
            p.job.stop()
            return p.job.to_dict()
        return None

    # ------------------------------------------------------------------ export
    @app.get("/api/projects/{pid}/export")
    def export(pid: str, format: str = "coco", exclude_review: bool = False, images: bool = True):
        p = get(pid)
        if format not in ("coco", "yolo", "yolo_seg"):
            raise HTTPException(400, "format must be coco, yolo or yolo_seg")
        cfg = p.cfg.model_copy(update={"output": p.cfg.output.model_copy(update={"yolo_images": "none"})})
        tmpdir = Path(tempfile.mkdtemp(prefix="autolabel_export_"))
        try:
            shutil.copytree(p.dir / "per_image", tmpdir / "per_image") if (p.dir / "per_image").exists() \
                else (tmpdir / "per_image").mkdir()
            summary = export_all(cfg, tmpdir, p.images_root, [format], exclude_review)
            zpath = tmpdir / "export.zip"
            with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
                if format == "coco":
                    coco = json.loads((tmpdir / "coco" / "annotations.json").read_text())
                    zf.writestr("annotations.json", json.dumps(coco))
                    if images:
                        for im in coco["images"]:
                            src = p.images_root / im["file_name"]
                            if src.exists():
                                zf.write(src, f"images/{im['file_name']}")
                else:
                    sub = tmpdir / format
                    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(cfg.label_names))
                    zf.writestr("data.yaml", f"path: .\ntrain: images\nval: images\nnames:\n{names}\n")
                    for lbl in sorted((sub / "labels").glob("*.txt")):
                        zf.write(lbl, f"labels/{lbl.name}")
                        if images:
                            src = next((v for k, v in p.images().items() if k == lbl.stem), None)
                            if src is not None:
                                zf.write(src, f"images/{lbl.stem}{src.suffix.lower()}")
                zf.writestr("summary.json", json.dumps(summary, indent=2))
        except Exception:
            shutil.rmtree(tmpdir, ignore_errors=True)
            raise
        fname = f"{p.meta['name'].replace(' ', '_')}_{format}.zip"
        return FileResponse(zpath, filename=fname, media_type="application/zip",
                            background=BackgroundTask(shutil.rmtree, tmpdir, ignore_errors=True))

    # ------------------------------------------------------------------ static UI
    if (WEB_DIR / "index.html").exists():
        app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
    else:
        @app.get("/")
        def no_ui():
            return JSONResponse({"error": "UI not built. Run: cd frontend && npm install && npm run build"})

    return app


def _deep_merge(dst: dict, src: dict) -> dict:
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            _deep_merge(dst[k], v)
        else:
            dst[k] = v
    return dst


def _extract_frames(video: Path, out_dir: Path, fps: float) -> int:
    cap = cv2.VideoCapture(str(video))
    native = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(native / fps))) if fps and fps > 0 else 1
    i = n = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            cv2.imwrite(str(out_dir / f"frame_{i:06d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            n += 1
        i += 1
    cap.release()
    return n


def serve(workspace: str, template: str | None, host: str, port: int):
    import uvicorn
    uvicorn.run(create_app(workspace, template), host=host, port=port, log_level="info")


__all__ = ["create_app", "serve"]
