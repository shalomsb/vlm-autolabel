"""Run the agent over a folder of images (resumable, multi-threaded)."""
from __future__ import annotations

import json
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2

from .agent import LabelingAgent, load_rgb
from .backends import make_sam2, make_sam3
from .export import export_all, image_key
from .render import draw_final

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def list_images(root: Path, limit: int | None = None) -> list[Path]:
    root = Path(root)
    paths = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.suffix.lower() in IMAGE_EXT)
    return paths[:limit] if limit else paths


def build_agent(cfg, vlm=None, sam3=None, sam2=None) -> LabelingAgent:
    """Agent with backends from the config (explicit objects win, used by tests)."""
    if vlm is None and cfg.vlm.backend != "none":
        from .vlm import VLMClient
        vlm = VLMClient(cfg.vlm)
    sam3 = sam3 or make_sam3(cfg.sam3)
    sam2 = sam2 if sam2 is not None else make_sam2(cfg.sam2)
    return LabelingAgent(cfg, sam3, sam2, vlm)


def label_one(agent: LabelingAgent, cfg, p: Path, root: Path, out_dir: Path) -> dict:
    """Label one image and write per_image/, traces/ and viz/ for it."""
    key = image_key(p, root)
    try:
        img = load_rgb(p)
        res = agent.run(p, img)
        trace = {"trace": res.pop("_trace"), "messages": res.pop("_messages")}
        if cfg.output.save_traces:
            (out_dir / "traces").mkdir(parents=True, exist_ok=True)
            (out_dir / "traces" / f"{key}.json").write_text(json.dumps(trace, indent=1, default=str),
                                                             encoding="utf-8")
        if cfg.output.save_viz:
            (out_dir / "viz").mkdir(parents=True, exist_ok=True)
            viz = draw_final(img, res["annotations"], cfg.label_names)
            cv2.imwrite(str(out_dir / "viz" / f"{key}.jpg"), cv2.cvtColor(viz, cv2.COLOR_RGB2BGR))
    except Exception as e:
        res = {"image": str(p), "status": "error", "error": f"{type(e).__name__}: {e}",
               "traceback": traceback.format_exc(), "annotations": [], "review": True,
               "review_reasons": ["error"]}
    (out_dir / "per_image").mkdir(parents=True, exist_ok=True)
    (out_dir / "per_image" / f"{key}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def run_folder(cfg, images: Path, out_dir: Path, workers: int = 1, limit: int | None = None,
               overwrite: bool = False, vlm=None, sam3=None, sam2=None, log=print) -> dict:
    images, out_dir = Path(images), Path(out_dir)
    root = images if images.is_dir() else images.parent
    for sub in ("per_image", "viz", "traces"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    (out_dir / "config.resolved.json").write_text(cfg.model_dump_json(indent=2), encoding="utf-8")
    (out_dir / "run_info.json").write_text(json.dumps({"images_root": str(root.resolve())}), encoding="utf-8")
    agent = build_agent(cfg, vlm, sam3, sam2)

    paths = list_images(images, limit)
    todo = [p for p in paths if overwrite or not (out_dir / "per_image" / f"{image_key(p, root)}.json").exists()]
    log(f"{len(paths)} images, {len(paths) - len(todo)} already done, {len(todo)} to label")

    def work(p: Path) -> dict:
        return label_one(agent, cfg, p, root, out_dir)

    t0 = time.perf_counter()
    done = 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {pool.submit(work, p): p for p in todo}
        for fut in as_completed(futures):
            res = fut.result()
            done += 1
            name = Path(res["image"]).name
            if res["status"] == "done":
                st = res["stats"]
                log(f"[{done}/{len(todo)}] {name}: {len(res['annotations'])} labels, "
                    f"review={'yes' if res['review'] else 'no'}, turns={st['turns']}, {st['total_seconds']}s")
            else:
                log(f"[{done}/{len(todo)}] {name}: ERROR {res['error']}")
    log(f"labeling took {time.perf_counter() - t0:.1f}s")
    summary = export_all(cfg, out_dir, root)
    log(json.dumps(summary, indent=2))
    return summary
