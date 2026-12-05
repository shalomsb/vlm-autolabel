"""Per-image results -> COCO / YOLO detect / YOLO seg, plus review list and summary."""
from __future__ import annotations

import csv
import json
import os
import shutil
from collections import Counter
from pathlib import Path


def image_key(path: Path, root: Path) -> str:
    """Unique, filesystem-safe name for an image (relative path with '/' -> '__')."""
    try:
        rel = path.resolve().relative_to(root.resolve())
    except ValueError:
        rel = Path(path.name)
    return "__".join(rel.with_suffix("").parts)


def load_results(out_dir: Path) -> list[dict]:
    results = []
    for p in sorted((out_dir / "per_image").glob("*.json")):
        results.append(json.loads(p.read_text(encoding="utf-8")))
    return results


def _usable(results, exclude_review: bool):
    for r in results:
        if r.get("status") != "done":
            continue
        if exclude_review and r.get("review"):
            continue
        yield r


def export_coco(results, label_names, out_path: Path, images_root: Path, exclude_review=False):
    cats = [{"id": i + 1, "name": n, "supercategory": "object"} for i, n in enumerate(label_names)]
    cat_id = {n: i + 1 for i, n in enumerate(label_names)}
    images, anns = [], []
    aid = 1
    for iid, r in enumerate(_usable(results, exclude_review), start=1):
        p = Path(r["image"])
        try:
            fname = str(p.resolve().relative_to(images_root.resolve()))
        except ValueError:
            fname = str(p)
        images.append({"id": iid, "file_name": fname, "width": r["width"], "height": r["height"]})
        for a in r["annotations"]:
            if a["label"] not in cat_id:  # label removed from the project
                continue
            x1, y1, x2, y2 = a["bbox"]
            seg = a.get("polygons") or [[x1, y1, x2, y1, x2, y2, x1, y2]]
            anns.append({"id": aid, "image_id": iid, "category_id": cat_id[a["label"]],
                         "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
                         "area": a.get("area", (x2 - x1) * (y2 - y1)), "segmentation": seg, "iscrowd": 0,
                         "score": a.get("score", 1.0), "source": a.get("source", "human")})
            aid += 1
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"info": {"description": "vlm-autolabel"}, "images": images,
                                    "annotations": anns, "categories": cats}), encoding="utf-8")
    return len(images), len(anns)


def _yolo_poly(a, w, h) -> list[float]:
    if a.get("polygons"):
        poly = max(a["polygons"], key=len)  # YOLO-seg takes one polygon per object
    else:
        x1, y1, x2, y2 = a["bbox"]
        poly = [x1, y1, x2, y1, x2, y2, x1, y2]
    out = []
    for i in range(0, len(poly), 2):
        out += [min(1.0, max(0.0, poly[i] / w)), min(1.0, max(0.0, poly[i + 1] / h))]
    return out


def export_yolo(results, label_names, out_dir: Path, images_root: Path, seg: bool, link: str,
                exclude_review=False):
    img_dir, lbl_dir = out_dir / "images", out_dir / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    idx = {n: i for i, n in enumerate(label_names)}
    n_img = n_obj = 0
    for r in _usable(results, exclude_review):
        src = Path(r["image"])
        key = image_key(src, images_root)
        w, h = r["width"], r["height"]
        lines = []
        for a in r["annotations"]:
            if a["label"] not in idx:
                continue
            if seg:
                coords = _yolo_poly(a, w, h)
            else:
                x1, y1, x2, y2 = a["bbox"]
                coords = [(x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h]
            lines.append(f"{idx[a['label']]} " + " ".join(f"{v:.6f}" for v in coords))
        (lbl_dir / f"{key}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        dst = img_dir / f"{key}{src.suffix.lower()}"
        if link != "none" and not dst.exists():
            if link == "symlink":
                os.symlink(src.resolve(), dst)
            else:
                shutil.copy2(src, dst)
        n_img += 1
        n_obj += len(lines)
    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(label_names))
    (out_dir / "data.yaml").write_text(
        f"path: {out_dir.resolve()}\ntrain: images\nval: images  # split before training\nnames:\n{names}\n",
        encoding="utf-8")
    return n_img, n_obj


def export_all(cfg, out_dir: Path, images_root: Path, formats=None, exclude_review=None) -> dict:
    out_dir = Path(out_dir)
    results = load_results(out_dir)
    formats = formats or cfg.output.formats
    exclude = cfg.output.exclude_review if exclude_review is None else exclude_review
    report = {}
    if "coco" in formats:
        report["coco"] = export_coco(results, cfg.label_names, out_dir / "coco" / "annotations.json",
                                     images_root, exclude)
    if "yolo" in formats:
        report["yolo"] = export_yolo(results, cfg.label_names, out_dir / "yolo", images_root, False,
                                     cfg.output.yolo_images, exclude)
    if "yolo_seg" in formats:
        report["yolo_seg"] = export_yolo(results, cfg.label_names, out_dir / "yolo_seg", images_root, True,
                                         cfg.output.yolo_images, exclude)
    with open(out_dir / "review.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["image", "status", "reasons", "notes", "n_labels"])
        for r in results:
            if r.get("review") or r.get("status") != "done":
                wr.writerow([r["image"], r.get("status"), "; ".join(r.get("review_reasons", [])),
                             r.get("notes", "") or r.get("error", ""), len(r.get("annotations", []))])
    per_label = Counter(a["label"] for r in results for a in r.get("annotations", []))
    done = [r for r in results if r.get("status") == "done"]
    summary = {
        "images": len(results),
        "done": len(done),
        "errors": sum(1 for r in results if r.get("status") != "done"),
        "needs_review": sum(1 for r in results if r.get("review")),
        "labels_per_class": dict(per_label),
        "mean_seconds_per_image": round(sum(r.get("stats", {}).get("total_seconds", 0) for r in done)
                                        / max(1, len(done)), 2),
        "exports": report,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
