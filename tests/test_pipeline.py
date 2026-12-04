import json

import cv2
import numpy as np
import pytest
from conftest import CARS, H, W, ScriptedVLM, gt_boxes, make_scene

from autolabel.backends.mock import MockSam2, MockSam3
from autolabel.config import load_config
from autolabel.geometry import CroppedMask, box_iou, logits_to_mask, mask_polygons
from autolabel.runner import run_folder
from autolabel.vlm import parse_text_tool_calls, prune_images

CFG = {
    "labels": [{"name": "car", "description": "any car", "sam_prompts": ["car", "vehicle"]},
               {"name": "person"}],
    "sam3": {"backend": "mock"},
    "sam2": {"enabled": True, "backend": "mock"},
    "output": {"formats": ["coco", "yolo", "yolo_seg"]},
}


def _cfg(tmp_path, **over):
    import yaml
    data = json.loads(json.dumps(CFG))
    for k, v in over.items():
        data.setdefault(k.split(".")[0], {})[k.split(".")[1]] = v
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(data))
    return load_config(p)


def _match(pred, gt, tol=1.5):
    left = list(gt)
    for b in pred:
        best = min(left, key=lambda g: np.abs(np.array(g) - np.array(b)).max(), default=None)
        if best is None or np.abs(np.array(best) - np.array(b)).max() > tol:
            return False
        left.remove(best)
    return not left


# --------------------------------------------------------------------------- geometry

def test_logits_to_mask_matches_full_resize():
    rng = np.random.default_rng(1)
    logits = rng.normal(-3, 1, (288, 288)).astype(np.float32)
    logits[100:130, 40:90] = 4
    w, h = 1919, 1081
    full = cv2.resize(logits, (w, h), interpolation=cv2.INTER_LINEAR) > 0
    m = logits_to_mask(logits, (0, 0, w, h), w, h)
    ref = full.copy()
    # logits_to_mask evaluates only around the positive cells; compare there
    win = m.to_full(w, h)
    ys, xs = np.nonzero(full)
    sel = (xs > 40 * w / 288) & (xs < 90 * w / 288) & (ys > 100 * h / 288) & (ys < 130 * h / 288)
    ref[:] = False
    ref[ys[sel], xs[sel]] = True
    assert (win & ref).sum() / ref.sum() > 0.999


def test_polygons_roundtrip():
    arr = np.zeros((50, 80), bool)
    arr[10:40, 5:70] = True
    polys = mask_polygons(CroppedMask(100, 200, arr), tolerance=0.5)
    pts = np.array(polys[0]).reshape(-1, 2)
    assert pts[:, 0].min() == 105 and pts[:, 0].max() == 169
    assert pts[:, 1].min() == 210 and pts[:, 1].max() == 239


def test_mock_sam3_misses_tiny_object_on_full_frame_but_not_on_tiles():
    img = make_scene()
    sam = MockSam3()
    dets = sam.segment(img, ["car"])[0]
    tiny = [1700, 900, 1705, 902]
    assert not any(box_iou(d.box, tiny) > 0.1 for d in dets)
    crop = img[700:1080, 1500:1920]
    dets = [d.shifted(1500, 700) for d in sam.segment(crop, ["car"])[0]]
    assert any(box_iou(d.box, tiny) > 0.1 for d in dets)


# --------------------------------------------------------------------------- vlm helpers

def test_text_tool_call_fallback():
    text = 'ok <tool_call>{"name": "accept", "arguments": {"ids": [1, 2], "label": "car"}}</tool_call>'
    calls = parse_text_tool_calls(text, {"accept"})
    assert calls[0].name == "accept" and json.loads(calls[0].arguments)["ids"] == [1, 2]
    calls = parse_text_tool_calls('```json\n[{"name": "finish", "arguments": {}}]\n```', {"finish"})
    assert calls[0].name == "finish"


def test_prune_images_keeps_first_user_and_last_k():
    img = {"type": "image_url", "image_url": {"url": "x"}}
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": [img, img]}]
    msgs += [{"role": "user", "content": [img]} for _ in range(5)]
    prune_images(msgs, keep_last=2)
    kinds = [p["type"] for m in msgs[1:] for p in m["content"]]
    assert kinds == ["image_url", "image_url", "text", "text", "text", "image_url", "image_url"]


# --------------------------------------------------------------------------- end to end

@pytest.mark.parametrize("text_mode", [False, True])
def test_end_to_end(tmp_path, scene_dir, text_mode):
    cfg = _cfg(tmp_path)
    out = tmp_path / "out"
    vlm = ScriptedVLM(text_mode=text_mode)
    summary = run_folder(cfg, scene_dir, out, workers=1, vlm=vlm, sam3=MockSam3(), sam2=MockSam2(),
                         log=lambda *a: None)
    assert summary["done"] == 2 and summary["errors"] == 0
    assert summary["labels_per_class"] == {"car": 8, "person": 4}

    res = json.loads((out / "per_image" / "sub__frame_0.json").read_text())
    assert res["finished_by_vlm"] and not res["review"], res["review_reasons"]
    got = {"car": [], "person": []}
    for a in res["annotations"]:
        got[a["label"]].append(a["bbox"])
        assert a["tightened"], a  # every accepted label went through SAM2.1
    gt = gt_boxes()
    assert _match(got["car"], gt["car"]), got["car"]
    assert _match(got["person"], gt["person"]), got["person"]
    assert res["stats"]["tool_calls"]["segment_at"] == 1
    trace = json.loads((out / "traces" / "sub__frame_0.json").read_text())
    seg_at = [c for s in trace["trace"] for c in s["calls"] if c["name"] == "segment_at"][0]
    assert "same object as existing candidate" in seg_at["result"]

    # COCO
    coco = json.loads((out / "coco" / "annotations.json").read_text())
    assert len(coco["images"]) == 2 and len(coco["annotations"]) == 12
    assert {c["name"] for c in coco["categories"]} == {"car", "person"}
    from pycocotools.coco import COCO
    c = COCO(str(out / "coco" / "annotations.json"))
    for ann in c.loadAnns(c.getAnnIds()):
        m = c.annToMask(ann)
        assert m.sum() > 0

    # YOLO detect: centers/sizes normalized, tiny car present
    lines = (out / "yolo" / "labels" / "sub__frame_0.txt").read_text().strip().splitlines()
    assert len(lines) == 6
    vals = np.array([[float(v) for v in ln.split()[1:]] for ln in lines])
    assert (vals >= 0).all() and (vals <= 1).all()
    x1, y1, x2, y2 = CARS[3]
    tiny = [(x1 + x2 + 1) / 2 / W, (y1 + y2 + 1) / 2 / H]
    assert np.abs(vals[:, :2] - tiny).max(axis=1).min() < 1e-3
    assert (out / "yolo" / "images" / "sub__frame_0.png").exists()
    assert "names:" in (out / "yolo" / "data.yaml").read_text()
    # YOLO seg: polygons
    seg = (out / "yolo_seg" / "labels" / "sub__frame_0.txt").read_text().strip().splitlines()
    assert all(len(s.split()) >= 7 for s in seg)
    assert (out / "viz" / "sub__frame_0.jpg").exists()


def test_resume_skips_done_images(tmp_path, scene_dir):
    cfg = _cfg(tmp_path)
    out = tmp_path / "out"
    run_folder(cfg, scene_dir, out, vlm=ScriptedVLM(), sam3=MockSam3(), sam2=MockSam2(), log=lambda *a: None)
    vlm = ScriptedVLM()
    run_folder(cfg, scene_dir, out, vlm=vlm, sam3=MockSam3(), sam2=MockSam2(), log=lambda *a: None)
    assert vlm.turns == 0


def test_without_sam2_and_pending_policy(tmp_path, scene_dir):
    cfg = _cfg(tmp_path, **{"sam2.enabled": False})

    class LazyVLM:  # finishes immediately, leaving everything pending
        turns = 0

        def chat(self, messages, tools):
            from autolabel.vlm import Reply, ToolCall
            self.turns += 1
            assert "tighten" not in {t["function"]["name"] for t in tools}
            return Reply("", [ToolCall("x", "finish", "{}")])

    out = tmp_path / "out"
    summary = run_folder(cfg, scene_dir, out, vlm=LazyVLM(), sam3=MockSam3(), sam2=None, log=lambda *a: None)
    assert summary["needs_review"] == 2  # pending candidates -> review
    res = json.loads((out / "per_image" / "sub__frame_0.json").read_text())
    assert res["annotations"] == [] and any("unverified" in r for r in res["review_reasons"])


def test_tool_errors_are_returned_to_the_model(tmp_path):
    from autolabel.state import ImageSession
    from autolabel.tools import ToolContext, execute_tool
    cfg = _cfg(tmp_path)
    s = ImageSession("x.png", make_scene())
    ctx = ToolContext(cfg, MockSam3(), MockSam2(), s)
    assert execute_tool(ctx, "accept", '{"ids": [99], "label": "car"}').text.startswith("Accepted as 'car': nothing")
    assert "unknown label" in execute_tool(ctx, "accept", '{"ids": [1], "label": "tank"}').text
    assert "ERROR" in execute_tool(ctx, "segment", '{"phrase": ""}').text
    assert "ERROR" in execute_tool(ctx, "zoom", '{"region": [1, 2, 3]}').text
    assert "unknown tool" in execute_tool(ctx, "fly", "{}").text
    r = execute_tool(ctx, "segment", {"phrase": "person", "region": [200, 500, 400, 800]})
    assert "1 new" in r.text and r.images
    r = execute_tool(ctx, "segment_at", {"point": [260, 648], "phrase": "person"})  # (500, 700) px
    assert "same object" in r.text
    r = execute_tool(ctx, "add_box", {"box": [604, 148, 646, 227], "label": "person"})  # 2nd person, rough
    assert "refined by SAM2.1" in r.text


def test_tool_results_as_user_mode(tmp_path, scene_dir):
    cfg = _cfg(tmp_path, **{"vlm.tool_results_as_user": True})
    seen_roles = set()

    class Spy(ScriptedVLM):
        def chat(self, messages, tools):
            seen_roles.update(m["role"] for m in messages)
            assert not any(m.get("tool_calls") for m in messages)
            return super().chat(messages, tools)

    summary = run_folder(cfg, scene_dir, tmp_path / "out", vlm=Spy(), sam3=MockSam3(), sam2=MockSam2(),
                         log=lambda *a: None)
    assert "tool" not in seen_roles
    assert summary["labels_per_class"] == {"car": 8, "person": 4}
