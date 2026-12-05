"""API tests: a project on synthetic images with mock SAM3/SAM2.1 and SAM-only mode (no VLM)."""
import io
import json
import time
import zipfile

import cv2
import pytest
import yaml
from conftest import make_scene

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from autolabel.server import create_app  # noqa: E402

TEMPLATE = {"sam3": {"backend": "mock"}, "sam2": {"enabled": True, "backend": "mock"},
            "vlm": {"backend": "none"}, "agent": {"prepass_tiles": 3}, "labels": [{"name": "x"}]}
LABELS = [{"name": "car", "sam_prompts": ["car"]}, {"name": "person"}]


@pytest.fixture
def client(tmp_path):
    imgs = tmp_path / "frames"
    imgs.mkdir()
    for i in range(3):
        cv2.imwrite(str(imgs / f"f{i}.jpg"), cv2.cvtColor(make_scene(i), cv2.COLOR_RGB2BGR))
    tpl = tmp_path / "tpl.yaml"
    tpl.write_text(yaml.safe_dump(TEMPLATE))
    app = create_app(tmp_path / "ws", tpl)
    c = TestClient(app)
    c.images_dir = imgs
    return c


def _wait(c, pid, timeout=60):
    t0 = time.time()
    while time.time() - t0 < timeout:
        j = c.get(f"/api/projects/{pid}/jobs/current").json()
        if j and j["state"] in ("done", "stopped", "error"):
            return j
        time.sleep(0.2)
    raise AssertionError("job did not finish")


def test_full_flow(client):
    c = client
    r = c.post("/api/projects", data={"name": "demo", "labels": json.dumps(LABELS),
                                      "images_dir": str(c.images_dir)})
    assert r.status_code == 200, r.text
    pid = r.json()["id"]
    assert r.json()["counts"]["todo"] == 3
    assert [p["id"] for p in c.get("/api/projects").json()] == [pid]

    h = c.get(f"/api/projects/{pid}/health").json()
    assert h["sam3"]["ok"] and h["sam2"]["ok"] and h["vlm"]["ok"] is None

    imgs = c.get(f"/api/projects/{pid}/images").json()
    assert len(imgs) == 3 and all(i["status"] == "todo" for i in imgs)
    key = imgs[0]["key"]
    info = c.get(f"/api/projects/{pid}/images/{key}").json()
    assert info["result"]["width"] == 1920 and info["status"] == "todo"
    assert c.get(f"/api/projects/{pid}/images/{key}/file").status_code == 200

    # run all todo images (SAM-only mode)
    j = c.post(f"/api/projects/{pid}/jobs", json={"scope": "todo", "workers": 2}).json()
    assert j["total"] == 3
    j = _wait(c, pid)
    assert j["state"] == "done" and j["done"] == 3 and j["errors"] == 0, j
    assert c.post(f"/api/projects/{pid}/jobs", json={"scope": "todo"}).status_code == 400  # nothing left

    info = c.get(f"/api/projects/{pid}/images/{key}").json()
    labels = sorted(a["label"] for a in info["result"]["annotations"])
    assert labels == ["car"] * 4 + ["person"] * 2, labels
    assert info["result"]["mode"] == "sam_only"

    # interactive SAM2.1 and SAM3
    r = c.post(f"/api/projects/{pid}/images/{key}/sam2", json={"box": [190, 290, 395, 400]}).json()
    assert abs(r["bbox"][0] - 200) <= 1 and abs(r["bbox"][2] - 381) <= 1 and r["polygons"]
    r = c.post(f"/api/projects/{pid}/images/{key}/sam3", json={"phrases": ["person"]}).json()
    assert len(r["detections"]) == 2

    # human edit: drop one car, add a box, approve
    anns = info["result"]["annotations"]
    keep = [a for a in anns if not (a["label"] == "car" and a["bbox"][0] < 300)]
    keep.append({"label": "person", "bbox": [10, 10, 50, 90], "source": "human"})
    r = c.put(f"/api/projects/{pid}/images/{key}/annotations", json={"annotations": keep, "approve": True})
    assert r.status_code == 200 and r.json()["status"] == "verified"
    counts = c.get(f"/api/projects/{pid}").json()["counts"]
    assert counts["verified"] == 1 and counts["total"] == 3
    assert c.put(f"/api/projects/{pid}/images/{key}/annotations",
                 json={"annotations": [{"label": "tank", "bbox": [0, 0, 5, 5]}]}).status_code == 400

    # rerun everything: the verified image is protected unless force
    j = c.post(f"/api/projects/{pid}/jobs", json={"scope": "all"}).json()
    assert j["total"] == 2
    _wait(c, pid)
    assert c.get(f"/api/projects/{pid}/images/{key}").json()["status"] == "verified"

    # config round trip + label edit
    y = c.get(f"/api/projects/{pid}/config").json()["yaml"]
    assert "car" in y
    bad = c.put(f"/api/projects/{pid}/config", json={"yaml": "labels: []"})
    assert bad.status_code == 400
    r = c.put(f"/api/projects/{pid}/labels", json=LABELS + [{"name": "truck"}])
    assert [x["name"] for x in r.json()["labels"]] == ["car", "person", "truck"]

    # exports
    for fmt in ("coco", "yolo", "yolo_seg"):
        r = c.get(f"/api/projects/{pid}/export", params={"format": fmt})
        assert r.status_code == 200, r.text
        zf = zipfile.ZipFile(io.BytesIO(r.content))
        names = zf.namelist()
        assert "summary.json" in names
        assert sum(n.startswith("images/") for n in names) == 3
        if fmt == "coco":
            coco = json.loads(zf.read("annotations.json"))
            assert len(coco["images"]) == 3 and len(coco["annotations"]) == 18
            assert {c_["name"] for c_ in coco["categories"]} == {"car", "person", "truck"}
        else:
            assert "data.yaml" in names and sum(n.startswith("labels/") for n in names) == 3

    # trace (SAM-only has no VLM turns) and delete
    assert c.get(f"/api/projects/{pid}/images/{key}/trace").json() == {"trace": []}
    assert c.delete(f"/api/projects/{pid}").status_code == 200
    assert c.get("/api/projects").json() == []
    assert c.images_dir.exists()  # a folder project never deletes the user's images


def test_zip_upload_and_errors(client):
    c = client
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        ok, enc = cv2.imencode(".png", make_scene(5))
        zf.writestr("set/a/one.png", enc.tobytes())
        zf.writestr("__MACOSX/junk.png", b"x")
        zf.writestr("notes.txt", b"hello")
    r = c.post("/api/projects", data={"name": "zip", "labels": json.dumps(LABELS)},
               files={"images_zip": ("imgs.zip", buf.getvalue(), "application/zip")})
    assert r.status_code == 200, r.text
    pid = r.json()["id"]
    imgs = c.get(f"/api/projects/{pid}/images").json()
    assert [i["rel"] for i in imgs] == ["set/a/one.png"]
    assert c.post("/api/projects", data={"name": "x", "labels": "[]",
                                          "images_dir": str(c.images_dir)}).status_code == 400
    assert c.post("/api/projects", data={"name": "x", "labels": json.dumps(LABELS),
                                          "images_dir": "/no/such/dir"}).status_code == 400
    assert c.get("/api/projects/nope").status_code == 404


def test_video_upload(client, tmp_path):
    c = client
    vpath = tmp_path / "clip.avi"
    vw = cv2.VideoWriter(str(vpath), cv2.VideoWriter_fourcc(*"MJPG"), 10, (320, 240))
    for i in range(20):
        frame = make_scene(i)[:240, :320]
        vw.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    vw.release()
    r = c.post("/api/projects", data={"name": "vid", "labels": json.dumps(LABELS), "fps": "2"},
               files={"video": ("clip.avi", vpath.read_bytes(), "video/x-msvideo")})
    assert r.status_code == 200, r.text
    assert r.json()["counts"]["total"] == 4  # 20 frames at 10 fps sampled at 2 fps
