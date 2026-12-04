import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from autolabel.geometry import px_to_norm1000  # noqa: E402
from autolabel.vlm import Reply, ToolCall  # noqa: E402

W, H = 1920, 1080
RED, BLUE, GREEN = (220, 30, 30), (30, 30, 220), (30, 160, 30)
# ground truth (x1, y1, x2, y2) inclusive pixel corners as drawn
CARS = [(200, 300, 380, 390), (800, 500, 1000, 600), (1400, 250, 1560, 330), (1700, 900, 1704, 901)]
PERSONS = [((500, 700), 40), ((1200, 200), 35)]
DISTRACTOR = (600, 150, 750, 230)


def make_scene(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.clip(100 + rng.integers(-8, 9, size=(H, W, 3)), 0, 255).astype(np.uint8)
    for x1, y1, x2, y2 in CARS:
        cv2.rectangle(img, (x1, y1), (x2, y2), RED, -1)
    for (cx, cy), r in PERSONS:
        cv2.circle(img, (cx, cy), r, BLUE, -1)
    x1, y1, x2, y2 = DISTRACTOR
    cv2.rectangle(img, (x1, y1), (x2, y2), GREEN, -1)
    return img


def gt_boxes():
    """Tight exclusive boxes [x1, y1, x2+1, y2+1] per class."""
    cars = [[x1, y1, x2 + 1, y2 + 1] for x1, y1, x2, y2 in CARS]
    persons = [[cx - r, cy - r, cx + r + 1, cy + r + 1] for (cx, cy), r in PERSONS]
    return {"car": cars, "person": persons}


@pytest.fixture
def scene_dir(tmp_path):
    d = tmp_path / "images" / "sub"
    d.mkdir(parents=True)
    for i in range(2):
        cv2.imwrite(str(d / f"frame_{i}.png"), cv2.cvtColor(make_scene(i), cv2.COLOR_RGB2BGR))
    return tmp_path / "images"


ROW = re.compile(r"#(\d+) \[(\w+)[^\]]*\] sam='([^']*)' score=([\d.]+) box=\[([\d, ]+)\]")


def _texts(messages):
    out = []
    for m in messages:
        c = m.get("content")
        if isinstance(c, str):
            out.append((m["role"], c))
        elif isinstance(c, list):
            out.append((m["role"], "\n".join(p.get("text", "") for p in c if p.get("type") == "text")))
    return out


class ScriptedVLM:
    """A deterministic 'VLM' that follows the workflow using the text the agent sends.

    It stands in for the judgment a real VLM makes from the images: here a
    candidate is a car/person when its SAM phrase says so and its score is high.
    """

    def __init__(self, text_mode: bool = False):
        self.text_mode = text_mode
        self.turns = 0
        self.seen_tools = None

    def _reply(self, calls):
        self.turns += 1
        if self.text_mode:  # model writes hermes-style tags instead of native tool calls
            import json
            body = "\n".join(f"<tool_call>{json.dumps({'name': n, 'arguments': a})}</tool_call>" for n, a in calls)
            return Reply(body, [])
        import json
        return Reply("", [ToolCall(f"c{self.turns}_{i}", n, json.dumps(a)) for i, (n, a) in enumerate(calls)])

    @staticmethod
    def _judge(rows):
        acc = {"car": [], "person": []}
        rej = []
        for cid, status, phr, score, _ in rows:
            if status != "pending":
                continue
            cid, score = int(cid), float(score)
            if "person" in phr and score >= 0.5:
                acc["person"].append(cid)
            elif "car" in phr and score >= 0.5:
                acc["car"].append(cid)
            else:
                rej.append(cid)
        return acc, rej

    def chat(self, messages, tools):
        self.seen_tools = {t["function"]["name"] for t in tools}
        texts = _texts(messages)
        step = sum(1 for m in messages if m["role"] == "assistant")  # turn index within this image
        if step == 0:
            rows = ROW.findall(texts[1][1])
            acc, rej = self._judge(rows)
            calls = []
            for lab, ids in acc.items():
                if ids:
                    calls.append(("accept", {"ids": ids, "label": lab}))
            if rej:
                calls.append(("reject", {"ids": rej, "reason": "not a target class"}))
            calls.append(("segment", {"phrase": "car", "tiles": 3}))
            calls.append(("zoom", {"region": [850, 800, 900, 870]}))
            return self._reply(calls)
        if step == 1:
            new_rows = []
            for role, t in texts:
                if "New candidates:" in t:
                    new_rows += ROW.findall(t.split("New candidates:")[1])
            acc, rej = self._judge(new_rows)
            calls = [("accept", {"ids": acc["car"], "label": "car"})] if acc["car"] else []
            if rej:
                calls.append(("reject", {"ids": rej}))
            # a box drawn by the 'VLM' around the first person: must match an existing candidate
            (cx, cy), r = PERSONS[0]
            box = px_to_norm1000([cx - r - 6, cy - r - 4, cx + r + 5, cy + r + 7], (0, 0, W, H))
            calls.append(("segment_at", {"box": box, "phrase": "person"}))
            calls.append(("inspect", {"ids": "#1, #2"}))
            calls.append(("finish", {"needs_review": False, "notes": "scripted"}))
            return self._reply(calls)
        return self._reply([("finish", {})])
