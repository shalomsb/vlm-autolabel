"""Runs triton/sam3_autolabel_bls/1/model.py against a fake Triton python backend.

It checks the BLS wiring (tensor names, shapes, batch dims, box prompt
conversion, text cache, score math and output layout) without a GPU or Triton.
"""
import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from torch.utils.dlpack import to_dlpack  # noqa: E402

BLS_DIR = Path(__file__).resolve().parents[1] / "triton" / "model_repo" / "sam3_autolabel_bls"
MODEL_PY = BLS_DIR / "1" / "model.py"
GRID = 32


class FakeTensor:
    def __init__(self, name, data):
        self._name, self.data = name, data

    @staticmethod
    def from_dlpack(name, capsule):
        return FakeTensor(name, torch.from_dlpack(capsule))

    def name(self):
        return self._name

    def as_numpy(self):
        return self.data if isinstance(self.data, np.ndarray) else self.data.cpu().numpy()

    def to_dlpack(self):
        t = self.data if torch.is_tensor(self.data) else torch.from_numpy(np.ascontiguousarray(self.data))
        return to_dlpack(t)


class FakeResponse:
    def __init__(self, output_tensors=None, error=None):
        self.output_tensors, self.error_obj = output_tensors or [], error

    def has_error(self):
        return self.error_obj is not None

    def error(self):
        return self.error_obj


class FakeError:
    def __init__(self, msg):
        self.msg = msg

    def message(self):
        return self.msg


CALLS = {"vision": 0, "text": 0, "decoder": 0, "boxes_seen": []}


def fake_model(name, inputs):
    t = {i.name(): i.data for i in inputs}
    if name == "sam3_1008_vision_encoder":
        CALLS["vision"] += 1
        x = t["images"]
        assert tuple(x.shape) == (1, 3, 1008, 1008) and x.dtype == torch.float32
        assert x.min() >= -1.001 and x.max() <= 1.001
        return {k: torch.zeros(1, 4, 8, 8) for k in ("fpn_feat_0", "fpn_feat_1", "fpn_feat_2", "fpn_pos_2")}
    if name == "sam3_prompt_text_encoder":
        CALLS["text"] += 1
        ids = t["input_ids"]
        assert tuple(ids.shape) == (1, 32) and ids.dtype == torch.int64
        feat = torch.full((1, 32, 256), float(ids[0, 0]))
        return {"text_features": feat, "text_mask": torch.ones(1, 32, dtype=torch.bool)}
    if name == "sam3_1008_decoder":
        CALLS["decoder"] += 1
        for k in ("fpn_feat_0", "fpn_feat_1", "fpn_feat_2", "fpn_pos_2", "text_features", "text_mask",
                  "input_boxes", "input_boxes_labels"):
            assert k in t, k
        assert t["input_boxes"].dim() == 3 and t["input_boxes_labels"].dim() == 2
        CALLS["boxes_seen"].append((t["input_boxes"].clone(), t["input_boxes_labels"].clone()))
        token = float(t["text_features"][0, 0, 0])
        logits = torch.full((1, 200), -10.0)
        masks = torch.full((1, 200, GRID, GRID), -5.0)
        boxes = torch.zeros(1, 200, 4)
        if token == 1.0:  # the "car" prompt: two hits, one weak
            logits[0, 3], logits[0, 7] = 4.0, -1.0
            masks[0, 3, 4:10, 4:12] = 5.0
            boxes[0, 3] = torch.tensor([0.125, 0.125, 0.375, 0.3125])
        return {"pred_masks": masks, "pred_boxes": boxes, "pred_logits": logits,
                "presence_logits": torch.full((1, 1), 3.0)}
    raise AssertionError(name)


class FakeRequest:
    def __init__(self, model_name, requested_output_names, inputs):
        self.model_name, self.outs, self.inputs = model_name, requested_output_names, inputs

    def exec(self):
        out = fake_model(self.model_name, self.inputs)
        return FakeResponse([FakeTensor(n, out[n]) for n in self.outs])


class FakeTokenizer:
    @staticmethod
    def from_file(path):
        return FakeTokenizer()

    def enable_padding(self, **kw):
        pass

    def enable_truncation(self, **kw):
        pass

    def encode(self, text):
        first = {"car": 1, "person": 2}.get(text, 3)
        return types.SimpleNamespace(ids=[first] + [49407] * 31, attention_mask=[1] + [0] * 31)


@pytest.fixture
def bls(monkeypatch):
    pb = types.ModuleType("triton_python_backend_utils")
    pb.Tensor = FakeTensor
    pb.InferenceRequest = FakeRequest
    pb.InferenceResponse = FakeResponse
    pb.TritonError = FakeError
    pb.TritonModelException = RuntimeError
    pb.Logger = types.SimpleNamespace(log_error=print, log_info=print, log_warn=print)
    pb.get_input_tensor_by_name = lambda req, n: req.get(n)
    pb.get_output_tensor_by_name = lambda resp, n: next(t for t in resp.output_tensors if t.name() == n)
    monkeypatch.setitem(sys.modules, "triton_python_backend_utils", pb)
    tok = types.ModuleType("tokenizers")
    tok.Tokenizer = FakeTokenizer
    monkeypatch.setitem(sys.modules, "tokenizers", tok)
    spec = importlib.util.spec_from_file_location("bls_model", MODEL_PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    m = mod.TritonPythonModel()
    params = {"DEVICE": {"string_value": "cpu"}, "TOKENIZER": {"string_value": "x"}}
    m.initialize({"model_config": json.dumps({"parameters": params})})
    for k in ("vision", "text", "decoder"):
        CALLS[k] = 0
    CALLS["boxes_seen"].clear()
    return m


def _req(image, prompts, thr=None, boxes=None, labels=None):
    r = {"image": FakeTensor("image", image),
         "prompts": FakeTensor("prompts", np.array([p.encode() for p in prompts], dtype=object))}
    if thr is not None:
        r["score_threshold"] = FakeTensor("score_threshold", np.array([thr], np.float32))
    if boxes is not None:
        r["box_prompts"] = FakeTensor("box_prompts", np.array(boxes, np.float32))
        r["box_prompt_labels"] = FakeTensor("box_prompt_labels", np.array(labels, np.int64))
    return r


def _outs(resp):
    assert not resp.has_error(), resp.error().message()
    return {t.name(): t.as_numpy() for t in resp.output_tensors}


def test_bls_multi_prompt(bls):
    img = np.random.default_rng(0).integers(0, 255, (480, 640, 3), dtype=np.uint8)
    out = _outs(bls.execute([_req(img, ["car", "person"], thr=0.3)])[0])
    assert CALLS == {"vision": 1, "text": 2, "decoder": 2, "boxes_seen": CALLS["boxes_seen"]}
    assert out["mask_logits"].dtype == np.float16 and out["mask_logits"].shape == (1, GRID, GRID)
    assert out["prompt_index"].tolist() == [0]
    expected = 1 / (1 + np.exp(-4.0)) * 1 / (1 + np.exp(-3.0))
    assert abs(out["scores"][0] - expected) < 1e-5
    np.testing.assert_allclose(out["boxes"][0], [0.125, 0.125, 0.375, 0.3125])
    b, lab = CALLS["boxes_seen"][0]  # no box prompts: padding row with label -10
    assert tuple(b.shape) == (1, 1, 4) and lab.tolist() == [[-10]]

    # lower threshold keeps the weak hit too; text features come from the cache
    out = _outs(bls.execute([_req(img, ["car"], thr=0.2)])[0])
    assert out["prompt_index"].tolist() == [0, 0] and CALLS["text"] == 2


def test_bls_placeholder_and_box_prompts(bls):
    img = np.zeros((100, 200, 3), np.uint8)
    out = _outs(bls.execute([_req(img, ["person"], boxes=[[20, 10, 60, 50]], labels=[1])])[0])
    assert out["prompt_index"].tolist() == [-1] and out["scores"].tolist() == [0.0]
    b, lab = CALLS["boxes_seen"][-1]
    # xyxy px [20,10,60,50] on 200x100 -> cxcywh normalized
    np.testing.assert_allclose(b[0, 0].numpy(), [0.2, 0.3, 0.2, 0.4], atol=1e-6)
    assert lab.tolist() == [[1]]


def test_bls_client_roundtrip(bls):
    """Feed the BLS outputs through the same conversion the client uses."""
    from autolabel.backends.base import raw_to_detections
    img = np.zeros((480, 640, 3), np.uint8)
    out = _outs(bls.execute([_req(img, ["car", "person"], thr=0.3)])[0])
    dets = raw_to_detections(out["mask_logits"].astype(np.float32), out["boxes"], out["scores"],
                             out["prompt_index"], ["car", "person"], 640, 480, 0.3)
    assert len(dets[0]) == 1 and dets[1] == []
    d = dets[0][0]
    # mask cells x 4..11, y 4..9 of a 32 grid over 640x480 -> x 80..240, y 60..150
    assert abs(d.box[0] - 80) <= 10 and abs(d.box[2] - 240) <= 10
    assert abs(d.box[1] - 60) <= 8 and abs(d.box[3] - 150) <= 8


def test_shipped_tokenizer_matches_the_text_encoder_contract():
    tokenizers = pytest.importorskip("tokenizers")
    tok = tokenizers.Tokenizer.from_file(str(BLS_DIR / "1" / "tokenizer.json"))
    tok.enable_padding(length=32, pad_id=49407)
    tok.enable_truncation(max_length=32)
    enc = tok.encode("white pickup truck")
    assert len(enc.ids) == 32 and len(enc.attention_mask) == 32
    assert sum(enc.attention_mask) >= 4 and enc.ids[-1] == 49407
    cfg = (BLS_DIR / "config.pbtxt").read_text()
    assert "/triton/model_repo/sam3_autolabel_bls/1/tokenizer.json" in cfg
