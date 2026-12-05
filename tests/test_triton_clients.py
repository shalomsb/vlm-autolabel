"""Client <-> server contract tests with a fake tritonclient.grpc.

* SAM3: the real client talks to the real BLS model.py (through the fake
  python backend from test_triton_bls).
* SAM2.1: the real client talks to a fake encoder/decoder that checks names,
  shapes and that the box arrives in the right place of the 1024 crop.
"""
import types

import numpy as np
import pytest

pytest.importorskip("torch")
from test_triton_bls import FakeTensor, bls  # noqa: E402,F401  (fixture re-export)

from autolabel.config import Sam2Config, Sam3Config  # noqa: E402

DT = {"UINT8": np.uint8, "BYTES": object, "FP32": np.float32, "INT64": np.int64, "INT32": np.int32,
      "FP16": np.float16}


class FInput:
    def __init__(self, name, shape, dtype):
        self._name, self.shape, self.dtype = name, list(shape), dtype

    def set_data_from_numpy(self, arr):
        assert list(arr.shape) == self.shape, (self._name, arr.shape, self.shape)
        assert arr.dtype == DT[self.dtype], (self._name, arr.dtype, self.dtype)
        self.arr = arr

    def name(self):
        return self._name


class FResult:
    def __init__(self, d):
        self.d = d

    def as_numpy(self, n):
        return self.d[n]


def fake_grpc(handler):
    class Client:
        def __init__(self, url):
            pass

        def infer(self, model_name, inputs, outputs=None, client_timeout=None):
            got = handler(model_name, {i.name(): i.arr for i in inputs})
            return FResult({o.name: got[o.name] for o in outputs})

        def is_server_live(self):
            return True

        def is_model_ready(self, name):
            return True

    mod = types.SimpleNamespace(InferInput=FInput, InferenceServerClient=Client,
                                InferRequestedOutput=lambda n: types.SimpleNamespace(name=n))
    return lambda: mod


def test_sam3_bls_client_against_bls_model(bls, monkeypatch):  # noqa: F811
    import autolabel.backends.sam3_triton as st

    def handler(model, arrays):
        assert model == "sam3_autolabel_bls"
        req = {k: FakeTensor(k, v) for k, v in arrays.items()}
        resp = bls.execute([req])[0]
        assert not resp.has_error(), resp.error().message()
        return {t.name(): t.as_numpy() for t in resp.output_tensors}

    monkeypatch.setattr(st, "_grpc", fake_grpc(handler))
    client = st.Sam3TritonBLS(Sam3Config(supports_box_prompts=True))
    img = np.zeros((480, 640, 3), np.uint8)
    res = client.segment(img, ["car", "person"], boxes=[[10, 10, 50, 50]], box_labels=[1])
    assert len(res) == 2 and len(res[0]) == 1 and res[1] == []
    assert res[0][0].phrase == "car" and res[0][0].mask is not None
    assert client.health() == "ok"


def test_sam2_client_maps_box_into_crop(monkeypatch):
    """Tensor names/shapes = the NVIDIA export that triton/scripts/setup_sam2.sh builds."""
    import autolabel.backends.sam2_triton as s2
    cfg = Sam2Config(enabled=True)
    seen = {}

    def handler(model, a):
        if model == cfg.encoder_model:
            x = a["image"]
            assert set(a) == {"image"}
            assert x.shape == (1, 3, 1024, 1024) and x.dtype == np.float32
            seen["enc"] = seen.get("enc", 0) + 1
            return {"high_res_feat0": np.zeros((1, 32, 256, 256), np.float32),
                    "high_res_feat1": np.zeros((1, 64, 128, 128), np.float32),
                    "vision_feats": np.zeros((1, 256, 64, 64), np.float32)}
        assert model == cfg.decoder_model
        assert set(a) == {"point_coords", "point_labels", "image_embed", "high_res_feats_0", "high_res_feats_1"}
        assert a["image_embed"].shape == (1, 256, 64, 64) and a["high_res_feats_0"].shape == (1, 32, 256, 256)
        pc, pl = a["point_coords"][0], a["point_labels"][0]
        assert pl.tolist()[-2:] == [2.0, 3.0]
        x1, y1 = pc[-2]
        x2, y2 = pc[-1]
        seen["coords"] = pc[-2:].copy()
        masks = np.full((1, 1, 256, 256), -5.0, np.float32)
        # object = the box shrunk by 10% (in 1024 space -> 256 grid)
        g = lambda v: int(round(v / 4))  # noqa: E731
        dx, dy = (x2 - x1) * 0.1, (y2 - y1) * 0.1
        masks[0, 0, g(y1 + dy):g(y2 - dy), g(x1 + dx):g(x2 - dx)] = 5.0
        return {"pred_mask": masks, "iou": np.array([[0.9]], np.float32)}

    monkeypatch.setattr(s2, "_grpc", fake_grpc(handler))
    client = s2.Sam2Triton(cfg)
    img = np.zeros((1080, 1920, 3), np.uint8)
    box = np.array([1000.0, 500.0, 1100.0, 560.0])
    det = client.predict(img, box=box)
    # the crop is the box grown by 30% per side; inside the crop the box sits at 30/160 .. 130/160
    np.testing.assert_allclose(seen["coords"][0], [1024 * 30 / 160, 1024 * 18 / 96], atol=1.0)
    w, h = box[2] - box[0], box[3] - box[1]
    expect = [box[0] + 0.1 * w, box[1] + 0.1 * h, box[2] - 0.1 * w, box[3] - 0.1 * h]
    np.testing.assert_allclose(det.box, expect, atol=3.0)
    assert det.score == pytest.approx(0.9)
    client.predict(img, box=box)  # same crop again -> encoder cache hit
    assert seen["enc"] == 1


def test_sam3_ensemble_client(monkeypatch):
    import autolabel.backends.sam3_triton as st
    prompts = []

    def handler(model, a):
        assert model == "sam3_1008_ensemble"
        x = a["original_image"]
        assert x.shape == (1, 720, 1280, 3) and x.dtype == np.uint8
        masks = np.full((1, 1, 288, 288), -5.0, np.float32)
        masks[0, 0, 144:216, 72:144] = 5.0  # x 0.25-0.5, y 0.5-0.75 of the frame
        return {"masks": masks, "boxes": np.array([[[0.25, 0.5, 0.5, 0.75]]], np.float32),
                "scores": np.array([[0.8]], np.float32)}

    monkeypatch.setattr(st, "_grpc", fake_grpc(handler))
    monkeypatch.setattr(st.Sam3TritonEnsemble, "_set_prompt", lambda self, p: prompts.append(p))
    from autolabel.backends import make_sam3
    client = make_sam3(Sam3Config(backend="ensemble"))
    assert client.cfg.model_name == "sam3_1008_ensemble"
    res = client.segment(np.zeros((1080, 1920, 3), np.uint8), ["car", "truck"])
    assert prompts == ["car", "truck"] and len(res[0]) == 1
    np.testing.assert_allclose(res[0][0].box, [480, 540, 960, 810], atol=4)
