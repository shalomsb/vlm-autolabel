"""Configuration (YAML) for the auto-labeler."""
from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator


class LabelSpec(BaseModel):
    """One class the user wants labeled."""

    name: str
    description: str = ""
    # Short English noun phrases sent to SAM3. A rare class often works best
    # with a common parent concept ("truck") that the VLM then verifies.
    sam_prompts: list[str] = Field(default_factory=list)
    # Optional per-label SAM3 score threshold (overrides sam3.score_threshold).
    min_score: float | None = None

    @model_validator(mode="after")
    def _default_prompts(self):
        if not self.sam_prompts:
            self.sam_prompts = [self.name.replace("_", " ")]
        return self


class VLMConfig(BaseModel):
    """Any OpenAI-compatible chat endpoint with tool calling (vLLM, SGLang, llama.cpp, Ollama...)."""

    # "none" = SAM-only mode: SAM3 prepass hits are kept by score, no VLM verification
    backend: Literal["openai", "none"] = "openai"
    base_url: str = "http://localhost:8000/v1"
    model: str = "Qwen/Qwen3-VL-8B-Instruct"
    api_key: str = "EMPTY"
    temperature: float = 0.2
    max_tokens: int = 2048
    timeout_s: float = 300
    max_image_side: int = 1280          # long side of every image sent to the VLM
    jpeg_quality: int = 90
    box_order: Literal["xyxy", "yxyx"] = "xyxy"  # Gemma-style models may answer y-first
    tool_choice: str = "auto"
    parallel_tool_calls: bool = True
    # Send tool results back as a user message instead of role "tool" messages
    # (for chat templates that reject the tool role).
    tool_results_as_user: bool = False
    # Passed verbatim to the server, e.g. {"chat_template_kwargs": {"enable_thinking": false}}
    extra_body: dict = Field(default_factory=dict)


class Sam3Config(BaseModel):
    backend: Literal["bls", "ensemble", "mock"] = "bls"
    url: str = "localhost:8001"          # Triton gRPC
    model_name: str = "sam3_autolabel_bls"
    score_threshold: float = 0.3
    mask_threshold: float = 0.0          # on logits; 0.0 == probability 0.5
    timeout_s: float = 60
    # bls backend: decoder accepts box exemplars (see triton/README).
    supports_box_prompts: bool = False
    # ensemble backend (your existing sam3_1008_ensemble + Flask prompt listener)
    flask_url: str = "http://localhost:3004"
    ensemble_input_hw: tuple[int, int] | None = (720, 1280)


class Sam2Config(BaseModel):
    """SAM2.1 image predictor on Triton (encoder + prompt decoder as two models).

    Defaults match the engines that triton/ builds with NVIDIA's exporter
    (deepstream_tools/sam2-onnx-tensorrt, the one tagger-v2 uses).
    """

    enabled: bool = False
    backend: Literal["triton", "mock"] = "triton"
    url: str = "localhost:8001"
    encoder_model: str = "sam2_image_encoder"
    decoder_model: str = "sam2_mask_decoder"
    input_size: int = 1024
    encoder_input: str = "image"
    # encoder outputs to request, and the decoder inputs they feed (same order)
    encoder_outputs: list[str] = Field(default_factory=lambda: ["high_res_feat0", "high_res_feat1", "vision_feats"])
    decoder_feature_inputs: list[str] = Field(default_factory=lambda: ["high_res_feats_0", "high_res_feats_1", "image_embed"])
    decoder_point_coords: str = "point_coords"
    decoder_point_labels: str = "point_labels"
    # Other exports (samexporter / sam2-onnx) also take a mask prompt and the original size:
    # set these to "mask_input", "has_mask_input", "orig_im_size" and the outputs to "masks", "iou_predictions".
    decoder_mask_input: str | None = None
    decoder_has_mask_input: str | None = None
    decoder_orig_im_size: str | None = None
    decoder_masks_output: str = "pred_mask"
    decoder_iou_output: str = "iou"
    pixel_mean: list[float] = Field(default_factory=lambda: [0.485, 0.456, 0.406])
    pixel_std: list[float] = Field(default_factory=lambda: [0.229, 0.224, 0.225])
    crop_margin: float = 0.3             # context around the box, per side, relative to box size
    min_crop_px: int = 64
    mask_threshold: float = 0.0
    timeout_s: float = 60
    # Post-step: tighten accepted annotations with SAM2.1 when finishing an image
    auto_tighten: Literal["off", "all", "small"] = "all"
    small_max_side_px: int = 128         # used when auto_tighten == "small"
    # Keep a SAM2.1 result only if it agrees with the original box: most of its mask lies
    # inside the (slightly grown) original box and its box area is within these ratios.
    min_inside: float = 0.9
    min_area_ratio: float = 0.2
    max_area_ratio: float = 1.3


class AgentConfig(BaseModel):
    prepass: bool = True                 # run SAM3 for every label before the VLM starts
    prepass_tiles: int = 1               # >1 also runs an n x n tiled pass (small objects)
    tile_overlap: float = 0.2
    max_turns: int = 16
    max_candidates_listed: int = 60      # rows of the candidate table in the first message
    keep_last_images: int = 4            # older tool images are dropped from context
    dedup_iou: float = 0.7               # mask IoU above which two detections are the same object
    auto_accept_score: float | None = None   # e.g. 0.85: high-score prepass hits start accepted
    inspect_max: int = 16
    crop_margin: float = 0.4             # context around objects in inspect grids
    min_crop_px: int = 48
    grid_cell_px: int = 256
    segment_at_margin: float = 1.0       # SAM3 fallback: crop = box grown by this ratio per side
    flag_vlm_boxes: bool = True          # add_box annotations send the image to review
    pending_at_finish: Literal["review", "reject"] = "review"
    max_nudges: int = 2


class OutputConfig(BaseModel):
    formats: list[Literal["coco", "yolo", "yolo_seg"]] = Field(default_factory=lambda: ["coco", "yolo"])
    save_viz: bool = True
    save_traces: bool = True
    polygon_tolerance: float = 1.0
    yolo_images: Literal["symlink", "copy", "none"] = "symlink"
    exclude_review: bool = False


class Config(BaseModel):
    labels: list[LabelSpec]
    instructions: str = ""               # free-text labeling guidelines shown to the VLM
    vlm: VLMConfig = Field(default_factory=VLMConfig)
    sam3: Sam3Config = Field(default_factory=Sam3Config)
    sam2: Sam2Config = Field(default_factory=Sam2Config)
    agent: AgentConfig = Field(default_factory=AgentConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)

    @field_validator("labels")
    @classmethod
    def _unique(cls, v):
        names = [label.name for label in v]
        if len(set(names)) != len(names):
            raise ValueError(f"label names must be unique: {names}")
        if not v:
            raise ValueError("at least one label is required")
        return v

    @property
    def label_names(self) -> list[str]:
        return [label.name for label in self.labels]

    def label(self, name: str) -> LabelSpec | None:
        for spec in self.labels:
            if spec.name == name:
                return spec
        return None


def labels_from_string(text: str) -> list[LabelSpec]:
    """'car, truck:pickup or lorry, person' -> LabelSpec list (name[:description])."""
    out = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        name, _, desc = part.partition(":")
        out.append(LabelSpec(name=name.strip(), description=desc.strip()))
    return out


def load_config(path: str | Path | None, labels: str | None = None, overrides: dict | None = None) -> Config:
    data: dict = {}
    if path:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if labels:
        data["labels"] = [spec.model_dump() for spec in labels_from_string(labels)]
    for dotted, value in (overrides or {}).items():
        node = data
        keys = dotted.split(".")
        for key in keys[:-1]:
            node = node.setdefault(key, {})
        node[keys[-1]] = value
    return Config.model_validate(data)
