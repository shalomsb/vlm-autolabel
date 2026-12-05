#!/bin/bash
# Build the SAM3 TensorRT engines at 1008x1008 (FP16) into the model repo.
# Same recipe as tagger-v2 / sam3-deepstream-app: usls ONNX export, then trtexec.
#   sam3_prompt_text_encoder/1/model.plan   (resolution independent)
#   sam3_1008_vision_encoder/1/model.plan   (1008x1008)
#   sam3_1008_decoder/1/model.plan          (FPN 288/144/72, 1-20 box exemplars)
# Skipped when the three engines exist. Needs HUGGINGFACE_TOKEN (facebook/sam3 is gated).
set -euo pipefail

export PATH="/usr/src/tensorrt/bin:/opt/tritonserver/bin:$PATH"

REPO="${MODEL_REPO:-/triton/model_repo}"
SIZE=1008
TEXT_ENGINE="$REPO/sam3_prompt_text_encoder/1/model.plan"
VISION_ENGINE="$REPO/sam3_1008_vision_encoder/1/model.plan"
DECODER_ENGINE="$REPO/sam3_1008_decoder/1/model.plan"
TRT_FLAGS="${SAM3_TRT_FLAGS:---fp16}"

if [[ -f "$TEXT_ENGINE" && -f "$VISION_ENGINE" && -f "$DECODER_ENGINE" ]]; then
    echo "[sam3] engines present, skipping build"
    exit 0
fi

if [[ -z "${HUGGINGFACE_TOKEN:-}" ]]; then
    echo "[sam3] ERROR: HUGGINGFACE_TOKEN is not set (facebook/sam3 is a gated repo)."
    echo "[sam3] Request access at https://huggingface.co/facebook/sam3 and put HUGGINGFACE_TOKEN=hf_xxx in .env"
    exit 1
fi

WORK="${BUILD_CACHE:-/opt/cache}/sam3"
mkdir -p "$WORK"
echo "[sam3] building engines at ${SIZE}x${SIZE} (20-35 min on an RTX 50xx)..."

if [[ ! -d "$WORK/sam3_model" ]]; then
    python3 - <<EOF
from huggingface_hub import snapshot_download
snapshot_download("facebook/sam3", local_dir="$WORK/sam3_model", token="$HUGGINGFACE_TOKEN")
EOF
fi

if [[ ! -f "$WORK/onnx-$SIZE/decoder.onnx" ]]; then
    rm -rf "$WORK/usls"
    git clone --depth 1 https://github.com/jamjamjon/usls.git "$WORK/usls"
    # usls pins onnxruntime-gpu, which clashes with the Triton image; let uv use what is there.
    sed -i '/"onnxruntime-gpu"/d' "$WORK/usls/scripts/sam3-image/pyproject.toml"
    rm -f "$WORK/usls/scripts/sam3-image/uv.lock"
    if ! command -v uv >/dev/null 2>&1; then
        curl -LsSf https://astral.sh/uv/install.sh | sh
        export PATH="$HOME/.local/bin:$PATH"
    fi
    cd "$WORK/usls/scripts/sam3-image/"
    uv sync
    echo "[sam3] exporting ONNX at ${SIZE}x${SIZE}..."
    uv run export_v2.py --all --model-path "$WORK/sam3_model/" --image-height $SIZE --image-width $SIZE
    rm -rf "$WORK/onnx-$SIZE"
    mv onnx-models-v2 "$WORK/onnx-$SIZE"
    cd /
    rm -rf "$WORK/usls"
fi

cd "$WORK/onnx-$SIZE"
mkdir -p "$(dirname "$TEXT_ENGINE")" "$(dirname "$VISION_ENGINE")" "$(dirname "$DECODER_ENGINE")"

if [[ ! -f "$TEXT_ENGINE" ]]; then
    echo "[sam3] text encoder engine..."
    trtexec $TRT_FLAGS --onnx=text-encoder.onnx --tacticSources=+CUDNN \
        --minShapes=input_ids:1x32,attention_mask:1x32 \
        --optShapes=input_ids:1x32,attention_mask:1x32 \
        --maxShapes=input_ids:1x32,attention_mask:1x32 \
        --saveEngine="$TEXT_ENGINE"
fi

if [[ ! -f "$VISION_ENGINE" ]]; then
    echo "[sam3] vision encoder engine..."
    trtexec $TRT_FLAGS --onnx=vision-encoder.onnx --tacticSources=+CUDNN \
        --minShapes=images:1x3x${SIZE}x${SIZE} \
        --optShapes=images:1x3x${SIZE}x${SIZE} \
        --maxShapes=images:1x3x${SIZE}x${SIZE} \
        --saveEngine="$VISION_ENGINE"
fi

if [[ ! -f "$DECODER_ENGINE" ]]; then
    echo "[sam3] decoder engine..."
    F="fpn_feat_0:1x256x288x288,fpn_feat_1:1x256x144x144,fpn_feat_2:1x256x72x72,fpn_pos_2:1x256x72x72,text_features:1x32x256,text_mask:1x32"
    trtexec $TRT_FLAGS --onnx=decoder.onnx --tacticSources=+CUDNN \
        --minShapes=$F,input_boxes:1x1x4,input_boxes_labels:1x1 \
        --optShapes=$F,input_boxes:1x8x4,input_boxes_labels:1x8 \
        --maxShapes=$F,input_boxes:1x20x4,input_boxes_labels:1x20 \
        --saveEngine="$DECODER_ENGINE"
fi

if [[ "${KEEP_BUILD_CACHE:-0}" != "1" ]]; then
    rm -rf "$WORK"
fi
echo "[sam3] done"
