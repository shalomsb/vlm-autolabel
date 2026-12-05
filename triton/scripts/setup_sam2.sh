#!/bin/bash
# Build the SAM2.1 image-predictor TensorRT engines into the model repo.
#   sam2_image_encoder/1/model.plan   Hiera (SAM2_MODEL: large by default)
#   sam2_mask_decoder/1/model.plan    prompt encoder + mask decoder, 1-8 points
# Uses NVIDIA's exporter (deepstream_tools/sam2-onnx-tensorrt), like tagger-v2's tracker,
# with the same repeat_interleave -> tile patch. No token needed.
# Rebuilt automatically when SAM2_MODEL changes.
set -euo pipefail

export PATH="/usr/src/tensorrt/bin:/opt/tritonserver/bin:$PATH"

REPO="${MODEL_REPO:-/triton/model_repo}"
MODEL="${SAM2_MODEL:-large}"            # tiny | small | base_plus | large
TRT_FLAGS="${SAM2_TRT_FLAGS:---fp16}"
ENC="$REPO/sam2_image_encoder/1/model.plan"
DEC="$REPO/sam2_mask_decoder/1/model.plan"
MARKER="$REPO/sam2_image_encoder/1/.sam2_model"

case "$MODEL" in tiny|small|base_plus|large) ;; *) echo "[sam2] bad SAM2_MODEL=$MODEL"; exit 1 ;; esac

if [[ -f "$ENC" && -f "$DEC" && "$(cat "$MARKER" 2>/dev/null)" == "$MODEL" ]]; then
    echo "[sam2] $MODEL engines present, skipping build"
    exit 0
fi
rm -f "$ENC" "$DEC"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CACHE="${BUILD_CACHE:-/opt/cache}"
TOOLS="$CACHE/deepstream_tools"
SAM2_DIR="$TOOLS/sam2-onnx-tensorrt"
ONNX="$CACHE/sam2_onnx_$MODEL"
mkdir -p "$CACHE" "$ONNX" "$(dirname "$ENC")" "$(dirname "$DEC")"

echo "[sam2] building SAM2.1 $MODEL engines..."
if [[ ! -d "$SAM2_DIR" ]]; then
    git clone --depth 1 --filter=blob:none --sparse https://github.com/NVIDIA-AI-IOT/deepstream_tools.git "$TOOLS"
    git -C "$TOOLS" sparse-checkout set sam2-onnx-tensorrt
fi

# TensorRT-friendly decoder (same patch as tagger-v2/sam2_tracker/scripts/setup_models.sh)
MASK_DEC="$SAM2_DIR/sam2/modeling/sam/mask_decoder.py"
sed -i \
    -e 's/src = torch.repeat_interleave(image_embeddings, tokens.shape\[0\], dim=0)/src = torch.tile(image_embeddings, (tokens.shape[0], 1, 1, 1))/g' \
    -e 's/pos_src = torch.repeat_interleave(image_pe, tokens.shape\[0\], dim=0)/pos_src = torch.tile(image_pe, (tokens.shape[0], 1, 1, 1))/g' \
    "$MASK_DEC"

CKPT="$CACHE/sam2.1_hiera_${MODEL}.pt"
if [[ ! -f "$CKPT" ]]; then
    wget -q --show-progress -O "$CKPT.part" \
        "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_${MODEL}.pt"
    mv "$CKPT.part" "$CKPT"
fi

# Two processes: the large encoder export alone peaks at several GB of RAM.
if [[ ! -f "$ONNX/image_encoder.onnx" ]]; then
    python3 "$SCRIPT_DIR/export_sam2_image.py" --sam2-dir "$SAM2_DIR" --model "$MODEL" --ckpt "$CKPT" \
        --out "$ONNX" --parts encoder
fi
if [[ ! -f "$ONNX/mask_decoder.onnx" ]]; then
    python3 "$SCRIPT_DIR/export_sam2_image.py" --sam2-dir "$SAM2_DIR" --model "$MODEL" --ckpt "$CKPT" \
        --out "$ONNX" --parts decoder
fi

echo "[sam2] image encoder engine..."
trtexec $TRT_FLAGS --onnx="$ONNX/image_encoder.onnx" --saveEngine="$ENC"

echo "[sam2] mask decoder engine..."
trtexec $TRT_FLAGS --onnx="$ONNX/mask_decoder.onnx" --saveEngine="$DEC" \
    --minShapes=point_coords:1x1x2,point_labels:1x1,image_embed:1x256x64x64 \
    --optShapes=point_coords:1x2x2,point_labels:1x2,image_embed:1x256x64x64 \
    --maxShapes=point_coords:1x8x2,point_labels:1x8,image_embed:1x256x64x64

echo "$MODEL" > "$MARKER"
if [[ "${KEEP_BUILD_CACHE:-0}" != "1" ]]; then
    rm -rf "$ONNX"
fi
echo "[sam2] done"
