#!/bin/bash
# Triton entrypoint (same pattern as tagger-v2/sam3_triton):
#  1. refresh configs + python code from the baked-in skeleton (keeps built .plan files)
#  2. build missing TensorRT engines (SAM2.1 always; SAM3 needs HUGGINGFACE_TOKEN)
#  3. start tritonserver; a model whose engine is missing is skipped, the rest still serve
set -e

REPO="${MODEL_REPO:-/triton/model_repo}"
SKELETON=/opt/model_repo_skeleton
mkdir -p "$REPO"

for d in "$SKELETON"/*/; do
    name=$(basename "$d")
    mkdir -p "$REPO/$name/1"
    cp "$d/config.pbtxt" "$REPO/$name/config.pbtxt"
    if [[ -d "$d/1" ]]; then
        find "$d/1" -maxdepth 1 -type f ! -name '.gitkeep' ! -name '*.plan' -exec cp {} "$REPO/$name/1/" \;
    fi
done

if [[ "${SKIP_BUILD:-0}" != "1" ]]; then
    /opt/scripts/setup_sam2.sh || echo "[entrypoint] WARNING: SAM2.1 build failed, see the log above"
    if [[ -n "${HUGGINGFACE_TOKEN:-}" || -f "$REPO/sam3_1008_decoder/1/model.plan" ]]; then
        /opt/scripts/setup_sam3.sh || echo "[entrypoint] WARNING: SAM3 build failed, see the log above"
    else
        echo "[entrypoint] HUGGINGFACE_TOKEN not set and no SAM3 engines: SAM3 models will not load"
    fi
fi

if [[ "${BUILD_ONLY:-0}" == "1" ]]; then
    echo "[entrypoint] BUILD_ONLY=1, not starting the server"
    exit 0
fi

echo "[entrypoint] starting tritonserver..."
exec tritonserver \
    --model-repository="$REPO" \
    --grpc-port=8001 \
    --http-port=8000 \
    --metrics-port=8002 \
    --exit-on-error=false \
    --log-verbose=0
