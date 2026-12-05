# Triton with every model vlm-autolabel uses:
#   SAM3 1008 (TensorRT FP16) + sam3_autolabel_bls,  SAM2.1 image predictor (TensorRT FP16, large by default).
# Engines are GPU-specific, so they are built on first start into the mounted model repo
# (./models on the host) and reused after that. x86 + RTX/datacenter GPUs; on Jetson use
# the JetPack Triton image and the same scripts.
ARG TRITON_IMAGE=nvcr.io/nvidia/tritonserver:26.04-py3
FROM ${TRITON_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        git curl wget ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# torch: the BLS python model at runtime + the SAM2 ONNX export (NVIDIA's exporter wants torch <= 2.8.1)
RUN pip install --no-cache-dir \
        --extra-index-url https://download.pytorch.org/whl/cu128 \
        "torch==2.8.0" "torchvision==0.23.0" \
        "tokenizers>=0.20" "huggingface_hub>=0.24" \
        "onnx>=1.16" "hydra-core>=1.3.2" "iopath>=0.1.10" pillow tqdm

COPY model_repo /opt/model_repo_skeleton
COPY scripts /opt/scripts
RUN chmod +x /opt/scripts/*.sh && mkdir -p /triton/model_repo /opt/cache

EXPOSE 8000 8001 8002
CMD ["/opt/scripts/entrypoint.sh"]
