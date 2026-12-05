#!/usr/bin/env python3
"""Export the SAM2.1 *image* predictor (image encoder + prompt/mask decoder) to ONNX.

Uses NVIDIA's exporter (deepstream_tools/sam2-onnx-tensorrt), the same one
tagger-v2's tracker uses, but only the two modules needed for box/point
prompting on a still image (the memory modules are for video tracking).

    python3 export_sam2_image.py --sam2-dir /opt/cache/deepstream_tools/sam2-onnx-tensorrt \
        --model large --ckpt sam2.1_hiera_large.pt --out /opt/cache/sam2_onnx_large/

Tensor contract (identical for tiny/small/base_plus/large):
  image_encoder.onnx  image [1,3,1024,1024]
                      -> pix_feat, high_res_feat0 [1,32,256,256], high_res_feat1 [1,64,128,128],
                         vision_feats [1,256,64,64], vision_pos_embed [4096,1,256]
  mask_decoder.onnx   point_coords [B,N,2] (1024 space), point_labels [B,N], image_embed [B,256,64,64],
                      high_res_feats_0, high_res_feats_1
                      -> obj_ptr, mask_for_mem, pred_mask [B,1,256,256] (logits), iou [B,1], occ_logit
"""
import argparse
import gc
import os
import sys
from pathlib import Path

SUFFIX = {"tiny": "t", "small": "s", "base_plus": "b+", "large": "l"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sam2-dir", required=True, help="path to deepstream_tools/sam2-onnx-tensorrt")
    ap.add_argument("--model", default="large", choices=list(SUFFIX))
    ap.add_argument("--ckpt", help="sam2.1 checkpoint (.pt); omit only for a random-weight smoke test")
    ap.add_argument("--out", required=True)
    ap.add_argument("--parts", default="encoder,decoder", help="comma list: encoder,decoder")
    args = ap.parse_args()
    parts = set(args.parts.split(","))

    sam2_dir = Path(args.sam2_dir).resolve()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(sam2_dir))
    os.chdir(sam2_dir)

    import torch

    # torch >= 2.9 switched torch.onnx.export to the dynamo exporter by default;
    # NVIDIA's script was written for the TorchScript exporter.
    _export = torch.onnx.export

    def export_legacy(*a, **k):
        k.setdefault("dynamo", False)
        return _export(*a, **k)

    torch.onnx.export = export_legacy

    from export_sam2_onnx import export_image_encoder, export_mask_decoder
    from sam2.build_sam import build_sam2
    from src.Module import ImageEncoder, MaskDecoder

    config = f"configs/sam2.1/sam2.1_hiera_{SUFFIX[args.model]}.yaml"
    ckpt = str(Path(args.ckpt).resolve()) if args.ckpt else None
    model = build_sam2(config, ckpt, device="cpu")
    model.eval()
    with torch.no_grad():
        if "encoder" in parts:
            export_image_encoder(ImageEncoder(model).cpu(), str(out) + "/")
            gc.collect()  # the large encoder export peaks at several GB of RAM
        if "decoder" in parts:
            export_mask_decoder(MaskDecoder(model).cpu(), str(out) + "/")
    print(f"exported SAM2.1 {args.model} ({', '.join(sorted(parts))}) to {out}")


if __name__ == "__main__":
    main()
