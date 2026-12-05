"""Command line: autolabel run | export | check."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

from .config import load_config


def _overrides(pairs: list[str]) -> dict:
    out = {}
    for pair in pairs or []:
        key, _, value = pair.partition("=")
        out[key.strip()] = yaml.safe_load(value)
    return out


def cmd_run(a):
    from .runner import run_folder
    cfg = load_config(a.config, a.labels, _overrides(a.set))
    run_folder(cfg, Path(a.images), Path(a.out), a.workers, a.limit, a.overwrite)


def cmd_export(a):
    from .export import export_all
    out = Path(a.out)
    cfg = load_config(a.config or (out / "config.resolved.json"), a.labels, _overrides(a.set))
    root = Path(a.images) if a.images else Path(json.loads((out / "run_info.json").read_text())["images_root"])
    formats = a.formats.split(",") if a.formats else None
    print(json.dumps(export_all(cfg, out, root, formats, a.exclude_review or None), indent=2))


def cmd_check(a):
    from .backends import make_sam2, make_sam3
    cfg = load_config(a.config, a.labels, _overrides(a.set))
    ok = True
    img = np.full((720, 1280, 3), 127, np.uint8)

    sam3 = make_sam3(cfg.sam3)
    try:
        print("SAM3 health:", sam3.health())
        t = time.perf_counter()
        res = sam3.segment(img, [cfg.labels[0].sam_prompts[0]])
        print(f"SAM3 test call: {sum(len(r) for r in res)} detections in {time.perf_counter() - t:.2f}s")
    except Exception as e:
        ok = False
        print(f"SAM3 FAILED: {type(e).__name__}: {e}")

    sam2 = make_sam2(cfg.sam2)
    if sam2 is not None:
        try:
            print("SAM2.1 health:", sam2.health())
            t = time.perf_counter()
            sam2.predict(img, box=np.array([600.0, 300.0, 700.0, 400.0]))
            print(f"SAM2.1 test call OK in {time.perf_counter() - t:.2f}s")
        except Exception as e:
            ok = False
            print(f"SAM2.1 FAILED: {type(e).__name__}: {e}")

    try:
        from .render import to_data_url
        from .tools import tool_schemas
        from .vlm import VLMClient, image_part, parse_text_tool_calls
        vlm = VLMClient(cfg.vlm)
        tools = tool_schemas(cfg, cfg.label_names, sam2 is not None)
        msgs = [{"role": "user", "content": [
            {"type": "text", "text": "This is a tool-calling test. Call the `zoom` tool with region "
                                     "[100, 100, 500, 500] and view 'full'. Do not write anything else."},
            image_part(to_data_url(img))]}]
        t = time.perf_counter()
        reply = vlm.chat(msgs, tools)
        calls = reply.tool_calls or parse_text_tool_calls(reply.content, {t["function"]["name"] for t in tools})
        print(f"VLM answered in {time.perf_counter() - t:.2f}s")
        if reply.tool_calls:
            print("VLM native tool calling OK:", [(c.name, c.arguments) for c in reply.tool_calls])
        elif calls:
            print("VLM tool calls recovered from TEXT only (works, but enable the server's tool parser):",
                  [(c.name, c.arguments) for c in calls])
        else:
            ok = False
            print("VLM did NOT call a tool. Reply was:\n", reply.content[:500])
            print("Hint: start vLLM with --enable-auto-tool-choice --tool-call-parser <parser for your model>.")
    except Exception as e:
        ok = False
        print(f"VLM FAILED: {type(e).__name__}: {e}")
    sys.exit(0 if ok else 1)


def cmd_serve(a):
    from .server import serve
    serve(a.workspace, a.template, a.host, a.port)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="autolabel", description="VLM + SAM3/SAM2.1 auto-labeling")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, config_required=True):
        p.add_argument("--config", "-c", required=config_required, help="YAML config")
        p.add_argument("--labels", help="override labels: 'car, truck:pickup or lorry, person'")
        p.add_argument("--set", action="append", help="override any config key, e.g. --set agent.max_turns=10")

    p = sub.add_parser("run", help="label a folder of images")
    common(p)
    p.add_argument("--images", "-i", required=True)
    p.add_argument("--out", "-o", required=True)
    p.add_argument("--workers", "-w", type=int, default=2, help="images labeled in parallel")
    p.add_argument("--limit", type=int)
    p.add_argument("--overwrite", action="store_true", help="relabel images that already have results")
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("export", help="re-export COCO/YOLO from an output folder")
    common(p, config_required=False)
    p.add_argument("--out", "-o", required=True)
    p.add_argument("--images", "-i", help="images root (default: the one used by run)")
    p.add_argument("--formats", help="comma list of coco,yolo,yolo_seg")
    p.add_argument("--exclude-review", action="store_true")
    p.set_defaults(fn=cmd_export)

    p = sub.add_parser("check", help="test Triton models and VLM tool calling")
    common(p)
    p.set_defaults(fn=cmd_check)

    p = sub.add_parser("serve", help="start the web UI")
    p.add_argument("--workspace", "-w", default="./workspace", help="folder that holds the projects")
    p.add_argument("--template", "-t", help="YAML used as the starting config of new projects")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8080)
    p.set_defaults(fn=cmd_serve)

    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
