"""SwinV2-tiny latency on this machine (CPU and, on a Mac, MPS).
Usage (from the repo root, inside the project venv):
    python bench_latency.py models/clean_v1_A_ce_512/config.json
Random weights: latency depends on the architecture and input size, not on the weight values."""
import json
import statistics
import sys
import time

import torch
from transformers import Swinv2Config, Swinv2ForImageClassification

cfg = Swinv2Config.from_json_file(sys.argv[1] if len(sys.argv) > 1 else "models/clean_v1_A_ce_512/config.json")
devices = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else []) + (["cuda"] if torch.cuda.is_available() else [])
out = {}
for size in (256, 512):
    cfg.image_size = size
    model = Swinv2ForImageClassification(cfg).eval()
    for dev in devices:
        m = model.to(dev); x = torch.randn(1, 3, size, size, device=dev)
        sync = (lambda: torch.mps.synchronize()) if dev == "mps" else (lambda: torch.cuda.synchronize()) if dev == "cuda" else (lambda: None)
        with torch.inference_mode():
            for _ in range(5): m(pixel_values=x)
            sync(); ts = []
            for _ in range(30):
                t = time.perf_counter(); m(pixel_values=x); sync(); ts.append((time.perf_counter() - t) * 1000)
        ts.sort(); out[f"{dev}_{size}"] = {"p50_ms": round(statistics.median(ts), 1), "p95_ms": round(ts[28], 1)}
        print(dev, size, out[f"{dev}_{size}"], flush=True)
print(json.dumps(out, indent=1))
