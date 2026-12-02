"""Quantise assets/dinov2s.onnx to int8 and check it against the stored reference vectors
(data/source/processed/embeddings_dinov2s.npy).

    uv run python build/quantise_onnx.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from onnxruntime.quantization import QuantType, quantize_dynamic

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import vision  # noqa: E402

SRC = ROOT / "data" / "source"          # local copy of the Prado data; see SETUP.md
FP32, INT8 = ROOT / "assets/dinov2s.onnx", ROOT / "assets/dinov2s_int8.onnx"

if not INT8.exists():
    quantize_dynamic(str(FP32), str(INT8), weight_type=QuantType.QInt8)
print("int8 size MB", round(INT8.stat().st_size / 1e6, 1))

idx = pd.read_csv(SRC / "processed/embeddings_index.csv")
E = np.load(SRC / "processed/embeddings_dinov2s.npy")
rng = np.random.default_rng(0)
rows = rng.choice(len(idx), 40, replace=False)
c32, c8, c8v32 = [], [], []
for r in rows:
    path = SRC / "interim/work_1024_full" / f"{idx.key[r]}.jpg"
    crop, bg = vision.prepare(vision.load_image(path))
    v32 = vision.embed(crop, bg, FP32)
    v8 = vision.embed(crop, bg, INT8)
    c32.append(float(v32 @ E[r])); c8.append(float(v8 @ E[r])); c8v32.append(float(v8 @ v32))
for name, c in [("fp32 vs stored", c32), ("int8 vs stored", c8), ("int8 vs fp32", c8v32)]:
    print(f"{name:14s} cosine min {min(c):.4f} median {np.median(c):.4f}")
