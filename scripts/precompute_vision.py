"""
Run our teammate's trained detector (models/vauban_detect_v3.pt) once on every image in
eval/inputs/ and save its detections to data/detections.json. Nothing is retrained.

    uv run --group vision python scripts/precompute_vision.py

Why precomputed: PyTorch and YOLO do not fit in Render's free 512 MB, so the online app
reads these saved outputs for the fixed example images (SETUP.md allows this). The
settings are the ones of Vauban-IMINT's ml/scripts/generate_predictions.py, which made
eval/vision/vision_predictions.csv: conf=0.25, imgsz=1280, no slicing.
"""

import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "models" / "vauban_detect_v3.pt"
INPUTS = ROOT / "eval" / "inputs"
OUT = ROOT / "data" / "detections.json"
CONF, IMGSZ = 0.25, 1280


def main() -> None:
    from ultralytics import YOLO

    model = YOLO(str(MODEL))
    images = sorted(INPUTS.rglob("*.jpg"))
    cache = {}
    for i, path in enumerate(images, 1):
        print(f"  {i}/{len(images)} {path.name}", end="\r", flush=True)
        started = time.perf_counter()
        result = model(str(path), conf=CONF, imgsz=IMGSZ, verbose=False)[0]
        elapsed_ms = (time.perf_counter() - started) * 1000
        detections = [
            {
                "class": model.names[int(box.cls[0])],
                "confidence": round(float(box.conf[0]), 4),
                "box": [round(float(v), 1) for v in box.xyxy[0].tolist()],
            }
            for box in result.boxes
        ]
        cache[path.relative_to(ROOT).as_posix()] = {
            "detections": detections,
            "inference_ms": round(elapsed_ms, 1),
            "width": result.orig_shape[1],
            "height": result.orig_shape[0],
        }
    OUT.write_text(json.dumps({
        "model": MODEL.name, "conf": CONF, "imgsz": IMGSZ, "device": "cpu", "images": cache,
    }, indent=1))
    print(f"\nSaved detections for {len(cache)} images to {OUT.relative_to(ROOT)}.")


if __name__ == "__main__":
    main()
