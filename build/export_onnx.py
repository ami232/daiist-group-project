"""Export DINOv2-small (CLS + mean patch tokens, L2-normalised) to ONNX.

Local, one-off build step. Run it in a throwaway env with torch + transformers,
never on Render:

    uv run --no-project --with torch==2.8.0 --with transformers==4.56.2 \
        --with onnx --with onnxscript python build/export_onnx.py

Writes assets/dinov2s.onnx (fp32). build/quantise_onnx.py then makes the int8
copy the app loads, and checks it against this one.
"""
from pathlib import Path

import torch
from transformers import AutoModel

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "facebook/dinov2-small"


class Embedder(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, pixel_values):
        h = self.model(pixel_values=pixel_values).last_hidden_state
        v = torch.cat([h[:, 0], h[:, 1:].mean(1)], dim=1)
        return torch.nn.functional.normalize(v, dim=1)


def main():
    torch.set_grad_enabled(False)
    model = AutoModel.from_pretrained(MODEL_ID).eval()
    print("revision", getattr(model.config, "_commit_hash", None))
    x = torch.randn(1, 3, 224, 224)
    out = ROOT / "assets" / "dinov2s.onnx"
    torch.onnx.export(Embedder(model), (x,), str(out), input_names=["pixel_values"],
                      output_names=["embedding"], dynamic_axes={"pixel_values": {0: "batch"},
                                                                "embedding": {0: "batch"}},
                      opset_version=17, dynamo=False)
    print("wrote", out, round(out.stat().st_size / 1e6, 1), "MB")


if __name__ == "__main__":
    main()
