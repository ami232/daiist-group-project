"""Unit tests for receipts/quality.py on synthetic images (design §11: quality statistics)."""

import hashlib
import io
import json
import math

import numpy as np
import pytest
from PIL import Image

from receipts import quality


def save(tmp_path, img: Image.Image, name: str = "x.jpg", **kwargs):
    path = tmp_path / name
    img.save(path, **kwargs)
    return path


def receipt_like(width: int = 600, height: int = 1000) -> Image.Image:
    """Black 'text' lines on white: bright, contrasted and sharp."""
    a = np.full((height, width), 240, dtype=np.uint8)
    for y in range(40, height - 40, 30):
        a[y : y + 8, 40 : width - 40 : 3] = 20
    return Image.fromarray(a).convert("RGB")


def test_a_clean_receipt_passes(tmp_path):
    q = quality.check(save(tmp_path, receipt_like()))
    assert q.passed and q.failed == []
    assert q.stats["width"] == 600 and q.stats["height"] == 1000
    assert q.stats["brightness"] > 150 and q.stats["contrast"] > 30 and q.stats["blur"] > 100


def test_a_flat_grey_image_fails_contrast_and_blur(tmp_path):
    q = quality.check(save(tmp_path, Image.new("RGB", (600, 1000), (128, 128, 128))))
    assert not q.passed and set(q.failed) == {"contrast", "blur"}


def test_a_dark_image_fails_brightness(tmp_path):
    dark = Image.fromarray((np.asarray(receipt_like()) * 0.1).astype(np.uint8))
    assert "brightness" in quality.check(save(tmp_path, dark, "d.png")).failed


def test_a_tiny_image_fails_size(tmp_path):
    q = quality.check(save(tmp_path, receipt_like(150, 400), "s.png"))
    assert q.failed == ["size"]


def test_blur_drops_when_the_image_is_blurred(tmp_path):
    from PIL import ImageFilter

    sharp = quality.check(save(tmp_path, receipt_like(), "a.png")).stats["blur"]
    soft = quality.check(save(tmp_path, receipt_like().filter(ImageFilter.GaussianBlur(6)), "b.png")).stats["blur"]
    assert soft < sharp / 10


def test_laplacian_of_a_known_array():
    g = np.zeros((5, 5), dtype=np.float32)
    g[2, 2] = 1.0  # one bright pixel: Laplacian is -4 at the centre, +1 at its 4 neighbours
    inner = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32)
    assert quality.laplacian_variance(g) == pytest.approx(float(inner.var()))
    assert quality.laplacian_variance(np.zeros((2, 2), dtype=np.float32)) == 0.0


def test_exif_orientation_is_applied(tmp_path):
    img = receipt_like(1000, 600)  # stored landscape...
    exif = Image.Exif()
    exif[0x0112] = 6  # ...but the phone says "rotate 90°"
    q = quality.check(save(tmp_path, img, exif=exif))
    assert (q.stats["width"], q.stats["height"]) == (600, 1000)


def test_transparency_becomes_white(tmp_path):
    clear = Image.new("RGBA", (400, 400), (0, 0, 0, 0))
    q = quality.check(save(tmp_path, clear, "t.png"))
    assert q.stats["brightness"] == pytest.approx(255, abs=0.5)


def test_model_copy_is_a_jpeg_no_bigger_than_1600(tmp_path):
    q = quality.check(save(tmp_path, receipt_like(2400, 3200), "big.png"))
    copy = Image.open(io.BytesIO(q.jpeg))
    assert copy.format == "JPEG" and copy.mode == "RGB" and max(copy.size) == 1600
    assert (q.stats["width"], q.stats["height"]) == (2400, 3200)  # stats keep the original size


def test_small_images_are_not_upscaled(tmp_path):
    q = quality.check(save(tmp_path, receipt_like(260, 500)))
    assert Image.open(io.BytesIO(q.jpeg)).size == (260, 500)


def test_the_hash_is_of_the_uploaded_file(tmp_path):
    path = save(tmp_path, receipt_like())
    assert quality.check(path).source_sha256 == hashlib.sha256(path.read_bytes()).hexdigest()


def test_a_file_that_is_not_an_image(tmp_path):
    path = tmp_path / "fake.jpg"
    path.write_bytes(b"this is not a jpeg")
    q = quality.check(path)
    assert not q.passed and q.failed == ["unreadable"] and q.stats == {} and q.jpeg == b""


def test_summary_is_loggable(tmp_path):
    for q in (quality.check(save(tmp_path, receipt_like())), quality.check(save(tmp_path, Image.new("L", (300, 300)), "k.png"))):
        s = q.summary()
        json.dumps(s, allow_nan=False)  # Postgres JSONB rejects NaN (REQ-8.5)
        assert all(math.isfinite(v) for v in s["stats"].values())


# --- the thresholds against the data (task 5.7) -------------------------------------------

def _inputs(name: str, column: str = "input") -> list[str]:
    import csv
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    with (root / "eval" / name).open(newline="", encoding="utf-8") as f:
        return [str(root / r[column]) for r in csv.DictReader(f) if r[column].strip()]


def test_every_reference_and_labelled_photo_passes_the_gate():
    photos = _inputs("reference.csv") + _inputs("cases.csv") + _inputs("vision_labels.csv", "image")
    failed = [(p, quality.check(p).failed) for p in photos if not quality.check(p).passed]
    assert failed == []


def test_every_dark_or_blurred_shifted_photo_fails_the_gate():
    shifted = [p for p in _inputs("shifted.csv") if any(f"{r}s__" in p for r in ("r15", "r21", "r27", "r22", "r14", "r16", "r23", "r12"))]
    assert len(shifted) == 8
    assert all(not quality.check(p).passed for p in shifted)
