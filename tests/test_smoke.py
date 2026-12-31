"""Smoke tests: python -m pytest tests/  (or run directly)"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from PIL import Image

from dct_compressor import DCTCompressor


def _make_photo(path, w=256, h=256):
    rng = np.random.default_rng(42)
    x = np.linspace(0, 255, w)[None, :].repeat(h, 0)
    y = np.linspace(0, 255, h)[:, None].repeat(w, 1)
    img = np.stack([x, y, (x + y) / 2], -1)
    img[::8, ::8] += rng.normal(0, 30, img[::8, ::8].shape)
    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(
        path, quality=95)


def test_quality_and_perceptual_differ(tmp_path=None):
    import tempfile
    d = str(tmp_path or tempfile.mkdtemp())
    src = os.path.join(d, "in.jpg")
    _make_photo(src)
    c = DCTCompressor()
    on = c.compress_image(src, os.path.join(d, "on.jpg"), 85, True)
    off = c.compress_image(src, os.path.join(d, "off.jpg"), 85, False)
    assert on["compressed_size"] != off["compressed_size"]


def test_smart_mode(tmp_path=None):
    import tempfile
    d = str(tmp_path or tempfile.mkdtemp())
    src = os.path.join(d, "in.jpg")
    _make_photo(src)
    c = DCTCompressor()
    r = c.compress_image(src, os.path.join(d, "smart.jpg"), mode="smart")
    assert os.path.exists(r["output"])
    assert r["compressed_size"] <= r["original_size"]
    if not r["skipped"]:
        heat = os.path.join(d, "heat.png")
        DCTCompressor.save_aqf_heatmap(r["aqf_map"], heat)
        assert os.path.getsize(heat) > 0


if __name__ == "__main__":
    test_quality_and_perceptual_differ()
    test_smart_mode()
    print("all smoke tests passed")
