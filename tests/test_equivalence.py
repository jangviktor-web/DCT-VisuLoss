"""Vectorized metrics must match the original scalar formulas exactly.

Reference implementations below are the pre-optimization loops, kept as
the oracle. Run: python tests/test_equivalence.py
"""
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

import adaptive_engine as ae


def ref_block_psnr(orig, recon):
    h, w = orig.shape
    out = []
    for by in range(0, h, 8):
        for bx in range(0, w, 8):
            d = (orig[by:by + 8, bx:bx + 8].astype(np.float64)
                 - recon[by:by + 8, bx:bx + 8].astype(np.float64))
            sse = float((d * d).sum())
            out.append(1000.0 if sse == 0.0 else
                       20.0 * math.log10(256.0 / math.sqrt(sse / 64.0)))
    return np.asarray(out)


def ref_metric_b(coef_plane, gate):
    h, w = coef_plane.shape
    base = (1.0 - gate) * 0.4 + 1.1 if gate > 0.0 else 1.5
    c = coef_plane.astype(np.int32)
    cnt = 0
    for y in range(8, h, 8):
        for x in range(1, w):
            jump = abs(int(c[y, x]) - int(c[y - 1, x]))
            loc = (abs(int(c[y, x]) - int(c[y, x - 1]))
                   + abs(int(c[y - 1, x]) - int(c[y - 1, x - 1])))
            cnt += jump > base * loc
    for x in range(8, w, 8):
        for y in range(1, h):
            jump = abs(int(c[y, x]) - int(c[y, x - 1]))
            loc = (abs(int(c[y, x]) - int(c[y - 1, x]))
                   + abs(int(c[y, x - 1]) - int(c[y - 1, x - 1])))
            cnt += jump > base * loc
    n = ((h - 1) // 8) * w + ((w - 1) // 8) * h
    return base - (cnt / n if n else 0.0)


def ref_metric_c(orig, recon):
    h, w = orig.shape
    cnt = tot = 0
    for by in range(0, h, 4):
        for bx in range(0, w, 4):
            o = float(orig[by:by + 4, bx:bx + 4].mean())
            r = float(recon[by:by + 4, bx:bx + 4].mean())
            cnt += 0.6 < (r + ae.EPS_RATIO) / (o + ae.EPS_RATIO) < 1.4
            tot += 1
    return cnt / tot if tot else 0.0


def test_equivalence():
    rng = np.random.default_rng(7)
    for shape in [(128, 128), (64, 96), (37, 100), (8, 8), (5, 3),
                  (16, 17), (1, 1), (255, 129)]:
        orig = rng.normal(128, 40, shape)
        recon = orig + rng.normal(0, 4, shape)
        coef = np.round(rng.normal(0, 60, shape)).astype(np.int32)
        assert np.allclose(ae.block_psnr_array(orig, recon),
                           ref_block_psnr(orig, recon), rtol=0, atol=1e-12), shape
        for gate in (0.0, 0.37, 1.0):
            assert ae.metric_B(coef, gate) == ref_metric_b(coef, gate), (shape, gate)
        assert ae.metric_C(orig, recon) == ref_metric_c(orig, recon), shape
    # identical planes -> PSNR sentinel / metric C = 1
    x = rng.normal(128, 40, (64, 64))
    assert (ae.block_psnr_array(x, x) == 1000.0).all()
    assert ae.metric_C(x, x) == 1.0


if __name__ == "__main__":
    test_equivalence()
    print("equivalence tests passed")
