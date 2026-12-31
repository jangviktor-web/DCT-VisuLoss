#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""可选原生加速内核（numba JIT）。

装了 numba 自动启用，没装自动回退 NumPy 路径。公式与 adaptive_engine
的 Python 实现逐项一致，只是把逐 tile 评分的热循环编译执行。
"""
import numpy as np

try:
    from numba import njit
    HAVE_NUMBA = True
except Exception:
    HAVE_NUMBA = False

    def njit(*a, **k):
        def deco(fn):
            return fn
        return deco


@njit(cache=True)
def eval_region_native(orig, blocks, q_new, coef_plane, orig_means, m8):
    """量化+重建+gate+三项指标融合评分。返回 (score, gate, a, b, c)。

    orig: (h,w) float64，h/w 为 8 的倍数；blocks: (N,8,8) 源系数；
    q_new: (8,8) 本次量化表；coef_plane: (h,w) int64 源系数平面；
    orig_means: (h/4,w/4) 原图 4x4 均值；m8: (8,8) DCT 矩阵。
    """
    h = orig.shape[0]
    w = orig.shape[1]
    ny = h // 8
    nx = w // 8
    recon = np.empty((h, w), dtype=np.float64)
    # 量化 + IDCT 重建
    for by in range(ny):
        for bx in range(nx):
            blk = blocks[by * nx + bx]
            tmp = np.empty((8, 8), dtype=np.float64)
            for i in range(8):
                for j in range(8):
                    qc = np.round(blk[i, j] / q_new[i, j]) * q_new[i, j]
                    tmp[i, j] = qc
            # rec = M8.T @ tmp @ M8 + 128
            mid = np.empty((8, 8), dtype=np.float64)
            for i in range(8):
                for j in range(8):
                    s = 0.0
                    for k in range(8):
                        s += m8[k, i] * tmp[k, j]
                    mid[i, j] = s
            for i in range(8):
                for j in range(8):
                    s = 0.0
                    for k in range(8):
                        s += mid[i, k] * m8[k, j]
                    v = np.round(s + 128.0)
                    if v < 0.0:
                        v = 0.0
                    elif v > 255.0:
                        v = 255.0
                    recon[by * 8 + i, bx * 8 + j] = v
    # gate
    score_sum = 0.0
    score_max = 0.0
    for y in range(h):
        for x in range(w):
            o = orig[y, x]
            r = recon[y, x]
            d = o - r
            ratio = (d + 1e-4) / (o + r + 1e-4)
            sc = 0.0
            if y + 1 < h:
                o2 = orig[y + 1, x]
                r2 = recon[y + 1, x]
                ratio2 = ((o2 - r2) + 1e-4) / (o2 + r2 + 1e-4)
                ev = abs(o - r2)
                alt = abs(r - o2)
                if alt > ev:
                    ev = alt
                if ratio < 0.02 and ratio2 < 0.02 and ev > d and ev < 2.0 * d + 10.0:
                    sc += 0.75
            if x + 1 < w:
                o2 = orig[y, x + 1]
                r2 = recon[y, x + 1]
                ratio2 = ((o2 - r2) + 1e-4) / (o2 + r2 + 1e-4)
                eh = abs(o - r2)
                alt = abs(r - o2)
                if alt > eh:
                    eh = alt
                if ratio < 0.02 and ratio2 < 0.02 and eh > d and eh < 2.0 * d + 10.0:
                    sc += 0.75
            if sc > 1.0:
                sc = 1.0
            score_sum += sc
            if sc > score_max:
                score_max = sc
    n_gate = (nx - 1) * (ny - 1)
    if n_gate < 1:
        n_gate = 1
    gate = 3.0 * score_sum / n_gate + 0.3 * score_max - 0.25
    if gate < 0.0:
        gate = 0.0
    elif gate > 1.0:
        gate = 1.0
    # block PSNR + metric A
    bp_min = 1e18
    bp_sum_all = 0.0
    nb = ny * nx
    bp = np.empty(nb, dtype=np.float64)
    for by in range(ny):
        for bx in range(nx):
            sse = 0.0
            for i in range(8):
                for j in range(8):
                    d = orig[by * 8 + i, bx * 8 + j] - recon[by * 8 + i, bx * 8 + j]
                    sse += d * d
            if sse == 0.0:
                v = 1000.0
            else:
                v = 20.0 * np.log10(256.0 / np.sqrt(sse / 64.0))
            bp[by * nx + bx] = v
            bp_sum_all += v
            if v < bp_min:
                bp_min = v
    if bp_sum_all == 0.0:
        return 1.0, gate, 1.0, 1.0, 1.0
    lim = 2.5 * bp_min
    if lim > 47.5:
        lim = 47.5
    if lim <= bp_min:
        x = bp_min
    else:
        sel_sum = 0.0
        sel_n = 0
        for i in range(nb):
            if bp[i] < lim:
                sel_sum += bp[i]
                sel_n += 1
        mean = sel_sum / sel_n if sel_n else bp_min
        x = 0.5 * (mean + bp_min)
    a = 1.0 if x > 50.0 else x / 50.0
    # metric B
    base = 1.5
    if gate > 0.0:
        base = (1.0 - gate) * 0.4 + 1.1
    cnt = 0
    y = 8
    while y < h:
        for xx in range(1, w):
            jump = abs(coef_plane[y, xx] - coef_plane[y - 1, xx])
            loc = (abs(coef_plane[y, xx] - coef_plane[y, xx - 1])
                   + abs(coef_plane[y - 1, xx] - coef_plane[y - 1, xx - 1]))
            if jump > base * loc:
                cnt += 1
        y += 8
    x = 8
    while x < w:
        for yy in range(1, h):
            jump = abs(coef_plane[yy, x] - coef_plane[yy, x - 1])
            loc = (abs(coef_plane[yy, x] - coef_plane[yy - 1, x])
                   + abs(coef_plane[yy, x - 1] - coef_plane[yy - 1, x - 1]))
            if jump > base * loc:
                cnt += 1
        x += 8
    n_b = ((h - 1) // 8) * w + ((w - 1) // 8) * h
    b = base - (cnt / n_b if n_b else 0.0)
    # metric C
    ok = 0
    total = 0
    for by in range(h // 4):
        for bx in range(w // 4):
            s = 0.0
            for i in range(4):
                for j in range(4):
                    s += recon[by * 4 + i, bx * 4 + j]
            ratio = (s / 16.0 + 1e-4) / (orig_means[by, bx] + 1e-4)
            if ratio > 0.6 and ratio < 1.4:
                ok += 1
            total += 1
    c = ok / total if total else 0.0
    score = (a ** 1.5) * b * (c ** 0.5)
    return score, gate, a, b, c
