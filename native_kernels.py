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


@njit(cache=True)
def _decode_symbol(data, state, counts, symbols, mincode, maxcode, valptr):
    """state = [pos, bitbuf, bitcnt]；canonical Huffman 解一个符号。"""
    code = 0
    for length in range(1, 17):
        # 取 1 bit
        while state[2] < 1:
            if state[0] < len(data):
                b = data[state[0]]
                state[0] += 1
                if b == 0xFF:
                    nxt = data[state[0]] if state[0] < len(data) else 0
                    if nxt == 0x00:
                        state[0] += 1
                    else:
                        b = 0xFF
                        state[0] = len(data)
                state[1] = (state[1] << 8) | b
                state[2] += 8
            else:
                state[1] = (state[1] << 8) | 0xFF
                state[2] += 8
        bit = (state[1] >> (state[2] - 1)) & 1
        state[2] -= 1
        code = (code << 1) | bit
        if counts[length - 1] and code <= maxcode[length - 1]:
            return symbols[valptr[length - 1] + code - mincode[length - 1]]
    return -1


@njit(cache=True)
def _receive(data, state, s):
    if s == 0:
        return 0
    while state[2] < s:
        if state[0] < len(data):
            b = data[state[0]]
            state[0] += 1
            if b == 0xFF:
                nxt = data[state[0]] if state[0] < len(data) else 0
                if nxt == 0x00:
                    state[0] += 1
                else:
                    b = 0xFF
                    state[0] = len(data)
            state[1] = (state[1] << 8) | b
            state[2] += 8
        else:
            state[1] = (state[1] << 8) | 0xFF
            state[2] += 8
    v = (state[1] >> (state[2] - s)) & ((1 << s) - 1)
    state[2] -= s
    if v < (1 << (s - 1)):
        v -= (1 << s) - 1
    return v


@njit(cache=True)
def decode_scan_native(data, dc_counts, dc_symbols, dc_mincode, dc_maxcode, dc_valptr,
                       ac_counts, ac_symbols, ac_mincode, ac_maxcode, ac_valptr,
                       comp_h, comp_v, comp_td, comp_ta, comp_bw,
                       mcux, mcuy, out0, out1, out2):
    """整段熵解码（无 restart marker）。outN: (bw*bh, 64) zigzag 系数，光栅序。"""
    state = np.zeros(3, dtype=np.int64)
    preds = np.zeros(3, dtype=np.int64)
    for my in range(mcuy):
        for mx in range(mcux):
            for ci in range(3):
                for by in range(comp_v[ci]):
                    for bx in range(comp_h[ci]):
                        blk = np.zeros(64, dtype=np.int64)
                        td = comp_td[ci]
                        ta = comp_ta[ci]
                        s = _decode_symbol(data, state, dc_counts[td], dc_symbols[td],
                                           dc_mincode[td], dc_maxcode[td], dc_valptr[td])
                        preds[ci] += _receive(data, state, s)
                        blk[0] = preds[ci]
                        k = 1
                        while k < 64:
                            rs = _decode_symbol(data, state, ac_counts[ta], ac_symbols[ta],
                                                ac_mincode[ta], ac_maxcode[ta], ac_valptr[ta])
                            r = rs >> 4
                            s = rs & 15
                            if s == 0:
                                if r == 15:
                                    k += 16
                                    continue
                                break
                            k += r
                            if k < 64:
                                blk[k] = _receive(data, state, s)
                            k += 1
                        idx = (my * comp_v[ci] + by) * comp_bw[ci] + (mx * comp_h[ci] + bx)
                        if ci == 0:
                            out0[idx] = blk
                        elif ci == 1:
                            out1[idx] = blk
                        else:
                            out2[idx] = blk
    return True


@njit(cache=True)
def _cat(v, cap):
    a = v if v >= 0 else -v
    c = 0
    while a:
        c += 1
        a >>= 1
    return c if c < cap else cap


@njit(cache=True)
def writer_freq_native(seq_comp, blocks):
    """统计 4 个 Huffman 上下文（dc0/ac0/dc1/ac1）的符号频次。"""
    freq = np.zeros((4, 256), dtype=np.int64)
    prev = np.zeros(3, dtype=np.int64)
    for i in range(seq_comp.shape[0]):
        comp = seq_comp[i]
        dc_id = 0 if comp == 0 else 2
        ac_id = 1 if comp == 0 else 3
        blk = blocks[i]
        diff = blk[0] - prev[comp]
        prev[comp] = blk[0]
        freq[dc_id, _cat(diff, 11)] += 1
        prev_k = 1
        for k in range(1, 64):
            if blk[k] != 0:
                r = k - prev_k
                while r > 15:
                    freq[ac_id, 0xF0] += 1
                    r -= 16
                freq[ac_id, (r << 4) | _cat(blk[k], 10)] += 1
                prev_k = k + 1
        if prev_k < 64:
            freq[ac_id, 0x00] += 1
    return freq


@njit(cache=True)
def writer_encode_native(seq_comp, blocks, codes, sizes, out):
    """按给定码表编码扫描段到 out 缓冲，返回写入字节数。"""
    prev = np.zeros(3, dtype=np.int64)
    acc = 0
    nbits = 0
    pos = 0
    for i in range(seq_comp.shape[0]):
        comp = seq_comp[i]
        dc_id = 0 if comp == 0 else 2
        ac_id = 1 if comp == 0 else 3
        blk = blocks[i]
        diff = blk[0] - prev[comp]
        prev[comp] = blk[0]
        cat = _cat(diff, 11)
        # put code
        acc = (acc << sizes[dc_id, cat]) | codes[dc_id, cat]
        nbits += sizes[dc_id, cat]
        while nbits >= 8:
            nbits -= 8
            b = (acc >> nbits) & 0xFF
            out[pos] = b
            pos += 1
            if b == 0xFF:
                out[pos] = 0
                pos += 1
        acc &= (1 << nbits) - 1 if nbits else 0
        if cat:
            raw = diff if diff >= 0 else diff + (1 << cat) - 1
            acc = (acc << cat) | raw
            nbits += cat
            while nbits >= 8:
                nbits -= 8
                b = (acc >> nbits) & 0xFF
                out[pos] = b
                pos += 1
                if b == 0xFF:
                    out[pos] = 0
                    pos += 1
            acc &= (1 << nbits) - 1 if nbits else 0
        prev_k = 1
        for k in range(1, 64):
            if blk[k] != 0:
                r = k - prev_k
                while r > 15:
                    acc = (acc << sizes[ac_id, 0xF0]) | codes[ac_id, 0xF0]
                    nbits += sizes[ac_id, 0xF0]
                    while nbits >= 8:
                        nbits -= 8
                        b = (acc >> nbits) & 0xFF
                        out[pos] = b
                        pos += 1
                        if b == 0xFF:
                            out[pos] = 0
                            pos += 1
                    acc &= (1 << nbits) - 1 if nbits else 0
                    r -= 16
                cc = _cat(blk[k], 10)
                sym = (r << 4) | cc
                acc = (acc << sizes[ac_id, sym]) | codes[ac_id, sym]
                nbits += sizes[ac_id, sym]
                while nbits >= 8:
                    nbits -= 8
                    b = (acc >> nbits) & 0xFF
                    out[pos] = b
                    pos += 1
                    if b == 0xFF:
                        out[pos] = 0
                        pos += 1
                acc &= (1 << nbits) - 1 if nbits else 0
                raw = blk[k] if blk[k] >= 0 else blk[k] + (1 << cc) - 1
                acc = (acc << cc) | raw
                nbits += cc
                while nbits >= 8:
                    nbits -= 8
                    b = (acc >> nbits) & 0xFF
                    out[pos] = b
                    pos += 1
                    if b == 0xFF:
                        out[pos] = 0
                        pos += 1
                acc &= (1 << nbits) - 1 if nbits else 0
                prev_k = k + 1
        if prev_k < 64:
            acc = (acc << sizes[ac_id, 0]) | codes[ac_id, 0]
            nbits += sizes[ac_id, 0]
            while nbits >= 8:
                nbits -= 8
                b = (acc >> nbits) & 0xFF
                out[pos] = b
                pos += 1
                if b == 0xFF:
                    out[pos] = 0
                    pos += 1
            acc &= (1 << nbits) - 1 if nbits else 0
    if nbits:
        pad = 8 - nbits
        acc = (acc << pad) | ((1 << pad) - 1)
        b = acc & 0xFF
        out[pos] = b
        pos += 1
        if b == 0xFF:
            out[pos] = 0
            pos += 1
    return pos


@njit(cache=True)
def _alpha_native(aqf, min_aqf, max_aqf):
    if max_aqf <= min_aqf:
        return 0.5
    t = (aqf - min_aqf) / (max_aqf - min_aqf)
    if t < 0.0:
        t = 0.0
    elif t > 1.0:
        t = 1.0
    if t <= 0.5:
        w = 7.0 * t ** 3 - 8.5 * t ** 2 + 3.5 * t
    else:
        u = 2.0 * (1.0 - t)
        w = 1.0 - (3.5 * u ** 3 - 8.5 * u ** 2 + 7.0 * u) / 4.0
    if w < 0.0:
        w = 0.0
    elif w > 1.0:
        w = 1.0
    return w


@njit(cache=True)
def _qmat_native(aqf, alpha, src_table, std_table):
    if aqf <= 0.0:
        s = 50.0
    elif aqf < 50.0:
        s = 50.0 / aqf
    else:
        s = 2.0 - aqf / 50.0
    q = np.empty((8, 8), dtype=np.float64)
    for i in range(64):
        v = src_table[i] * s * (1.0 - alpha) + std_table[i] * alpha
        if v >= 0:
            qq = int(np.floor(v + 0.5))
        else:
            qq = -int(np.floor(-v + 0.5))
        if qq >= 1 and src_table[i] > qq / 0.9 and 2 * qq >= src_table[i]:
            qq = int(qq / 0.9)
        if qq < 1:
            qq = 1
        q[i // 8, i % 8] = qq
    return q


@njit(cache=True)
def search_region_native(orig, blocks, q_src, std_table, min_aqf, max_aqf,
                         start, tol, coef_plane, orig_means, m8):
    """整 tile 括号割线搜索（与 Python MqfSearch 语义一致），返回 (aqf, score, thr)。"""
    thr = 0.0
    lo = min_aqf
    hi = max_aqf
    cur = start
    lo_score = 0.0
    hi_score = 0.0
    have_lo = False
    have_hi = False
    best_aqf = start
    best_score = 0.0
    have_best = False
    for _ in range(20):
        alpha = _alpha_native(cur, min_aqf, max_aqf)
        q_new = _qmat_native(cur, alpha, q_src, std_table)
        score, gate, a, b, c = eval_region_native(
            orig, blocks, q_new, coef_plane, orig_means, m8)
        if gate > 0.2:
            inc = (0.5 * gate) ** 2
            if inc > 0.15:
                inc = 0.15
            thr = thr + inc
            if thr > 0.9:
                thr = 0.9
        if score >= thr:
            best_aqf = cur
            best_score = score
            have_best = True
        # MqfSearch.step
        if abs(score - thr) < tol:
            break
        if score >= thr:
            hi = cur
            hi_score = score
            have_hi = True
        else:
            lo = cur
            lo_score = score
            have_lo = True
        if hi - lo < 0.1:
            cur = hi
            break
        nxt = -1.0
        have_nxt = False
        if have_lo and have_hi:
            denom = hi_score - lo_score
            if abs(denom) > 1e-12:
                nxt = (lo * (hi_score - thr) - hi * (lo_score - thr)) / denom
                have_nxt = True
        if (not have_nxt) or nxt <= lo or nxt >= hi or abs(nxt - cur) < 0.5:
            nxt = 0.5 * (lo + hi)
        step = 0.5 * abs(hi - lo)
        if step > 8.0:
            step = 8.0
        if abs(nxt - cur) > step:
            nxt = cur + (step if nxt > cur else -step)
        cur = nxt
    if not have_best:
        return start, 0.0, thr
    return best_aqf, best_score, thr
