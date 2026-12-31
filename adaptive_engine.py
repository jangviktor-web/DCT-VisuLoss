#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
 /  的 AQ 算法复刻
=================================
依据  (..Core, v3.15.x) 的原生代码反汇编整理。
括号里的 RVA 是  里对应的函数/常量地址（镜像基址）。

用法:
    python adaptive_engine.py in.jpg out.jpg [--quality 0|1|2] [-v]

依赖: numpy, Pillow
"""
from __future__ import annotations

import argparse
import math
import sys

import os

import numpy as np

try:
    from native_kernels import HAVE_NUMBA as _HAVE_NUMBA, eval_region_native as _eval_native, search_region_native as _search_native
except Exception:
    _HAVE_NUMBA = False
    _eval_native = None
    _search_native = None
_M8_CONTIG = None
from PIL import Image, ImageOps

# =====================================================================
# =====================================================================

# 标准 JPEG Annex K 量化表（自然序）/
STD_LUMA = [
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
]
STD_CHROMA = [
    17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99,
    24, 26, 56, 99, 99, 99, 99, 99, 47, 66, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
]

# init_aqf 的按档默认表
NEW_AQF = (65.0, 45.0, 40.0)                  # aqspl=0 的 newAQF
AQ_STEP_TBL = (                              # aqspl=1, 8 档
    (65.0, 60.0, 50.0, 40.0, 32.0, 26.0, 22.0, 20.0),
    (45.0, 36.0, 34.0, 32.0, 30.0, 24.0, 20.0, 20.0),
    (40.0, 32.0, 26.0, 24.0, 22.0, 20.0, 15.0, 12.0),
)
MINAQF_TBL = (15.0, 10.0, 10.0)               #
MAXAQF_TBL = (30.0, 30.0, 20.0)               #
TOLERANCE_TBL = (0.05, 0.06, 0.08)
TIER_MIN = 0.0
TIER_MAX = 2.0


def _tier_params(quality):
    """档位参数：整数档 0/1/2 取原表，中间值在相邻档间线性插值。

    返回 (start_aqf, min_aqf, max_aqf, tol)；quality 钳制到 [0.0, 2.0]。
    max_aqf 沿用 start_aqf + 30.0（与 MAXAQF_TBL 无关，保持原语义）。
    """
    q = float(quality)
    if q <= TIER_MIN:
        q = TIER_MIN
    elif q >= TIER_MAX:
        q = TIER_MAX
    lo = int(q)
    if lo >= 2:
        lo = 2
    if q == lo:                      # 整数档：直接取表值，保证逐字节不变
        start = NEW_AQF[lo]
        mn = MINAQF_TBL[lo]
        tol = TOLERANCE_TBL[lo]
    else:
        t = q - lo
        start = NEW_AQF[lo] + (NEW_AQF[lo + 1] - NEW_AQF[lo]) * t
        mn = MINAQF_TBL[lo] + (MINAQF_TBL[lo + 1] - MINAQF_TBL[lo]) * t
        tol = TOLERANCE_TBL[lo] + (TOLERANCE_TBL[lo + 1] - TOLERANCE_TBL[lo]) * t
    return start, mn, start + 30.0, tol
AQ_TBL1 = (0.45, 0.32, 0.16)

# ---- STP 合成图保护（渐变/平滑合成图）标定参数 ----
STP_IMG_THRESHOLD = 0.5   # 整图合成判定门限（synth_image_score，1.0 ≈ 明显合成图）
STP_GRAD_MAX = 4.0        # 平均 |梯度| 上限（照片 2.7~12.9，渐变合成 ~1.0）
STP_BLKSD_MAX = 2.5       # 8x8 块标准差中位数上限（照片 2.9~16.5，渐变合成 ~0.5）
STP_ENT_MAX = 7.2         # 亮度熵上限（照片 7.4+，渐变合成 ~6.1）
STP_FINE_BLEND = 0.93     # 合成图亮度表向源表靠拢的权重（1=纯源表，0=原 AQ 表）
STP_CHROMA_BLEND = 0.90   # 合成图色度表向源色度表靠拢的权重
STP_SYNTH_SUBSAMPLING = '4:4:4'   # 合成图色度不降采样（4:2:0 会把渐变打成色带）
EPS_RATIO = 1e-4        # 比值平滑
RATIO_THR = 0.02        # gate 的比值门限
GATE_SCORE = 0.75       # gate 单点得分
GATE_MIN = 0.2          # gate 门限
QUAL_ADD = 0.15         # qualTHR 单次增量上限
QUAL_CAP = 0.9          # qualTHR 总上限
STEP_CAP = 8.0          # AQF 步长上限
BRACKET_EPS = 0.1       # 括号收敛阈值
SMOOTH_DIFF = 4.0       # 平滑：邻居最大 − 4
SMOOTH_FLOOR = 12.0     # 平滑：maxAQF − 12

# zigzag → 自然序 的映射（PIL 的 quantization 是 zigzag 序）
ZIGZAG = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5,
    12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
]


# =====================================================================
# 1. setCalcQmatWeight: AQF → 权重 α ∈ [0,1] 的三次曲线
# =====================================================================

def set_calc_qmat_weight(aqf: float, min_aqf: float, max_aqf: float) -> float:
    if max_aqf <= min_aqf:
        return 0.5
    t = (aqf - min_aqf) / (max_aqf - min_aqf)
    t = min(1.0, max(0.0, t))
    if t <= 0.5:
        w = 7.0 * t ** 3 - 8.5 * t ** 2 + 3.5 * t
    else:
        u = 2.0 * (1.0 - t)
        w = 1.0 - (3.5 * u ** 3 - 8.5 * u ** 2 + 7.0 * u) / 4.0
    return min(1.0, max(0.0, w))


# =====================================================================
# 2. calcQuantMat: 量化表 = 混合(源表, 标准表) + 0.9 限幅
# =====================================================================

def calc_quant_mat(aqf: float, alpha: float, src_table, std_table) -> list[int]:
    if aqf <= 0.0:
        s = 50.0
    elif aqf < 50.0:
        s = 50.0 / aqf
    else:
        s = 2.0 - aqf / 50.0
    out = []
    for i in range(64):
        v = src_table[i] * s * (1.0 - alpha) + std_table[i] * alpha
        q = int(math.floor(v + 0.5)) if v >= 0 else -int(math.floor(-v + 0.5))
        # 0.9 限幅：若相对源表下降超过 10% 且还没跌过一半，就抬回 0.9 倍
        if q >= 1 and src_table[i] > q / 0.9 and 2 * q >= src_table[i]:
            q = int(q / 0.9)
        out.append(max(1, q))
    return out


# =====================================================================
# 3. DCT / 像素工具
# =====================================================================

def _dct_matrix() -> np.ndarray:
    m = np.zeros((8, 8))
    for u in range(8):
        for x in range(8):
            a = math.sqrt(1.0 / 8.0) if u == 0 else math.sqrt(2.0 / 8.0)
            m[u, x] = a * math.cos((2 * x + 1) * u * math.pi / 16.0)
    return m


M8 = _dct_matrix()
_M8_CONTIG = np.ascontiguousarray(M8, dtype=np.float64)


def fdct(block: np.ndarray) -> np.ndarray:
    return M8 @ block @ M8.T


def idct(coef: np.ndarray) -> np.ndarray:
    return M8.T @ coef @ M8


# =====================================================================
# 4. myJQevalBlck 的三个分项 + 合成
# =====================================================================

def block_psnr_array(orig: np.ndarray, recon: np.ndarray) -> np.ndarray:
    """ 每 8x8 块的像素域 PSNR；SSE==0 的块记 1000。（向量化，公式不变）"""
    h, w = orig.shape
    d = orig.astype(np.float64) - recon.astype(np.float64)
    # 边缘块补零到 8 的倍数：补零不改变 SSE，与原逐块切片语义一致
    ph, pw = (-h) % 8, (-w) % 8
    if ph or pw:
        d = np.pad(d, ((0, ph), (0, pw)))
    blocks = d.reshape(d.shape[0] // 8, 8, d.shape[1] // 8, 8)
    sse = (blocks * blocks).sum(axis=(1, 3)).ravel()
    out = np.full(sse.shape, 1000.0)
    nz = sse != 0.0
    out[nz] = 20.0 * np.log10(256.0 / np.sqrt(sse[nz] / 64.0))
    return out


def metric_A(block_psnr: np.ndarray) -> float:
    """ 阈值化平均 → max(1, x/50)。q = min(blockPSNR)。"""
    q = float(block_psnr.min())
    lim = min(2.5 * q, 47.5)
    if lim <= q:
        x = q
    else:
        sel = block_psnr[block_psnr < lim]
        x = 0.5 * ((float(sel.mean()) if sel.size else q) + q)
    return 1.0 if x > 50.0 else x / 50.0


def metric_B(coef_plane: np.ndarray, gate: float) -> float:
    """ base − 边界跳变占比（base = 1.5 − 0.4·gate）（向量化，公式不变）

    归一化分母：N = ((h−1)//8)·w + ((w−1)//8)·h
    """
    h, w = coef_plane.shape
    base = 1.5
    if gate > 0.0:
        base = (1.0 - gate) * 0.4 + 1.1
    c = coef_plane.astype(np.int64)
    cnt = 0
    ys = np.arange(8, h, 8)
    if ys.size and w > 1:
        jump = np.abs(c[ys][:, 1:] - c[ys - 1][:, 1:])
        loc = (np.abs(c[ys][:, 1:] - c[ys][:, :-1])
               + np.abs(c[ys - 1][:, 1:] - c[ys - 1][:, :-1]))
        cnt += int((jump > base * loc).sum())
    xs = np.arange(8, w, 8)
    if xs.size and h > 1:
        jump = np.abs(c[1:][:, xs] - c[1:][:, xs - 1])
        loc = (np.abs(c[1:][:, xs] - c[:-1][:, xs])
               + np.abs(c[1:][:, xs - 1] - c[:-1][:, xs - 1]))
        cnt += int((jump > base * loc).sum())
    n = ((h - 1) // 8) * w + ((w - 1) // 8) * h
    return base - (cnt / n if n else 0.0)


def _block_means_4(plane: np.ndarray) -> np.ndarray:
    """全部 4x4 块均值（含边缘不满块，按实际像素数，与原切片语义一致）。"""
    h, w = plane.shape
    if h % 4 == 0 and w % 4 == 0:
        return plane.astype(np.float64).reshape(h // 4, 4, w // 4, 4).mean(axis=(1, 3))
    integ = np.zeros((h + 1, w + 1), dtype=np.float64)
    integ[1:, 1:] = np.cumsum(np.cumsum(plane.astype(np.float64), 0), 1)
    ys = np.arange(0, h, 4)
    xs = np.arange(0, w, 4)
    y1 = np.minimum(ys + 4, h)
    x1 = np.minimum(xs + 4, w)
    sums = (integ[np.ix_(y1, x1)] - integ[np.ix_(ys, x1)]
            - integ[np.ix_(y1, xs)] + integ[np.ix_(ys, xs)])
    counts = (y1 - ys)[:, None] * (x1 - xs)[None, :]
    return sums / counts


def metric_C(orig: np.ndarray, recon: np.ndarray, orig_means=None) -> float:
    """ 4x4 块「重建均值/原图均值」落在 (0.6, 1.4) 的占比。（向量化，公式不变）"""
    if orig.size == 0:
        return 0.0
    if orig_means is None:
        orig_means = _block_means_4(orig)
    ratio = ((_block_means_4(recon) + EPS_RATIO)
             / (orig_means + EPS_RATIO))
    return float(((ratio > 0.6) & (ratio < 1.4)).mean())


def my_jq_eval(orig, recon, coef_plane, gate, orig_means=None) -> tuple[float, float, float, float]:
    """myJQevalBlck: score = A^1.5 · B · C^0.5"""
    bp = block_psnr_array(orig, recon)
    if float(bp.sum()) == 0.0:      # ucomisd xmm0, 0 → IDENTICAL BLOCK
        return 1.0, 1.0, 1.0, 1.0
    a = metric_A(bp)
    b = metric_B(coef_plane, gate)
    c = metric_C(orig, recon, orig_means)
    return (a ** 1.5) * b * (c ** 0.5), a, b, c


# =====================================================================
# 5. gate / qualTHR 累加 / STP
# =====================================================================

def gate_measure(orig: np.ndarray, recon: np.ndarray) -> float:
    """ 误差「像纹理、不像块效应」的程度 → gate ∈ [0,1]

    逐像素：ratio = (orig-recon+1e-4)/(orig+recon+1e-4) < 0.02，
    且与相邻像素的 ratio 也 < 0.02；再算「交叉差分」
        e_v = max(|orig[y][x]-recon[y+1][x]|, |recon[y][x]-orig[y+1][x]|)   (下邻)
        e_h = max(|orig[y][x]-recon[y][x+1]|, |recon[y][x]-orig[y][x+1]|)   (右邻)
    若 d < e < 2d+10（d = orig-recon）→ 记 0.75 分（每像素封顶 1.0）。
    gate = clamp(3·均值 + 0.3·最大 − 0.25, 0, 1)
    """
    o = orig.astype(np.float64)
    r = recon.astype(np.float64)
    d = o - r
    ratio = (d + EPS_RATIO) / (o + r + EPS_RATIO)

    score = np.zeros_like(d)

    # 下邻：orig[y][x] vs recon[y+1][x] / recon[y][x] vs orig[y+1][x]
    ev = np.maximum(np.abs(o[:-1, :] - r[1:, :]), np.abs(r[:-1, :] - o[1:, :]))
    ok_v = (ratio[:-1, :] < RATIO_THR) & (ratio[1:, :] < RATIO_THR)
    dv = d[:-1, :]
    cv = ok_v & (ev > dv) & (ev < 2.0 * dv + 10.0)
    score[:-1, :] += np.where(cv, GATE_SCORE, 0.0)

    # 右邻
    eh = np.maximum(np.abs(o[:, :-1] - r[:, 1:]), np.abs(r[:, :-1] - o[:, 1:]))
    ok_h = (ratio[:, :-1] < RATIO_THR) & (ratio[:, 1:] < RATIO_THR)
    dh = d[:, :-1]
    ch = ok_h & (eh > dh) & (eh < 2.0 * dh + 10.0)
    score[:, :-1] += np.where(ch, GATE_SCORE, 0.0)

    score = np.minimum(score, 1.0)
    nx = (orig.shape[1] + 7) // 8
    ny = (orig.shape[0] + 7) // 8
    n = max(1, (nx - 1) * (ny - 1))
    g = 3.0 * float(score.sum()) / n + 0.3 * float(score.max()) - 0.25
    return min(1.0, max(0.0, g))


def update_qualthr(thr: float, gate: float) -> float:
    """ gate>0.2 → qualTHR += min(0.15, (0.5·gate)^2)，上限 0.9"""
    if gate > GATE_MIN:
        inc = min(QUAL_ADD, (0.5 * gate) ** 2)
        thr = min(QUAL_CAP, thr + inc)
    return thr


def synth_image_score(y: np.ndarray) -> float:
    """ 整图合成判定（渐变/平滑合成图），纯像素统计，无新依赖。

    四项各归一化到 0..1 后相乘再 ×16（任一项为 0 → 整图判 0）：
      low_tex = 平均 |梯度| 小          （大面积低纹理）
      smooth  = 8x8 块标准差中位数小    （平滑梯度，不是相机纹理）
      flat    = 块标准差<1 的块占比      （大面积平坦块）
      few     = 亮度熵小                 （颜色种类少）
    实测：渐变合成样本 ≈1.0；6 张照片全为 0（low_tex 或 smooth 归零）。
    """
    t = np.asarray(y, dtype=np.float64)
    if t.shape[0] < 16 or t.shape[1] < 16:
        return 0.0
    g = np.concatenate([np.abs(np.diff(t, axis=0)).ravel(),
                        np.abs(np.diff(t, axis=1)).ravel()])
    low_tex = 1.0 - min(1.0, float(g.mean()) / STP_GRAD_MAX)
    h8, w8 = t.shape[0] // 8 * 8, t.shape[1] // 8 * 8
    b = (t[:h8, :w8].reshape(h8 // 8, 8, w8 // 8, 8)
         .transpose(0, 2, 1, 3).reshape(-1, 64))
    sd = b.std(axis=1)
    smooth = 1.0 - min(1.0, float(np.median(sd)) / STP_BLKSD_MAX)
    flat = float((sd < 1.0).mean())
    hist = np.bincount(np.asarray(y).ravel(), minlength=256).astype(np.float64)
    p = hist[hist > 0] / hist.sum()
    ent = float(-(p * np.log2(p)).sum())
    few = 1.0 - min(1.0, ent / STP_ENT_MAX)
    return 16.0 * low_tex * smooth * flat * few


def blend_table(base, src, w: float) -> list:
    """ 量化表向源表靠拢：q = round((1-w)·base + w·src)，下限 1。"""
    if w <= 0.0:
        return list(base)
    return [max(1, int(round((1.0 - w) * b + w * s))) for b, s in zip(base, src)]


# =====================================================================
# 6. AQF 搜索：updateAQFsecant2 / /
# =====================================================================

class MqfSearch:
    """括号 + 割线 + 中点回退。score >= THR 视为「够好」，可以更狠地压（降 AQF）。"""

    def __init__(self, lo: float, hi: float, cur: float):
        self.lo, self.hi, self.cur = lo, hi, cur
        self.lo_score = None
        self.hi_score = None

    def step(self, score: float, thr: float, tol: float) -> tuple[float, bool]:
        if abs(score - thr) < tol:
            return self.cur, True
        if score >= thr:
            self.hi, self.hi_score = self.cur, score
        else:
            self.lo, self.lo_score = self.cur, score
        if self.hi - self.lo < BRACKET_EPS:
            return self.hi, True

        nxt = None
        if self.lo_score is not None and self.hi_score is not None:
            denom = self.hi_score - self.lo_score
            if abs(denom) > 1e-12:
                nxt = (self.lo * (self.hi_score - thr) - self.hi * (self.lo_score - thr)) / denom
        if nxt is None or nxt <= self.lo or nxt >= self.hi or abs(nxt - self.cur) < 0.5:
            nxt = 0.5 * (self.lo + self.hi)
        # 首步（）：步长上限 8.0、每次减半
        step = min(STEP_CAP, 0.5 * abs(self.hi - self.lo))
        if abs(nxt - self.cur) > step:
            nxt = self.cur + math.copysign(step, nxt - self.cur)
        return nxt, False


# =====================================================================
# 7. 平滑 / 边界补值
# =====================================================================

def handle_last_row_col(aqf_map: np.ndarray) -> np.ndarray:
    """ 把 AQF 图里 -1 的边界格沿相邻格补上。"""
    m = aqf_map.copy()
    h, w = m.shape
    if h > 1 and w > 1 and m[h - 1, w - 1] == -1:
        if m[h - 1, w - 2] != -1:
            m[h - 1, w - 1] = m[h - 1, w - 2]
        elif m[h - 2, w - 1] != -1:
            m[h - 1, w - 1] = m[h - 2, w - 1]
    for j in range(w):
        if m[h - 1, j] == -1:
            m[h - 1, j] = m[h - 2, j]
    for i in range(h):
        if m[i, w - 1] == -1:
            m[i, w - 1] = m[i, w - 2]
    return m


def smooth_aqf(aqf_map: np.ndarray, max_aqf: float) -> np.ndarray:
    """ new = max(cur, max(4 邻居) − 4.0, maxAQF − 12.0)"""
    h, w = aqf_map.shape
    out = aqf_map.copy()
    for i in range(h):
        for j in range(w):
            nb = []
            if i > 0:
                nb.append(aqf_map[i - 1, j])
            if j > 0:
                nb.append(aqf_map[i, j - 1])
            if i < h - 1:
                nb.append(aqf_map[i + 1, j])
            if j < w - 1:
                nb.append(aqf_map[i, j + 1])
            v = aqf_map[i, j]
            if nb:
                v = max(v, max(nb) - SMOOTH_DIFF)
            v = max(v, max_aqf - SMOOTH_FLOOR)
            out[i, j] = v
    return out


# =====================================================================
# 8. 编码端判定：classify_highly_compressed / safe_cds
# =====================================================================

def classify_highly_compressed(min_iq) -> bool:
    """minIQSymbol[] 三个 int16：>6，或后两个都 >10 → 判「已高度压缩」→ 拒绝"""
    return (min_iq[0] > 6) or (min_iq[1] > 10 and min_iq[2] > 10)


def safe_cds(num_components, op_cds, downsmp_f, nres=0, npix=1):
    """ 色度降采样是否安全"""
    if num_components != 3:
        return False
    if op_cds == 2:                      # CDS_ALLWAYS
        return True
    if downsmp_f == (2, 2):              # already YUV420
        return False
    if downsmp_f[0] + downsmp_f[1] == 2: # downsampled in one direction
        return True
    return (nres / max(1, npix)) <= 0.0002


# =====================================================================
# 9. 主流程：读 JPEG → 8x8 DCT → 搜索 AQF → 用新量化表重写 JPEG
# =====================================================================

def _zigzag_to_natural(tbl_zz):
    out = [0] * 64
    for k, n in enumerate(ZIGZAG):
        out[n] = int(tbl_zz[k])
    return out


def _natural_to_zigzag(tbl):
    return [int(tbl[n]) for n in ZIGZAG]


def _quantize_plane(coef_blocks, q_nat):
    """把每个 8x8 的 DCT 系数按 q_nat 量化，返回 (量化后的整数块, 重建系数块)。

    coef_blocks: (N,8,8) 数组（批量运算，公式不变）。
    """
    q = np.asarray(q_nat, dtype=np.float64).reshape(8, 8)
    qc = np.round(np.asarray(coef_blocks, dtype=np.float64) / q)
    return qc, qc * q


def _reconstruct(qc, q_nat, h, w):
    """批量 IDCT 重建 (N,8,8) 量化块 -> (h,w) 像素平面（公式不变）。"""
    q = np.asarray(q_nat, dtype=np.float64).reshape(8, 8)
    qc = np.asarray(qc, dtype=np.float64)
    rec = M8.T @ (qc * q) @ M8 + 128.0          # (N,8,8)
    ny, nx = (h + 7) // 8, (w + 7) // 8
    out = (rec.reshape(ny, nx, 8, 8)
           .transpose(0, 2, 1, 3).reshape(ny * 8, nx * 8))
    return np.clip(np.round(out[:h, :w]), 0, 255)


def _min_iq(plane: np.ndarray, q_nat) -> int:
    """ 该分量里「最小非零量化系数」的绝对值（批量 FDCT，公式不变）。"""
    q = np.asarray(q_nat, dtype=np.float64).reshape(8, 8)
    h, w = plane.shape
    h8, w8 = (h + 7) // 8 * 8, (w + 7) // 8 * 8
    best = None
    for y0 in range(0, h8, 512):  # 分条算，避免整图 float64 平面+系数双份大分配
        y1 = min(h8, y0 + 512)
        p = np.full((y1 - y0, w8), 128.0)
        p[:max(0, min(y1, h) - y0), :w] = plane[y0:min(y1, h)]
        c = np.abs(np.round(_blocks_of(p, y1 - y0, w8) / q).astype(int))
        nz = c[c > 0]
        if nz.size:
            m = int(nz.min())
            best = m if best is None else min(best, m)
            if best == 1:
                break
    return best or 0


def _lpf_plane(plane: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """可分离 [1,2,1]/4 低通（先水平后垂直，边缘复制）；strength∈[0,1] 与原图线性混合。

    ponytail: 固定 3 抽头可分离核，要更大半径再换核表。
    """
    s = min(1.0, max(0.0, float(strength)))
    if s <= 0.0:
        return plane
    x = plane.astype(np.float64)
    p = np.pad(x, ((0, 0), (1, 1)), mode='edge')
    x = (p[:, :-2] + 2.0 * p[:, 1:-1] + p[:, 2:]) * 0.25
    p = np.pad(x, ((1, 1), (0, 0)), mode='edge')
    x = (p[:-2, :] + 2.0 * p[1:-1, :] + p[2:, :]) * 0.25
    out = plane.astype(np.float64) * (1.0 - s) + x * s
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def _blocks_of(plane: np.ndarray, h8: int, w8: int):
    """把 (h8,w8) 平面切成 8x8 块并批量 FDCT，返回 (N,8,8)（公式不变）。"""
    p = np.asarray(plane, dtype=np.float64)[:h8, :w8] - 128.0
    blocks = (p.reshape(h8 // 8, 8, w8 // 8, 8)
              .transpose(0, 2, 1, 3).reshape(-1, 8, 8))
    return M8 @ blocks @ M8.T


def _coef_plane(blocks, h, w):
    """源系数平面（与 AQF 无关，搜索前算一次即可）。"""
    ny, nx = (h + 7) // 8, (w + 7) // 8
    plane = (np.round(np.asarray(blocks, dtype=np.float64)).astype(np.int32)
             .reshape(ny, nx, 8, 8).transpose(0, 2, 1, 3)
             .reshape(ny * 8, nx * 8))
    return plane[:h, :w]


def _eval_region(orig, blocks, q_src, aqf, min_aqf, max_aqf, coef_plane=None, orig_means=None):
    """对一个 tile 在给定 AQF 下求 score（复用 myJQevalBlck 的三分项）。"""
    alpha = set_calc_qmat_weight(aqf, min_aqf, max_aqf)
    q_new = calc_quant_mat(aqf, alpha, q_src, STD_LUMA)
    # 可选原生内核：公式一致，装了 numba 才走
    if _HAVE_NUMBA and orig.shape[0] % 8 == 0 and orig.shape[1] % 8 == 0:
        try:
            if coef_plane is None:
                coef_plane = _coef_plane(blocks, orig.shape[0], orig.shape[1])
            if orig_means is None:
                orig_means = _block_means_4(orig)
            return _eval_native(
                np.ascontiguousarray(orig, dtype=np.float64),
                np.ascontiguousarray(blocks, dtype=np.float64).reshape(-1, 8, 8),
                np.asarray(q_new, dtype=np.float64).reshape(8, 8),
                np.ascontiguousarray(coef_plane, dtype=np.int64),
                np.ascontiguousarray(orig_means, dtype=np.float64),
                _M8_CONTIG)
        except Exception:
            pass
    qc, _ = _quantize_plane(blocks, q_new)
    h, w = orig.shape
    recon = _reconstruct(qc, q_new, h, w)
    if coef_plane is None:
        coef_plane = _coef_plane(blocks, h, w)
    gate = gate_measure(orig, recon)
    score, a, b, c = my_jq_eval(orig, recon, coef_plane, gate, orig_means)
    return score, gate, a, b, c


def _search_region(orig, blocks, q_src, min_aqf, max_aqf, start, tol=0.05, max_iter=20):
    """对一个 tile 跑括号割线搜索（updateAQFsecant2），返回 (aqf, score, thr)。"""
    blocks = np.asarray(blocks, dtype=np.float64)
    coef_plane = _coef_plane(blocks, orig.shape[0], orig.shape[1])
    orig_means = _block_means_4(orig)  # 与 AQF 无关，搜索前算一次
    if _HAVE_NUMBA and orig.shape[0] % 8 == 0 and orig.shape[1] % 8 == 0:
        try:
            return _search_native(
                np.ascontiguousarray(orig, dtype=np.float64),
                np.ascontiguousarray(blocks, dtype=np.float64).reshape(-1, 8, 8),
                np.asarray(q_src, dtype=np.float64),
                np.asarray(STD_LUMA, dtype=np.float64),
                float(min_aqf), float(max_aqf), float(start), float(tol),
                np.ascontiguousarray(coef_plane, dtype=np.int64),
                np.ascontiguousarray(orig_means, dtype=np.float64),
                _M8_CONTIG)
        except Exception:
            pass
    thr = 0.0
    s = MqfSearch(min_aqf, max_aqf, start)
    best = None
    for _ in range(max_iter):
        score, gate, a, b, c = _eval_region(orig, blocks, q_src, s.cur,
                                            min_aqf, max_aqf, coef_plane, orig_means)
        thr = update_qualthr(thr, gate)
        if score >= thr:
            best = (s.cur, score)
        nxt, done = s.step(score, thr, tol)
        if done:
            break
        s.cur = nxt
    if best is None:
        best = (start, 0.0)
    return best[0], best[1], thr


def default_tile_size(w: int, h: int) -> int:
    """按图像面积分档选 tile 边长：大图用大 tile 控速，小图用小 tile 保精度。"""
    area = w * h
    if area > 1363148:
        return 256
    if area > 262144:
        return 128
    if area > 65536:
        return 64
    return 32


def saturation_proxy(cb: np.ndarray, cr: np.ndarray) -> float:
    """satM 的近似：高饱和像素占比（0..1）。

    用简化代理：|Cb-128|,|Cr-128| 的合成幅度超过阈值算一个。
    """
    cnt = tot = 0
    for y0 in range(0, cb.shape[0], 512):
        a = cb[y0:y0+512].astype(np.float32) - 128.0
        b = cr[y0:y0+512].astype(np.float32) - 128.0
        cnt += int((a*a + b*b > 1600.0).sum()); tot += a.size
    return cnt / tot if tot else 0.0


def chroma_hf_stats(cb: np.ndarray, cr: np.ndarray) -> dict:
    """ds_profile 统计：色度 8x8 DCT 中高频（去首行/首列 49 系数）均方能量 + 饱和度。"""
    h, w = cb.shape
    h8, w8 = (h + 7) // 8 * 8, (w + 7) // 8 * 8
    mask = np.ones((8, 8), dtype=bool)
    mask[0, :] = False
    mask[:, 0] = False
    hfs = []
    for plane in (cb, cr):
        pad = np.full((h8, w8), 128.0)
        pad[:h, :w] = plane
        bl = _blocks_of(pad, h8, w8).reshape(-1, 8, 8)
        hfs.append(float((bl[:, mask] ** 2).mean()))
    hf_uv = (hfs[0] + hfs[1]) / 2.0
    satM = saturation_proxy(cb, cr)
    return {'hf_cb': hfs[0], 'hf_cr': hfs[1], 'hf_uv': hf_uv, 'satM': satM,
            'score': hf_uv * (0.5 + 0.5 * satM)}


AUTO_DS_THRESHOLD = 5.0


def choose_subsampling(cb: np.ndarray, cr: np.ndarray, threshold: float = None):
    """ds_profile 原型：色度高频率越强越保 4:4:4，平滑/普通照片走 4:2:0。

    score = hf_uv * (0.5 + 0.5*satM)，阈值默认 5.0（见 runs/ds_profile_report.md 标定）。
    """
    st = chroma_hf_stats(cb, cr)
    thr = AUTO_DS_THRESHOLD if threshold is None else float(threshold)
    st['threshold'] = thr
    st['subsampling'] = '4:4:4' if st['score'] >= thr else '4:2:0'
    return st['subsampling'], st


def recalc_chroma_aqf(aqf: float, max_aqf: float, satM: float, lmc: int) -> float:
    """ recalc_final: AQF_uv = AQF + (maxAQF − AQF)·s
       s = (satM >= 0.15) ? satM : 0 ; lmc==2 时 s *= 0.5
    """
    s = satM if satM >= 0.15 else 0.0
    if lmc == 2:
        s *= 0.5
    return aqf + (max_aqf - aqf) * s


_OWN_MARKER = b"Optimized by DCT-VisuLoss"
# 已知优化工具的 COM 标记指纹（只存哈希，源码不出现对方品牌字样）
_KNOWN_MARKER_PREFIX_SHA256 = {"352e839912d07302553c7dc0d98b589892a408e6237d6e63ed51996bd837ceae"}  # 前缀 22 字节指纹（标记带版本号后缀）

def _has_optimized_marker(path) -> bool:
    """扫 JPEG 头部 COM 段：自有标记或已知优化工具标记命中即已优化。"""
    import hashlib
    try:
        with open(path, 'rb') as f:
            data = f.read(262144)
    except Exception:
        return False
    if not data.startswith(b'\xff\xd8'):
        return False
    i = 2
    while i + 4 <= len(data):
        if data[i] != 0xFF:
            break
        marker = data[i + 1]
        if marker == 0xDA:  # SOS，头部结束
            break
        if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
            i += 2
            continue
        seglen = (data[i + 2] << 8) | data[i + 3]
        if marker == 0xFE:  # COM
            seg = data[i + 4:i + 2 + seglen]
            if seg == _OWN_MARKER or hashlib.sha256(seg[:22]).hexdigest() in _KNOWN_MARKER_PREFIX_SHA256:
                return True
        i += 2 + seglen
    return False


def compress_image(in_path: str, out_path: str, quality=0,
                   tile: int = 0, verbose: bool = False,
                   subsampling: str = '4:2:0', skip_highly_compressed: bool = True,
                   exif: bytes = None, icc_profile: bytes = None,
                   stp: bool = True, lpf: bool = False, lpf_strength: float = 1.0):
    _im0 = Image.open(in_path)
    # 源量化表必须在 exif_transpose 之前取：exif_transpose 返回的新图不带 quantization
    qt = getattr(_im0, "quantization", None)
    # 源 DCT 系数只在「源图与摆正后像素同构」时可用：EXIF 方向非 1 时像素被旋转/镜像，
    # 块网格与系数排列都对不上（90/270 还会换宽高），只能用像素重算。
    try:
        _orient = int(_im0.getexif().get(0x0112, 1) or 1)
    except Exception:
        _orient = 1
    src = ImageOps.exif_transpose(_im0)
    src.load()
    if src.mode in ("RGBA", "LA", "P"):
        rgba = src.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.split()[-1])
        src = bg
    img = src.convert("YCbCr")
    y_img, cb_img, cr_img = img.split()
    y = np.asarray(y_img)   # uint8 常驻，tile 内再转 float64（大图省 3 份整图 float64）
    cb = np.asarray(cb_img)
    cr = np.asarray(cr_img)
    h, w = y.shape
    h8, w8 = (h + 7) // 8 * 8, (w + 7) // 8 * 8
    yp = np.full((h8, w8), 128, dtype=np.uint8)
    yp[:h, :w] = y
    # LPF 预处理：只作用于系数生成用的平面，评分原图 yp 不变
    y_lpf = _lpf_plane(yp, lpf_strength) if lpf else None

    # PIL 的 quantization 已是自然序（libjpeg de-zigzag 过，实测确认），直接用
    q_src = list(qt[0]) if (qt and 0 in qt) else list(STD_LUMA)
    q_chroma = list(qt[1]) if (qt and 1 in qt) else list(STD_CHROMA)

    # ---- DCT 系数来源：优先从源 JPEG 的 Huffman 流读（本引擎做法），否则退回像素重算 ----
    src_blocks = None   # ndarray (N,8,8)，自然序、已反量化
    src_bw = src_bh = None   # 源 JPEG 块网格宽高（MCU 对齐，可能比 nb_x/nb_y 大）
    src_cb = src_cr = None   # 源色度 DCT 系数（仅源图 4:4:4 时可用）
    try:
        if lpf:
            raise RuntimeError('lpf: 系数改从滤波后像素重算，不读源 DCT')
        if _orient != 1:
            raise RuntimeError('exif 方向非 1：源 DCT 系数与摆正后的像素不同构，改从像素重算')
        from jpeg_dct import read_jpeg_dct
        r = read_jpeg_dct(in_path)
        # 只认 1/3 分量且分量 id 规范的 YCbCr/灰度 JPEG：CMYK(4 分量) 的 comps[0] 是 C 通道，
        # 3 分量 RGB JPEG 的 id 是 'R''G''B'，都不能当亮度系数用。
        if r is not None and r.get('comps') and len(r['comps']) in (1, 3) \
                and all(0 <= int(c.get('id', 0)) < 16 for c in r['comps']):
            c0 = r['comps'][0]
            qz = r['qtables'][c0['tq']]
            ZIG = [0,1,8,16,9,2,3,10,17,24,32,25,18,11,4,5,12,19,26,33,40,48,41,34,27,20,13,6,7,14,21,28,
                   35,42,49,56,57,50,43,36,29,22,15,23,30,37,44,51,58,59,52,45,38,31,39,46,53,60,61,54,47,55,62,63]
            # 向量化反量化+去 zigzag，单 ndarray 存全部块（大图省数百 MB 对象开销）
            raw = np.asarray(c0['blocks'], dtype=np.float32) * np.asarray(qz, dtype=np.float32)
            nat = np.empty_like(raw)
            nat[:, ZIG] = raw
            src_blocks = nat.reshape(-1, 8, 8)
            src_bw, src_bh = int(c0.get('bw', (w8 // 8))), int(c0.get('bh', (h8 // 8)))
            if src_bw < w8 // 8 or src_bh < h8 // 8:   # 源块网格盖不住整图：丢弃，走像素路径
                raise RuntimeError('源 JPEG 块网格小于图像块网格')
            if verbose:
                print(f"DCT 来源: 源 JPEG 系数 ({len(src_blocks)} blocks)")
            # 源图 4:4:4（三分量 h=v=1）时，色度系数可直接用，免去像素往返损失
            if len(r['comps']) >= 3 and all(
                    c.get('h', 2) == 1 and c.get('v', 2) == 1 for c in r['comps'][:3]):
                pair = []
                for c in r['comps'][1:3]:
                    qzc = r['qtables'][c['tq']]
                    rw = np.asarray(c['blocks'], dtype=np.float32) * np.asarray(qzc, dtype=np.float32)
                    nt = np.empty_like(rw)
                    nt[:, ZIG] = rw
                    pair.append(nt)
                src_cb, src_cr = pair
                if verbose:
                    print(f"DCT 来源: 源色度系数 ({len(src_cb)} blocks, 4:4:4)")
    except Exception:
        src_blocks = None

    # ---- (0) classify_highly_compressed：源图是不是「已经很压了」----
    min_iq = [_min_iq(yp, q_src), _min_iq(cb, q_chroma), _min_iq(cr, q_chroma)]
    hc = classify_highly_compressed(min_iq)
    if verbose:
        print(f"minIQSymbol = {min_iq}  ->  highly_compressed = {hc}")
    if skip_highly_compressed and _has_optimized_marker(in_path):
        print("ALREADY_OPTIMIZED —— 检出优化标记，跳过")
        return None
    if hc and skip_highly_compressed:
        print("HIGHLY_COMPRESSED —— 源图已高度压缩，拒绝处理")
        return None

    # ---- (1) 分 tile（默认 64px），每块单独搜 AQF ----
    TS = int(tile) if tile and int(tile) > 0 else default_tile_size(w, h)
    if verbose:
        print(f"tile size = {TS}")
    nt_y = (h8 + TS - 1) // TS
    nt_x = (w8 + TS - 1) // TS
    aqf_map = np.full((nt_y, nt_x), -1.0)
    start_aqf, min_aqf, max_aqf, tol = _tier_params(quality)

    # ---- (0b) STP 整图合成判定：渐变/平滑合成图才开保护 ----
    # 非合成图（照片）后面完全走原路径，输出与 stp=False 逐字节一致。
    synth_score = synth_image_score(y) if stp else 0.0
    synth_img = synth_score > STP_IMG_THRESHOLD
    if stp and verbose:
        print(f"synthImageScore = {synth_score:.3f} (thr={STP_IMG_THRESHOLD}) -> synthetic = {synth_img}")

    def _tile_job(ty_tx):
        ty, tx = ty_tx
        y0, x0 = ty * TS, tx * TS
        y1, x1 = min(h8, y0 + TS), min(w8, x0 + TS)
        orig = yp[y0:y1, x0:x1]
        if lpf:
            blocks = _blocks_of(y_lpf[y0:y1, x0:x1], y1 - y0, x1 - x0)
        elif src_blocks is not None:
            by0, bx0 = y0 // 8, x0 // 8
            bh, bw = (y1 - y0) // 8, (x1 - x0) // 8
            blocks = [src_blocks[(by0 + dy) * src_bw + (bx0 + dx)]
                      for dy in range(bh) for dx in range(bw)]
        else:
            blocks = _blocks_of(orig, orig.shape[0], orig.shape[1])
        m, sc, th = _search_region(orig, blocks, q_src, min_aqf, max_aqf, start_aqf,
                                   tol=tol)
        return ty, tx, m, sc, th

    jobs = [(ty, tx) for ty in range(nt_y) for tx in range(nt_x)]
    # tile 间相互独立：多核并行搜索，结果按坐标回收，语义与串行一致
    workers = min(len(jobs), os.cpu_count() or 1)
    if workers > 1 and len(jobs) >= 4:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(_tile_job, jobs))
    else:
        results = [_tile_job(j) for j in jobs]
    for ty, tx, m, sc, th in results:
        aqf_map[ty, tx] = m
        if verbose:
            print(f"tile ({ty:2d},{tx:2d})  AQF={m:6.2f} score={sc:.3f} thr={th:.3f}")

    # ---- (2) handle last row/col + smooth ----
    aqf_map = handle_last_row_col(aqf_map)
    # 平滑下限用图内最大 AQF（不是搜索上限），与参考实现一致
    aqf_map = smooth_aqf(aqf_map, float(aqf_map.max()))

    # ---- (3) 最终表 = 最大 AQF 那张 (recalc_final)；每 tile 的差用 AQ 表实现 ----
    max_m = float(aqf_map.max())
    alpha_max = set_calc_qmat_weight(max_m, min_aqf, max_aqf)
    q_final = calc_quant_mat(max_m, alpha_max, q_src, STD_LUMA)

    # ---- (3a) STP 合成图保护：量化表向源表靠拢（更细）----
    # q_final 必须是全图最细的那张（写入时靠它承载逐 tile 精度），所以取逐元素 min。
    q_fine = blend_table(q_final, q_src, STP_FINE_BLEND) if synth_img else None
    if synth_img:
        q_final = [min(a, b) for a, b in zip(q_final, q_fine)]
        if verbose:
            print(f"STP 合成图保护：blend={STP_FINE_BLEND} 亮度表 {q_final[:8]} ...")

    # ---- (3b) 色度 AQF (recalc_final): AQF_uv = AQF + (maxAQF − AQF)·s ----
    satM = saturation_proxy(cb, cr)
    aqf_uv = recalc_chroma_aqf(max_m, max_aqf, satM, lmc=0)
    alpha_uv = set_calc_qmat_weight(aqf_uv, min_aqf, max_aqf)
    q_chroma_new = calc_quant_mat(aqf_uv, alpha_uv, q_chroma, STD_CHROMA)
    if synth_img:
        q_chroma_new = blend_table(q_chroma_new, q_chroma, STP_CHROMA_BLEND)
    if verbose:
        print(f"satM≈{satM:.3f}  AQF_uv={aqf_uv:.2f}  (luma AQF={max_m:.2f})")


    if verbose:
        print(f"\nmaxAQF = {max_m:.2f}  最终亮度量化表 (自然序):", q_final[:16], "...")

    # ---- (4) 真逐块写入：每 tile 按自己的量化表量化，再缩放进最细表 ----
    # 文件只写 q_final 一张表；系数 = round(round(coef/q_tile)*q_tile/q_final)，
    # 解码乘回 q_final 即该 tile 自己的量化精度，逐块差异真实进文件。
    from jpeg_writer import write_jpeg, ZIGZAG as ZZ
    nb_x, nb_y = w8 // 8, h8 // 8
    if lpf:
        y_coef = _blocks_of(y_lpf, h8, w8).reshape(nb_y, nb_x, 8, 8)
    elif src_blocks is not None and len(src_blocks) >= nb_x * nb_y:
        y_coef = src_blocks.reshape(src_bh, src_bw, 8, 8)[:nb_y, :nb_x]
    else:
        y_pad = np.pad(y, ((0, h8 - h), (0, w8 - w)), mode='edge')
        y_coef = _blocks_of(y_pad, h8, w8).reshape(nb_y, nb_x, 8, 8)
    qf = np.asarray(q_final, dtype=np.float64).reshape(8, 8)
    y_blocks = np.empty((nb_y * nb_x, 64), dtype=np.int32)
    for ty in range(nt_y):
        for tx in range(nt_x):
            by0, bx0 = ty * TS // 8, tx * TS // 8
            by1 = min(nb_y, (ty + 1) * TS // 8) if ty + 1 < nt_y else nb_y
            bx1 = min(nb_x, (tx + 1) * TS // 8) if tx + 1 < nt_x else nb_x
            alpha_t = set_calc_qmat_weight(float(aqf_map[ty, tx]), min_aqf, max_aqf)
            q_tile = np.asarray(
                q_fine if synth_img else
                calc_quant_mat(float(aqf_map[ty, tx]), alpha_t, q_src, STD_LUMA),
                dtype=np.float64).reshape(8, 8)
            tile_coef = np.asarray(y_coef[by0:by1, bx0:bx1], dtype=np.float64)
            qv = np.round(np.round(tile_coef / q_tile) * q_tile / qf)
            idx = (np.arange(by0, by1)[:, None] * nb_x + np.arange(bx0, bx1)[None, :]).ravel()
            y_blocks[idx] = qv.reshape(-1, 64)[:, ZZ].astype(np.int32)
    del y_coef, src_blocks, yp, y

    if subsampling == 'auto':
        subsampling, ds_stats = choose_subsampling(cb, cr)
        if verbose:
            print(f"ds_profile(auto): hf_cb={ds_stats['hf_cb']:.2f} hf_cr={ds_stats['hf_cr']:.2f} "
                  f"satM={ds_stats['satM']:.3f} score={ds_stats['score']:.2f} "
                  f"(thr={ds_stats['threshold']}) -> {subsampling}")
    if synth_img and subsampling != STP_SYNTH_SUBSAMPLING:
        subsampling = STP_SYNTH_SUBSAMPLING
        if verbose:
            print(f"STP 合成图保护：色度下采样强制 {subsampling}")

    def chroma_blocks(plane, src_c=None):
        # src_c: 源色度 DCT 系数（N,64，已反量化）。仅合成图保护且源图 4:4:4 时传入。
        qc = np.asarray(q_chroma_new, dtype=np.float64).reshape(8, 8)
        if src_c is not None:
            coef = np.asarray(src_c, dtype=np.float64).reshape(-1, 8, 8)
        else:
            if subsampling == '4:4:4':
                ph, pw = h8, w8
                p = np.pad(plane, ((0, ph - h), (0, pw - w)), mode='edge')
            else:
                ph, pw = (h8 + 15) // 16 * 8, (w8 + 15) // 16 * 8
                p = np.pad(plane, ((0, ph * 2 - h), (0, pw * 2 - w)), mode='edge')
                p = p.reshape(ph, 2, pw, 2).mean(axis=(1, 3))
            coef = _blocks_of(p, ph, pw)
        return np.round(coef / qc).reshape(-1, 64)[:, ZZ].astype(np.int32)

    _scb = src_cb if (synth_img and src_cb is not None and subsampling == '4:4:4') else None
    _scr = src_cr if (synth_img and src_cr is not None and subsampling == '4:4:4') else None
    if _scb is not None and len(_scb) < (h8 // 8) * (w8 // 8):
        _scb = _scr = None
    write_jpeg(out_path, w, h, y_blocks, chroma_blocks(cb, _scb), chroma_blocks(cr, _scr),
               q_final, q_chroma_new, subsampling=subsampling,
               exif=exif, icc_profile=icc_profile, comment=_OWN_MARKER)
    return aqf_map, q_final


def main():
    ap = argparse.ArgumentParser(description="自适应逐块量化压缩")
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--quality", type=float, default=0.0,
                    help="档位 0.0-2.0（可为小数，超出钳制）")
    ap.add_argument("--tile", type=int, default=0,
                    help="tile 边长（像素）；0=按图像面积自动（256/128/64/32）")
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("--no-stp", dest="stp", action="store_false",
                    help="关闭合成图保守判定（默认开启；照片类图像自动不触发）")
    ap.add_argument("--lpf", action="store_true",
                    help="FDCT 前对亮度平面做 [1,2,1]/4 低通（默认关闭）")
    ap.add_argument("--lpf-strength", type=float, default=1.0,
                    help="LPF 强度 0.0-1.0（默认 1.0）")
    ap.add_argument("--subsampling", choices=['4:2:0', '4:4:4', 'auto'], default='4:2:0',
                    help="色度下采样：4:2:0 / 4:4:4 / auto（按色度高频率自动选）")
    args = ap.parse_args()
    compress_image(args.input, args.output, quality=args.quality,
                   tile=args.tile, verbose=args.verbose, stp=args.stp,
                   lpf=args.lpf, lpf_strength=args.lpf_strength,
                   subsampling=args.subsampling)


if __name__ == "__main__":
    main()
