#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Baseline JPEG 写入器（最优 Huffman 两遍编码）。

逐块自适应量化的落地方式：文件里只写一张最细的量化表（max AQF 那张），
每个 tile 的系数先按自己的量化表量化/反量化，再除以最细表取整——
解码端乘回最细表，得到的就是该 tile 自己的量化精度。逐块差异真实进文件。

系数输入为 zigzag 序的已量化整数块 (N, 64)。
"""
import struct

import numpy as np

ZIGZAG = [0,1,8,16,9,2,3,10,17,24,32,25,18,11,4,5,12,19,26,33,40,48,41,34,27,20,13,6,7,14,21,28,
          35,42,49,56,57,50,43,36,29,22,15,23,30,37,44,51,58,59,52,45,38,31,39,46,53,60,61,54,47,55,62,63]


def _category(v):
    v = abs(v)
    c = 0
    while v:
        c += 1
        v >>= 1
    return c


def _optimal_table(freq):
    """JPEG Annex C 最优 Huffman 表：返回 (counts[16], symbols)。"""
    freq = list(freq) + [1]  # 伪符号保证全 1 码不出现
    n = len(freq)
    codesize = [0] * n
    others = [-1] * n
    while True:
        v1 = -1; m1 = None
        for i in range(n):
            if freq[i] and (m1 is None or freq[i] <= m1):
                m1 = freq[i]; v1 = i
        v2 = -1; m2 = None
        for i in range(n):
            if freq[i] and i != v1 and (m2 is None or freq[i] <= m2):
                m2 = freq[i]; v2 = i
        if v2 == -1:
            break
        freq[v1] += freq[v2]
        freq[v2] = 0
        codesize[v1] += 1
        while others[v1] != -1:
            v1 = others[v1]
            codesize[v1] += 1
        others[v1] = v2
        codesize[v2] += 1
        while others[v2] != -1:
            v2 = others[v2]
            codesize[v2] += 1
    bits = [0] * 33
    for i in range(n):
        if codesize[i]:
            bits[codesize[i]] += 1
    for length in range(32, 16, -1):
        while bits[length] > 0:
            j = length - 1
            while bits[j] == 0:
                j -= 1
            bits[length] -= 2
            bits[length - 1] += 1
            bits[j + 1] += 2
            bits[j] -= 1
    # 去掉伪符号占的码
    for length in range(16, 0, -1):
        if bits[length] > 0:
            bits[length] -= 1
            break
    counts = bits[1:17]
    symbols = []
    for length in range(1, 17):
        for i in range(n - 1):
            if codesize[i] == length:
                symbols.append(i)
    # 限长调整后符号数与 counts 可能不一致，按 counts 截取/补齐顺序
    symbols = symbols[:sum(counts)]
    return counts, symbols


def _make_codes(counts, symbols):
    code = [0] * 256
    size = [0] * 256
    c = 0; k = 0
    for length in range(1, 17):
        for _ in range(counts[length - 1]):
            code[symbols[k]] = c
            size[symbols[k]] = length
            k += 1; c += 1
        c <<= 1
    return code, size


class _BitWriter:
    def __init__(self):
        self.buf = bytearray()
        self.acc = 0
        self.n = 0

    def put(self, code, size):
        self.acc = (self.acc << size) | code
        self.n += size
        while self.n >= 8:
            self.n -= 8
            b = (self.acc >> self.n) & 0xFF
            self.buf.append(b)
            if b == 0xFF:
                self.buf.append(0)
        self.acc &= (1 << self.n) - 1

    def flush(self):
        if self.n:
            pad = 8 - self.n
            self.put((1 << pad) - 1, pad)


class _ScanCtx:
    def __init__(self):
        self.freq = [0] * 256
        self.code = None
        self.size = None
        self.bw = None  # None = 计数遍

    def sym(self, s):
        if self.bw is None:
            self.freq[s] += 1
        else:
            self.bw.put(self.code[s], self.size[s])

    def raw(self, v, size):
        if self.bw is not None and size:
            self.bw.put(v, size)


def _block_symbols(blk, prev_dc, dc_id, ac_id, out):
    """把一个块编码成符号流 (ctx_id, symbol, raw_value, raw_size)，只遍历非零系数。"""
    diff = int(blk[0]) - prev_dc
    cat = min(abs(diff).bit_length(), 11)
    out.append((dc_id, cat, diff if diff >= 0 else diff + (1 << cat) - 1, cat))
    # 非零位置（跳过 DC）
    nz = [k for k in range(1, 64) if blk[k]]
    r = 0
    prev_k = 1
    for k in nz:
        r = k - prev_k
        v = int(blk[k])
        while r > 15:
            out.append((ac_id, 0xF0, 0, 0))
            r -= 16
        cc = min(abs(v).bit_length(), 10)
        out.append((ac_id, (r << 4) | cc, v if v >= 0 else v + (1 << cc) - 1, cc))
        prev_k = k + 1
    if prev_k < 64:
        out.append((ac_id, 0x00, 0, 0))
    return int(blk[0])


def _w16(out, v):
    out += struct.pack('>H', v)


def _write_dqt(out, tq, q_nat):
    out += b'\xff\xdb'
    _w16(out, 67)
    out.append(tq)
    for k in range(64):
        out.append(max(1, min(255, int(q_nat[ZIGZAG[k]]))))


def _write_dht(out, tc_th, counts, symbols):
    out += b'\xff\xc4'
    _w16(out, 2 + 1 + 16 + len(symbols))
    out.append(tc_th)
    out += bytes(counts)
    out += bytes(symbols)


def write_jpeg(path, w, h, y_blocks, cb_blocks, cr_blocks,
               q_luma_nat, q_chroma_nat, subsampling='4:2:0',
               exif=None, icc_profile=None):
    """y/cb/cr_blocks: (N,64) zigzag 序已量化系数，块网格行主序。

    subsampling '4:2:0' 时色度块网格为亮度的 1/2 x 1/2（向上取整到 MCU）；
    '4:4:4' 时三者同网格。
    """
    sub420 = subsampling != '4:4:4'
    y_bw = (w + 7) // 8
    y_bh = (h + 7) // 8
    if sub420:
        mcu_x = (y_bw + 1) // 2
        mcu_y = (y_bh + 1) // 2
        c_bw, c_bh = mcu_x, mcu_y
    else:
        mcu_x, mcu_y = y_bw, y_bh
        c_bw, c_bh = y_bw, y_bh

    def items():
        for my in range(mcu_y):
            for mx in range(mcu_x):
                if sub420:
                    for dy in range(2):
                        for dx in range(2):
                            by = min(my * 2 + dy, y_bh - 1)
                            bx = min(mx * 2 + dx, y_bw - 1)
                            yield 0, y_blocks[by * y_bw + bx]
                    yield 1, cb_blocks[my * c_bw + mx]
                    yield 2, cr_blocks[my * c_bw + mx]
                else:
                    yield 0, y_blocks[my * y_bw + mx]
                    yield 1, cb_blocks[my * c_bw + mx]
                    yield 2, cr_blocks[my * c_bw + mx]

    # 可选原生路径：频次统计 + 编码在 JIT 内核完成，输出与 Python 路径一致
    _native = None
    try:
        from native_kernels import HAVE_NUMBA, writer_freq_native, writer_encode_native
        if HAVE_NUMBA:
            yb = np.asarray(y_blocks, dtype=np.int64).reshape(-1, 64)
            cbb = np.asarray(cb_blocks, dtype=np.int64).reshape(-1, 64)
            crb = np.asarray(cr_blocks, dtype=np.int64).reshape(-1, 64)
            my, mx = np.mgrid[0:mcu_y, 0:mcu_x]
            if sub420:
                y_idx = []
                for dy in range(2):
                    for dx in range(2):
                        by = np.minimum(my * 2 + dy, y_bh - 1)
                        bx = np.minimum(mx * 2 + dx, y_bw - 1)
                        y_idx.append((by * y_bw + bx).ravel())
                c_idx = (my * c_bw + mx).ravel()
                per = 6
                seq_blocks = np.empty((mcu_x * mcu_y * per, 64), dtype=np.int64)
                seq_comp = np.empty(mcu_x * mcu_y * per, dtype=np.int64)
                for j in range(4):
                    seq_blocks[j::per] = yb[y_idx[j]]
                    seq_comp[j::per] = 0
                seq_blocks[4::per] = cbb[c_idx]
                seq_comp[4::per] = 1
                seq_blocks[5::per] = crb[c_idx]
                seq_comp[5::per] = 2
            else:
                idx = (my * y_bw + mx).ravel()
                seq_blocks = np.empty((len(idx) * 3, 64), dtype=np.int64)
                seq_comp = np.empty(len(idx) * 3, dtype=np.int64)
                seq_blocks[0::3] = yb[idx]
                seq_comp[0::3] = 0
                seq_blocks[1::3] = cbb[idx]
                seq_comp[1::3] = 1
                seq_blocks[2::3] = crb[idx]
                seq_comp[2::3] = 2
            seq_blocks = np.ascontiguousarray(seq_blocks)
            freq = writer_freq_native(seq_comp, seq_blocks)
            _native = (seq_comp, seq_blocks, freq, writer_encode_native)
    except Exception:
        _native = None
    symbols_stream = []
    if _native is None:
        prev = [0, 0, 0]
        for comp, blk in items():
            dc_id = 0 if comp == 0 else 2
            ac_id = 1 if comp == 0 else 3
            prev[comp] = _block_symbols(blk, prev[comp], dc_id, ac_id, symbols_stream)

    out = bytearray(b'\xff\xd8')
    # JFIF APP0
    out += b'\xff\xe0'
    _w16(out, 16)
    out += b'JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00'
    if exif:
        seg = exif if exif[:6] == b'Exif\x00\x00' else b'Exif\x00\x00' + exif
        out += b'\xff\xe1'
        _w16(out, len(seg) + 2)
        out += seg
    if icc_profile:
        # ICC APP2 分段（每段 <= 65519 字节）
        chunk = 65519
        total = (len(icc_profile) + chunk - 1) // chunk
        for i in range(total):
            part = icc_profile[i * chunk:(i + 1) * chunk]
            seg = b'ICC_PROFILE\x00' + bytes([i + 1, total]) + part
            out += b'\xff\xe2'
            _w16(out, len(seg) + 2)
            out += seg
    _write_dqt(out, 0, q_luma_nat)
    _write_dqt(out, 1, q_chroma_nat)
    # SOF0
    out += b'\xff\xc0'
    _w16(out, 8 + 9)
    out.append(8)
    _w16(out, h); _w16(out, w)
    out.append(3)
    out += bytes([1, 0x22 if sub420 else 0x11, 0, 2, 0x11, 1, 3, 0x11, 1])
    # 两遍最优 Huffman
    ctxs = [_ScanCtx() for _ in range(4)]  # dc0, ac0, dc1, ac1
    if _native is not None:
        for i in range(4):
            ctxs[i].freq = [int(v) for v in _native[2][i]]
    else:
        for ctx_id, sym, _raw, _sz in symbols_stream:
            ctxs[ctx_id].freq[sym] += 1
    for ctx, tc_th in zip(ctxs, (0x00, 0x10, 0x01, 0x11)):
        counts, symbols = _optimal_table(ctx.freq)
        ctx.code, ctx.size = _make_codes(counts, symbols)
        _write_dht(out, tc_th, counts, symbols)
    # SOS
    out += b'\xff\xda'
    _w16(out, 6 + 6)
    out.append(3)
    out += bytes([1, 0x00, 2, 0x11, 3, 0x11, 0, 63, 0])
    if _native is not None:
        codes_arr = np.zeros((4, 256), dtype=np.int64)
        sizes_arr = np.zeros((4, 256), dtype=np.int64)
        for i, c in enumerate(ctxs):
            for sym in range(256):
                if c.size[sym]:
                    codes_arr[i, sym] = c.code[sym]
                    sizes_arr[i, sym] = c.size[sym]
        buf = np.empty(len(_native[0]) * 64 * 2 + 1024, dtype=np.uint8)
        n = _native[3](_native[0], _native[1], codes_arr, sizes_arr, buf)
        out += buf[:n].tobytes()
    else:
        bw = _BitWriter()
        codes = [c.code for c in ctxs]
        sizes = [c.size for c in ctxs]
        for ctx_id, sym, raw, sz in symbols_stream:
            bw.put(codes[ctx_id][sym], sizes[ctx_id][sym])
            if sz:
                bw.put(raw, sz)
        bw.flush()
        out += bw.buf
    out += b'\xff\xd9'
    with open(path, 'wb') as f:
        f.write(out)
    return len(out)
