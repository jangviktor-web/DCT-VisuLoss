#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""最小 baseline JPEG DCT 系数读取器（不依赖 PIL 的像素解码）。

直接读取源 JPEG 的 DCT 系数做反量化/再量化，避免从像素重算带来的二次损失。
这里把 baseline (SOF0) JPEG 的 Huffman 流解出来，得到每个 8x8 块的量化系数。

解码器为查表实现：64 位整数位缓冲 + 9 bit 主查表（长码走慢速回退），
输出与逐 bit 参考实现逐系数一致（tests/test_dct_equivalence.py 覆盖）。
带 restart marker 的文件走逐 bit 回退路径，保持原语义。
"""
import struct

ZIGZAG = [0,1,8,16,9,2,3,10,17,24,32,25,18,11,4,5,12,19,26,33,40,48,41,34,27,20,13,6,7,14,21,28,
          35,42,49,56,57,50,43,36,29,22,15,23,30,37,44,51,58,59,52,45,38,31,39,46,53,60,61,54,47,55,62,63]

_MASK64 = (1 << 64) - 1
_LUT_BITS = 9


class BitReader:
    """逐 bit 参考实现（restart marker 文件的回退路径）。"""
    def __init__(self, data, pos):
        self.d = data; self.p = pos; self.buf = 0; self.n = 0

    def _fill(self):
        # 一次取一个字节；遇填充 0x00 跳过，遇 marker 丢弃并停住
        while self.p < len(self.d):
            b = self.d[self.p]; self.p += 1
            if b == 0xFF:
                nxt = self.d[self.p] if self.p < len(self.d) else 0
                if nxt == 0x00:
                    self.p += 1
                else:
                    if 0xD0 <= nxt <= 0xD7:
                        self.p += 1
                    self.buf = 0; self.n = 0
                    return
            self.buf = (self.buf << 8) | b; self.n += 8
            return

    def bit(self):
        if self.n == 0: self._fill()
        if self.n == 0: return 0
        self.n -= 1
        return (self.buf >> self.n) & 1

    def bits(self, k):
        v = 0
        for _ in range(k): v = (v << 1) | self.bit()
        return v

    def reset(self):
        self.buf = 0; self.n = 0

    def skip_to_restart(self):
        """丢弃对齐填充位，跳到下一个 RSTn marker 之后。"""
        self.buf = 0; self.n = 0
        d = self.d
        while self.p + 1 < len(d):
            if d[self.p] == 0xFF and 0xD0 <= d[self.p + 1] <= 0xD7:
                self.p += 2
                return True
            self.p += 1
        return False


def _huff_table(counts, symbols):
    """返回 (lut, slow): lut 为 2^9 项 (symbol, length) 或 None；slow 为 {(length, code): symbol}。"""
    lut = [None] * (1 << _LUT_BITS)
    slow = {}
    code = 0; k = 0
    for length in range(1, 17):
        for _ in range(counts[length - 1]):
            sym = symbols[k]; k += 1
            if length <= _LUT_BITS:
                start = code << (_LUT_BITS - length)
                entry = (sym, length)
                for i in range(start, start + (1 << (_LUT_BITS - length))):
                    lut[i] = entry
            else:
                slow[(length, code)] = sym
            code += 1
        code <<= 1
    return lut, slow


def _decode_huff_slow(br, table):
    _, slow = table
    code = 0
    for length in range(1, 17):
        code = (code << 1) | br.bit()
        v = slow.get((length, code))
        if v is not None: return v
        # 短码不在 slow 里；回退路径只用于 restart 文件，短码需查 lut 反推
        if length <= _LUT_BITS:
            lut = table[0]
            entry = lut[code << (_LUT_BITS - length)]
            if entry is not None and entry[1] == length:
                return entry[0]
    return 0


def _extend(v, s):
    if s == 0: return 0
    return v if v >= (1 << (s - 1)) else v - (1 << s) + 1


def _has_restart(data, start):
    """扫描段内是否存在 restart marker（FFD0-FFD7，非填充字节）。"""
    i = data.find(b'\xff', start)
    while i != -1 and i + 1 < len(data):
        nxt = data[i + 1]
        if 0xD0 <= nxt <= 0xD7:
            return True
        if nxt == 0x00:
            i = data.find(b'\xff', i + 2)
        elif nxt == 0xFF:
            i = data.find(b'\xff', i + 1)
        else:
            return False  # 其它 marker = 扫描结束
    return False


def read_jpeg_dct(path):
    """返回 dict: width, height, comps=[{id,h,v,tq,blocks(list of 8x8 int list, raster)}], qtables{id: [64 nat]}

    只支持 baseline (SOF0)。progressive / 其它返回 None。
    """
    data = open(path, 'rb').read()
    assert data[:2] == b'\xff\xd8'
    p = 2
    qtables = {}; huff = {}; huff_raw = {}; comps = None; w = h = 0; ri = 0
    while p < len(data):
        if data[p] != 0xFF: p += 1; continue
        m = data[p + 1]; p += 2
        if m in (0xD8, 0xD9, 0x01) or 0xD0 <= m <= 0xD7: continue
        ln = struct.unpack_from('>H', data, p)[0]
        seg = data[p + 2:p + ln]; p += ln
        if m == 0xDB:  # DQT
            i = 0
            while i < len(seg):
                pq = seg[i] >> 4; tq = seg[i] & 15; i += 1
                tbl = [0] * 64
                for k in range(64):
                    tbl[k] = seg[i] if pq == 0 else struct.unpack_from('>H', seg, i)[0]
                    i += 1 if pq == 0 else 2
                qtables[tq] = tbl
        elif m == 0xC4:  # DHT
            i = 0
            while i < len(seg):
                tc = seg[i] >> 4; th = seg[i] & 15; i += 1
                counts = list(seg[i:i + 16]); i += 16
                nsym = sum(counts)
                symbols = list(seg[i:i + nsym]); i += nsym
                huff[(tc, th)] = _huff_table(counts, symbols)
                huff_raw[(tc, th)] = (counts, symbols)
        elif m in (0xC0, 0xC1):  # SOF0/1 baseline
            h, w = struct.unpack_from('>HH', seg, 1)
            nc = seg[5]
            comps = []
            for c in range(nc):
                cid = seg[6 + c * 3]; hv = seg[7 + c * 3]; tq = seg[8 + c * 3]
                comps.append({'id': cid, 'h': hv >> 4, 'v': hv & 15, 'tq': tq, 'blocks': []})
        elif m == 0xC2:
            return None  # progressive 不支持
        elif m == 0xDD:  # DRI：restart 间隔（MCU 数）
            ri = struct.unpack_from('>H', seg, 0)[0] if len(seg) >= 2 else 0
        elif m == 0xDA:  # SOS
            ns = seg[0]
            sel = {}
            for c in range(ns):
                cs = seg[1 + c * 2]; td = seg[2 + c * 2] >> 4; ta = seg[2 + c * 2] & 15
                sel[cs] = (td, ta)
            break
    if comps is None: return None

    hmax = max(c['h'] for c in comps); vmax = max(c['v'] for c in comps)
    mcux = (w + 8 * hmax - 1) // (8 * hmax)
    mcuy = (h + 8 * vmax - 1) // (8 * vmax)
    preds = {c['id']: 0 for c in comps}
    # 块按分量光栅序存放（MCU 交织序在解码时散射回网格位置）
    for c in comps:
        c['bw'] = mcux * c['h']
        c['bh'] = mcuy * c['v']
        c['blocks'] = [None] * (c['bw'] * c['bh'])

    # 可选原生解码（numba）：公式/语义与查表路径一致，无 restart 时启用
    if len(comps) == 3 and not _has_restart(data, p):
        try:
            import numpy as _np
            from native_kernels import HAVE_NUMBA, decode_scan_native
            if HAVE_NUMBA:
                def _tab_arrays(tc):
                    ids = sorted({sel[c['id']][tc] for c in comps})
                    remap = {old: i for i, old in enumerate(ids)}
                    counts = _np.zeros((len(ids), 16), dtype=_np.int64)
                    symbols = _np.zeros((len(ids), 256), dtype=_np.int64)
                    mincode = _np.zeros((len(ids), 16), dtype=_np.int64)
                    maxcode = _np.full((len(ids), 16), -1, dtype=_np.int64)
                    valptr = _np.zeros((len(ids), 16), dtype=_np.int64)
                    for old in ids:
                        i = remap[old]
                        cnt, sym = huff_raw[(tc, old)]
                        counts[i] = cnt
                        symbols[i, :len(sym)] = sym
                        code = 0; k = 0
                        for length in range(16):
                            if cnt[length]:
                                valptr[i, length] = k
                                mincode[i, length] = code
                                code += cnt[length]
                                maxcode[i, length] = code - 1
                                k += cnt[length]
                            code <<= 1
                    return (counts, symbols, mincode, maxcode, valptr), remap
                dc_tabs, dc_remap = _tab_arrays(0)
                ac_tabs, ac_remap = _tab_arrays(1)
                outs = [_np.zeros((c['bw'] * c['bh'], 64), dtype=_np.int64) for c in comps]
                decode_scan_native(
                    _np.frombuffer(data[p:], dtype=_np.uint8).copy(),
                    *dc_tabs, *ac_tabs,
                    _np.array([c['h'] for c in comps], dtype=_np.int64),
                    _np.array([c['v'] for c in comps], dtype=_np.int64),
                    _np.array([dc_remap[sel[c['id']][0]] for c in comps], dtype=_np.int64),
                    _np.array([ac_remap[sel[c['id']][1]] for c in comps], dtype=_np.int64),
                    _np.array([c['bw'] for c in comps], dtype=_np.int64),
                    mcux, mcuy, outs[0], outs[1], outs[2])
                for c, out in zip(comps, outs):
                    c['blocks'] = out  # ndarray (N,64)，引擎按行索引兼容
                return {'width': w, 'height': h, 'comps': comps, 'qtables': qtables}
        except Exception:
            pass

    if _has_restart(data, p):
        br = BitReader(data, p)
        mcu_i = 0
        for my in range(mcuy):
            for mx in range(mcux):
                # restart 间隔到了：丢弃对齐填充位 + 跳过 RSTn + 清 DC 预测
                if ri and mcu_i and mcu_i % ri == 0:
                    br.skip_to_restart()
                    for _k in preds:
                        preds[_k] = 0
                mcu_i += 1
                for c in comps:
                    td, ta = sel[c['id']]
                    dct = huff.get((0, td)); act = huff.get((1, ta))
                    for by in range(c['v']):
                        for bx in range(c['h']):
                            blk = [0] * 64
                            s = _decode_huff_slow(br, dct)
                            diff = _extend(br.bits(s), s) if s else 0
                            preds[c['id']] += diff
                            blk[0] = preds[c['id']]
                            k = 1
                            while k < 64:
                                rs = _decode_huff_slow(br, act)
                                r = rs >> 4; s2 = rs & 15
                                if s2 == 0:
                                    if r == 15: k += 16; continue
                                    break
                                k += r
                                if k >= 64: break
                                blk[k] = _extend(br.bits(s2), s2)
                                k += 1
                            c['blocks'][(my * c['v'] + by) * c['bw'] + (mx * c['h'] + bx)] = blk
        return {'width': w, 'height': h, 'comps': comps, 'qtables': qtables}

    # 快速路径：64 位位缓冲（左对齐）+ 9 bit 查表
    buf = 0; nbits = 0; pos = p; dlen = len(data)

    def refill():
        nonlocal buf, nbits, pos
        while nbits <= 56 and pos < dlen:
            b = data[pos]; pos += 1
            if b == 0xFF:
                nxt = data[pos] if pos < dlen else 0
                if nxt == 0x00:
                    pos += 1
                elif nxt == 0xFF:
                    continue
                else:
                    pos = dlen  # 扫描结束 marker
                    break
            buf |= b << (56 - nbits)
            nbits += 8

    def decode(table):
        nonlocal buf, nbits
        if nbits < 16:
            refill()
        entry = table[0][buf >> (64 - _LUT_BITS)]
        if entry is not None:
            sym, length = entry
            buf = (buf << length) & _MASK64
            nbits -= length
            return sym
        # 长码慢速回退：逐 bit 累积
        slow = table[1]
        code = 0
        for length in range(1, 17):
            if nbits == 0:
                refill()
                if nbits == 0:
                    return 0
            code = (code << 1) | (buf >> 63)
            buf = (buf << 1) & _MASK64
            nbits -= 1
            if length > _LUT_BITS:
                v = slow.get((length, code))
                if v is not None:
                    return v
        return 0

    def bits(k):
        nonlocal buf, nbits
        if nbits < k:
            refill()
        v = buf >> (64 - k)
        buf = (buf << k) & _MASK64
        nbits -= k
        return v

    for my in range(mcuy):
        for mx in range(mcux):
            for c in comps:
                td, ta = sel[c['id']]
                dct = huff.get((0, td)); act = huff.get((1, ta))
                cid = c['id']; blocks = c['blocks']
                for by in range(c['v']):
                    for bx in range(c['h']):
                        blk = [0] * 64
                        s = decode(dct)
                        if s:
                            v = bits(s)
                            preds[cid] += v if v >= (1 << (s - 1)) else v - (1 << s) + 1
                        blk[0] = preds[cid]
                        k = 1
                        while k < 64:
                            rs = decode(act)
                            r = rs >> 4; s2 = rs & 15
                            if s2 == 0:
                                if r == 15: k += 16; continue
                                break
                            k += r
                            if k >= 64: break
                            v = bits(s2)
                            blk[k] = v if v >= (1 << (s2 - 1)) else v - (1 << s2) + 1
                            k += 1
                        blocks[(my * c['v'] + by) * c['bw'] + (mx * c['h'] + bx)] = blk
    return {'width': w, 'height': h, 'comps': comps, 'qtables': qtables}


if __name__ == '__main__':
    import sys
    r = read_jpeg_dct(sys.argv[1])
    print('size', r['width'], r['height'], 'comps', [(c['id'], c['h'], c['v'], len(c['blocks'])) for c in r['comps']])
    print('q0', r['qtables'][0][:16])
    print('first block DC', r['comps'][0]['blocks'][0][0])
