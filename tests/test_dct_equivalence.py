#!/usr/bin/env python3
"""jpeg_dct 查表解码器回归测试：合成图确定性、渐进式返回 None、restart 回退不崩。"""
import hashlib, json, os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from PIL import Image
import numpy as np
import jpeg_dct

def _hash(r):
    h=hashlib.sha256()
    for c in r['comps']: h.update(np.asarray(c['blocks']).tobytes())
    return h.hexdigest()

def main():
    rng = np.random.default_rng(42)
    img = Image.fromarray((rng.random((96, 128, 3)) * 255).astype('uint8'))
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, 'rand.jpg'); img.save(p, quality=90)
        r1 = jpeg_dct.read_jpeg_dct(p); r2 = jpeg_dct.read_jpeg_dct(p)
        assert r1['width'] == 128 and r1['height'] == 96
        assert _hash(r1) == _hash(r2), 'decode not deterministic'
        assert all(len(c['blocks']) > 0 for c in r1['comps'])
        # 渐进式 -> None
        pp = os.path.join(d, 'prog.jpg'); img.save(pp, quality=90, progressive=True)
        assert jpeg_dct.read_jpeg_dct(pp) is None
        # restart marker -> 回退路径；系数必须与无 restart 的同图一致（DC 预测要按 DRI 重置）
        pr = os.path.join(d, 'rst.jpg'); img.save(pr, quality=90, restart_marker_blocks=4)
        pn = os.path.join(d, 'norst.jpg'); img.save(pn, quality=90)
        rr = jpeg_dct.read_jpeg_dct(pr); rn = jpeg_dct.read_jpeg_dct(pn)
        assert rr is not None and rr['width'] == 128
        for cr, cn in zip(rr['comps'], rn['comps']):
            assert np.array_equal(np.asarray(cr['blocks']), np.asarray(cn['blocks'])), \
                'restart 文件解出的系数与无 restart 同图不一致'
    print('dct equivalence tests passed')

if __name__ == '__main__':
    main()
