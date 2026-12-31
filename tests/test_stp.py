#!/usr/bin/env python3
"""STP 合成图保护回归：渐变合成图判合成、照片纹理判不合成、默认开关与 blend_table。"""
import inspect
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

import adaptive_engine as ae


def gradient_img(h=256, w=256):
    """平滑渐变 + 少颜色：低纹理 / 平滑梯度 / 颜色种类少。"""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    g = (xx / w * 60 + yy / h * 40).round()          # 只有 ~100 个灰度级
    return g.astype(np.uint8)


def photo_like(h=256, w=256):
    """模拟相机纹理：每像素带高频噪声 + 块内方差大。"""
    rng = np.random.default_rng(7)
    base = (np.mgrid[0:h, 0:w][0] / h * 120.0)
    return np.clip(base + rng.normal(0, 18.0, (h, w)), 0, 255).astype(np.uint8)


def main():
    assert inspect.signature(ae.compress_image).parameters["stp"].default is True, \
        "compress_image 的 stp 默认必须为 True"

    g = ae.synth_image_score(gradient_img())
    p = ae.synth_image_score(photo_like())
    assert g > ae.STP_IMG_THRESHOLD, f"渐变合成图未判合成: {g}"
    assert p <= ae.STP_IMG_THRESHOLD, f"照片纹理误判为合成: {p}"
    assert p == 0.0, f"照片纹理应归零（任一项为 0）: {p}"

    base = [16, 11, 10, 16]
    src = [1, 1, 1, 2]
    assert ae.blend_table(base, src, 0.0) == base
    assert ae.blend_table(base, src, 1.0) == src
    assert ae.blend_table(base, src, 0.5) == [8, 6, 6, 9]
    assert all(v >= 1 for v in ae.blend_table([2, 2], [0, 0], 1.0)), "量化表下限必须是 1"

    print("stp tests passed")


if __name__ == "__main__":
    main()
