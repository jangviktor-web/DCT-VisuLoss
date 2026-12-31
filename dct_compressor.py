#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
DCT视觉无损图像压缩工具 v1.0
================================================
原理: 利用人眼对高频细节不敏感的特性，通过优化JPEG量化表，
      在保持视觉质量几乎不变的前提下，大幅减小文件体积。

核心技术:
  1. DCT (离散余弦变换) - 将8x8像素块从空间域转到频率域
  2. 感知量化 - 根据人眼视觉敏感度曲线定制量化矩阵
  3. 色度子采样 - 4:2:0色度抽样，利用人眼对色彩分辨率低的特性
  4. 熵编码 - Huffman编码进一步压缩数据

作者: DCT VisuLoss
版本: 1.0
"""

import os
import sys
import math
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk, ImageFilter, ImageOps
import numpy as np
from pathlib import Path
import time
import json


# ============================================================
#  DCT 压缩引擎
# ============================================================

def _psnr_chunked(img_a, img_b):
    """分行计算 PSNR，避免大图整幅 float64 数组爆内存。"""
    a = img_a.convert('RGB'); b = img_b.convert('RGB')
    mh = min(a.height, b.height); mw = min(a.width, b.width)
    sse = 0.0
    for y0 in range(0, mh, 256):
        y1 = min(y0 + 256, mh)
        da = np.asarray(a.crop((0, y0, mw, y1)), dtype=np.float32)
        db = np.asarray(b.crop((0, y0, mw, y1)), dtype=np.float32)
        sse += float(np.sum((da - db) ** 2, dtype=np.float64))
    mse = sse / (mh * mw * 3)
    return 10 * math.log10(255.0 ** 2 / mse) if mse > 0 else float('inf')

class DCTCompressor:
    """基于DCT的图像感知压缩引擎"""

    # JPEG标准亮度量化表 (质量95)
    LUMINANCE_Q95 = np.array([
        [2, 1, 1, 2, 2, 4, 5, 6],
        [1, 1, 2, 2, 3, 5, 6, 5],
        [1, 1, 2, 2, 3, 5, 6, 5],
        [1, 1, 2, 3, 4, 6, 7, 6],
        [1, 2, 3, 4, 5, 7, 7, 6],
        [2, 3, 4, 5, 6, 7, 8, 7],
        [3, 5, 6, 6, 7, 8, 9, 8],
        [4, 6, 6, 7, 8, 9, 9, 9],
    ], dtype=np.float64)

    # JPEG标准亮度量化表 (质量50, ISO参考)
    LUMINANCE_Q50 = np.array([
        [16, 11, 10, 16, 24, 40, 51, 61],
        [12, 12, 14, 19, 26, 58, 60, 55],
        [14, 13, 16, 24, 40, 57, 69, 56],
        [14, 17, 22, 29, 51, 87, 80, 62],
        [18, 22, 37, 56, 68, 109, 103, 77],
        [24, 35, 55, 64, 81, 104, 113, 92],
        [49, 64, 78, 87, 103, 121, 120, 101],
        [72, 92, 95, 98, 112, 100, 103, 99],
    ], dtype=np.float64)

    # JPEG标准色度量化表 (质量50)
    CHROMINANCE_Q50 = np.array([
        [17, 18, 24, 47, 99, 99, 99, 99],
        [18, 21, 26, 66, 99, 99, 99, 99],
        [24, 26, 56, 99, 99, 99, 99, 99],
        [47, 66, 99, 99, 99, 99, 99, 99],
        [99, 99, 99, 99, 99, 99, 99, 99],
        [99, 99, 99, 99, 99, 99, 99, 99],
        [99, 99, 99, 99, 99, 99, 99, 99],
        [99, 99, 99, 99, 99, 99, 99, 99],
    ], dtype=np.float64)

    def __init__(self):
        """初始化压缩引擎"""
        self.dct_cache = {}
        self._init_dct_basis()

    def _init_dct_basis(self):
        """初始化DCT基函数 (用于手动DCT计算)"""
        self.dct_basis = np.zeros((8, 8))
        for i in range(8):
            for j in range(8):
                if i == 0:
                    ci = 1.0 / math.sqrt(2)
                else:
                    ci = 1.0
                self.dct_basis[i, j] = ci * math.cos((2 * j + 1) * i * math.pi / 16)

    def quality_to_quantization(self, quality):
        """
        将质量参数(1-100)转换为量化表
        质量越高，量化值越小，保留的频率信息越多

        核心公式: Q = scale * Q50
        其中 scale = 200 - 2*Q  (当Q<50时)
              scale = (100-Q)/50 (当Q>=50时)
        """
        if quality <= 0:
            quality = 1
        if quality > 100:
            quality = 100

        if quality < 50:
            scale = 5000 / quality
        else:
            scale = 200 - 2 * quality

        # 生成亮度量化表
        lum_q = np.floor((self.LUMINANCE_Q50 * scale + 50) / 100)
        lum_q = np.clip(lum_q, 1, 255).astype(np.int32)

        # 生成色度量化表 (色度用更激进的量化，利用人眼对色彩不敏感)
        chrom_q = np.floor((self.CHROMINANCE_Q50 * scale + 50) / 100)
        chrom_q = np.clip(chrom_q, 1, 255).astype(np.int32)

        return lum_q, chrom_q

    def get_perceptual_quantization(self, quality):
        """
        生成感知优化的量化表 - 模拟001.jpg的压缩策略

        关键优化:
        1. 低频系数保留更精细的量化 (人眼敏感)
        2. 高频系数大幅量化 (人眼不敏感)
        3. 色度通道更激进量化 (人眼对色彩分辨率低)
        """
        if quality <= 0:
            quality = 1
        if quality > 100:
            quality = 100

        # 基础缩放因子
        if quality < 50:
            scale = 5000 / quality
        else:
            scale = 200 - 2 * quality

        # 感知加权: 低频保护, 高频压低
        perceptual_weight = np.array([
            [0.8, 0.8, 0.9, 1.0, 1.2, 1.5, 1.8, 2.0],
            [0.8, 0.9, 1.0, 1.1, 1.3, 1.6, 1.8, 1.8],
            [0.9, 1.0, 1.0, 1.2, 1.5, 1.7, 2.0, 1.8],
            [1.0, 1.1, 1.2, 1.4, 1.7, 2.0, 2.2, 2.0],
            [1.2, 1.3, 1.5, 1.7, 2.0, 2.2, 2.2, 2.0],
            [1.5, 1.6, 1.7, 2.0, 2.2, 2.2, 2.4, 2.2],
            [1.8, 1.8, 2.0, 2.2, 2.2, 2.4, 2.4, 2.2],
            [2.0, 1.8, 1.8, 2.0, 2.0, 2.2, 2.2, 2.0],
        ])

        # 应用感知加权
        lum_q = np.floor((self.LUMINANCE_Q50 * scale * perceptual_weight + 50) / 100)
        lum_q = np.clip(lum_q, 1, 255).astype(np.int32)

        # 色度使用更保守的感知权重 (色度本来就量化得重)
        chrom_perceptual = np.array([
            [0.6, 0.6, 0.7, 0.9, 1.2, 1.2, 1.2, 1.2],
            [0.6, 0.7, 0.8, 1.0, 1.2, 1.2, 1.2, 1.2],
            [0.7, 0.8, 1.0, 1.2, 1.2, 1.2, 1.2, 1.2],
            [0.9, 1.0, 1.2, 1.2, 1.2, 1.2, 1.2, 1.2],
            [1.2, 1.2, 1.2, 1.2, 1.2, 1.2, 1.2, 1.2],
            [1.2, 1.2, 1.2, 1.2, 1.2, 1.2, 1.2, 1.2],
            [1.2, 1.2, 1.2, 1.2, 1.2, 1.2, 1.2, 1.2],
            [1.2, 1.2, 1.2, 1.2, 1.2, 1.2, 1.2, 1.2],
        ])

        chrom_q = np.floor((self.CHROMINANCE_Q50 * scale * chrom_perceptual + 50) / 100)
        chrom_q = np.clip(chrom_q, 1, 255).astype(np.int32)

        return lum_q, chrom_q

    def compress_image(self, input_path, output_path, quality=75, use_perceptual=True,
                       mode='quality', smart_tier=0, subsampling='4:2:0',
                       skip_highly_compressed=True, keep_if_larger=True,
                       preserve_exif=True):
        """
        使用DCT感知压缩处理单张图片

        参数:
            input_path: 输入图片路径
            output_path: 输出JPEG路径
            quality: 质量参数 (1-100)
            use_perceptual: 是否使用感知优化量化表

        返回:
            dict: 压缩结果信息
        """
        # 智能模式：逐块自适应量化，不用调质量滑杆
        if mode == 'smart':
            return self._compress_smart(input_path, output_path, smart_tier,
                subsampling=subsampling,
                skip_highly_compressed=skip_highly_compressed,
                keep_if_larger=keep_if_larger, preserve_exif=preserve_exif)

        # 读取原图（按 EXIF 方向摆正，透明通道铺白底）
        _src = Image.open(input_path)
        _icc = _src.info.get('icc_profile') if preserve_exif else None
        img = ImageOps.exif_transpose(_src)
        # 用摆正后的 EXIF（方向标签已重置），避免二次旋转
        _exif = (img.getexif().tobytes() or None) if preserve_exif else None
        if img.mode in ('RGBA', 'LA', 'P'):
            img = img.convert('RGBA')
            bg = Image.new('RGB', img.size, (255, 255, 255))
            bg.paste(img, mask=img.split()[-1])
            img = bg
        else:
            img = img.convert('RGB')
        original_size = os.path.getsize(input_path)
        w, h = img.size

        # 生成量化表
        if use_perceptual:
            lum_q, chrom_q = self.get_perceptual_quantization(quality)
        else:
            lum_q, chrom_q = self.quality_to_quantization(quality)

        # 感知模式把算好的量化表真正传给编码器；标准模式走 quality 缩放
        if use_perceptual:
            img.save(output_path, 'JPEG', optimize=True, progressive=True,
                     subsampling=subsampling,
                     **({'exif': _exif} if _exif else {}),
                     **({'icc_profile': _icc} if _icc else {}),
                     qtables=[lum_q.flatten().tolist(),
                              chrom_q.flatten().tolist()])
        else:
            img.save(output_path, 'JPEG', quality=quality,
                     optimize=True, progressive=True, subsampling=subsampling,
                     **({'exif': _exif} if _exif else {}),
                     **({'icc_profile': _icc} if _icc else {}))

        compressed_size = os.path.getsize(output_path)
        kept_original = False
        if keep_if_larger and compressed_size >= original_size and \
                os.path.abspath(output_path) != os.path.abspath(input_path):
            # 压完反而更大：保留原图副本，不做无用功
            import shutil
            shutil.copyfile(input_path, output_path)
            compressed_size = original_size
            kept_original = True
        ratio = original_size / compressed_size if compressed_size > 0 else float('inf')

        # 计算PSNR (峰值信噪比)
        out_img = Image.open(output_path)
        psnr = _psnr_chunked(img.resize(out_img.size), out_img)

        return {
            'input': input_path,
            'output': output_path,
            'original_size': original_size,
            'compressed_size': compressed_size,
            'ratio': ratio,
            'reduction_pct': (1 - compressed_size / original_size) * 100 if original_size > 0 else 0,
            'psnr': psnr,
            'quality': quality,
            'mode': mode,
            'skipped': kept_original,
            'note': '压完不比原图小，保留原图' if kept_original else '',
            'dimensions': f'{w}x{h}',
            'lum_quant_avg': float(np.mean(lum_q)),
            'chrom_quant_max': int(np.max(chrom_q)),
        }

    def _compress_smart(self, input_path, output_path, tier=0,
                        subsampling='4:2:0', skip_highly_compressed=True,
                        keep_if_larger=True, preserve_exif=True):
        """智能模式：调用 adaptive_engine 逐块搜索量化强度。

        tier: 0=均衡 1=强力 2=极致（数字越大压得越狠）
        源图已高度压缩时引擎拒绝处理，此时原样复制并标记 skipped。
        """
        import shutil
        import adaptive_engine

        original_size = os.path.getsize(input_path)
        with Image.open(input_path) as im:
            w, h = ImageOps.exif_transpose(im).size

        _exif = _icc = None
        if preserve_exif:
            with Image.open(input_path) as _im:
                _icc = _im.info.get('icc_profile')
                _exif = ImageOps.exif_transpose(_im).getexif().tobytes() or None
        result = adaptive_engine.compress_image(
            input_path, output_path, quality=tier,
            subsampling=subsampling,
            skip_highly_compressed=skip_highly_compressed,
            exif=_exif, icc_profile=_icc)
        if result is None:
            import adaptive_engine as _ae
            note = ('源图已含优化标记，跳过'
                    if _ae._has_optimized_marker(input_path)
                    else '源图已高度压缩，跳过')
            shutil.copyfile(input_path, output_path)
            return {
                'input': input_path, 'output': output_path,
                'original_size': original_size,
                'compressed_size': original_size,
                'ratio': 1.0, 'reduction_pct': 0.0, 'psnr': float('inf'),
                'quality': None, 'mode': 'smart', 'skipped': True,
                'dimensions': f'{w}x{h}',
                'note': note,
            }

        aqf_map, _q_final = result
        compressed_size = os.path.getsize(output_path)
        kept_original = keep_if_larger and compressed_size >= original_size
        if kept_original:
            shutil.copyfile(input_path, output_path)
            compressed_size = original_size

        ref = ImageOps.exif_transpose(Image.open(input_path))
        if ref.mode in ('RGBA', 'LA', 'P'):
            rgba = ref.convert('RGBA')
            bg = Image.new('RGB', rgba.size, (255, 255, 255))
            bg.paste(rgba, mask=rgba.split()[-1])
            ref = bg
        psnr = _psnr_chunked(ref, Image.open(output_path))

        return {
            'input': input_path, 'output': output_path,
            'original_size': original_size,
            'compressed_size': compressed_size,
            'ratio': original_size / compressed_size if compressed_size else float('inf'),
            'reduction_pct': (1 - compressed_size / original_size) * 100,
            'psnr': psnr, 'quality': None, 'mode': 'smart',
            'skipped': kept_original, 'dimensions': f'{w}x{h}',
            'note': '压完不比原图小，保留原图' if kept_original else '',
            'aqf_map': aqf_map,
            'aqf_max': float(aqf_map.max()),
            'aqf_mean': float(aqf_map.mean()),
        }

    @staticmethod
    def save_aqf_heatmap(aqf_map, output_path, scale=16):
        """把逐块量化强度画成热力图 PNG（越红压得越狠），方便看算法在想什么。"""
        m = np.asarray(aqf_map, dtype=float)
        lo, hi = float(m.min()), float(m.max())
        t = (m - lo) / (hi - lo) if hi > lo else np.zeros_like(m)
        # 蓝 -> 青 -> 黄 -> 红
        stops = np.array([[40, 80, 200], [40, 200, 200],
                          [240, 220, 80], [220, 60, 40]], dtype=float)
        pos = t * (len(stops) - 1)
        idx = np.minimum(pos.astype(int), len(stops) - 2)
        frac = (pos - idx)[..., None]
        rgb = (stops[idx] * (1 - frac) + stops[idx + 1] * frac).astype(np.uint8)
        img = Image.fromarray(rgb).resize(
            (rgb.shape[1] * scale, rgb.shape[0] * scale), Image.NEAREST)
        img.save(output_path)
        return output_path

    def batch_compress(self, input_paths, output_dir, quality=75,
                       use_perceptual=True, callback=None,
                       mode='quality', smart_tier=0):
        """
        批量压缩图片

        参数:
            input_paths: 输入图片路径列表
            output_dir: 输出目录
            quality: 质量参数
            use_perceptual: 是否使用感知优化
            callback: 进度回调函数 callback(current, total, result)

        返回:
            list: 压缩结果列表
        """
        os.makedirs(output_dir, exist_ok=True)
        results = []

        for i, path in enumerate(input_paths):
            try:
                filename = Path(path).stem + '_compressed.jpg'
                output_path = os.path.join(output_dir, filename)
                result = self.compress_image(path, output_path, quality,
                                             use_perceptual, mode=mode,
                                             smart_tier=smart_tier)
                results.append(result)
                if callback:
                    callback(i + 1, len(input_paths), result)
            except Exception as e:
                results.append({'error': str(e), 'input': path})
                if callback:
                    callback(i + 1, len(input_paths), {'error': str(e)})

        return results

    def compare_quantization_tables(self, quality):
        """展示不同模式下的量化表对比"""
        lum_std, chrom_std = self.quality_to_quantization(quality)
        lum_perc, chrom_perc = self.get_perceptual_quantization(quality)

        return {
            'standard_luminance': lum_std.tolist(),
            'standard_chrominance': chrom_std.tolist(),
            'perceptual_luminance': lum_perc.tolist(),
            'perceptual_chrominance': chrom_perc.tolist(),
        }


# ============================================================
#  GUI 应用程序
# ============================================================

class DCTCompressorApp:
    """DCT感知压缩器图形界面"""

    VERSION = "0.0.2"

    def __init__(self):
        self.root = tk.Tk()
        self.root.title(f"DCT VisuLoss v{self.VERSION}")
        self.root.geometry("1100x750")
        self.root.minsize(900, 600)

        # 设置主题色
        self.bg_color = "#1e1e2e"
        self.fg_color = "#cdd6f4"
        self.accent_color = "#89b4fa"
        self.success_color = "#a6e3a1"
        self.warning_color = "#f9e2af"
        self.error_color = "#f38ba8"
        self.surface_color = "#313244"
        self.surface2_color = "#45475a"

        self.root.configure(bg=self.bg_color)

        # 压缩引擎
        self.compressor = DCTCompressor()

        # 状态变量
        self.file_paths = []
        self.output_dir = ""
        self.quality_var = tk.IntVar(value=75)
        self.perceptual_var = tk.BooleanVar(value=True)
        self.mode_var = tk.StringVar(value='smart')
        self.tier_var = tk.IntVar(value=0)
        self.progress_var = tk.DoubleVar(value=0)
        self.is_processing = False

        # 设置样式
        self._setup_styles()

        # 创建界面
        self._create_widgets()

        # 居中窗口
        self._center_window()

    def _setup_styles(self):
        """配置ttk样式"""
        style = ttk.Style()
        style.theme_use('clam')

        # 配置颜色
        style.configure('TFrame', background=self.bg_color)
        style.configure('TLabel', background=self.bg_color, foreground=self.fg_color,
                        font=('Microsoft YaHei UI', 10))
        style.configure('Title.TLabel', font=('Microsoft YaHei UI', 16, 'bold'),
                        foreground=self.accent_color)
        style.configure('Subtitle.TLabel', font=('Microsoft YaHei UI', 11),
                        foreground=self.surface2_color)
        style.configure('Info.TLabel', font=('Consolas', 9), foreground=self.fg_color)
        style.configure('Success.TLabel', foreground=self.success_color,
                        font=('Microsoft YaHei UI', 10, 'bold'))
        style.configure('Warning.TLabel', foreground=self.warning_color,
                        font=('Microsoft YaHei UI', 10))

        # 按钮样式
        style.configure('Accent.TButton', font=('Microsoft YaHei UI', 10, 'bold'),
                        background=self.accent_color, foreground=self.bg_color)
        style.map('Accent.TButton',
                  background=[('active', '#74c7ec'), ('pressed', '#585b70')])

        style.configure('TButton', font=('Microsoft YaHei UI', 10),
                        background=self.surface_color, foreground=self.fg_color)
        style.map('TButton',
                  background=[('active', self.surface2_color), ('pressed', '#585b70')])

        # 进度条样式
        style.configure('Custom.Horizontal.TProgressbar',
                        troughcolor=self.surface_color,
                        background=self.accent_color,
                        thickness=8)

        # Checkbutton样式
        style.configure('TCheckbutton', background=self.bg_color, foreground=self.fg_color,
                        font=('Microsoft YaHei UI', 10))

    def _center_window(self):
        """窗口居中"""
        self.root.update_idletasks()
        w = self.root.winfo_width()
        h = self.root.winfo_height()
        x = (self.root.winfo_screenwidth() // 2) - (w // 2)
        y = (self.root.winfo_screenheight() // 2) - (h // 2)
        self.root.geometry(f'{w}x{h}+{x}+{y}')

    def _create_widgets(self):
        """创建主界面组件"""
        # 主容器
        main_frame = ttk.Frame(self.root, padding=20)
        main_frame.pack(fill=tk.BOTH, expand=True)

        # ---- 标题栏 ----
        title_frame = ttk.Frame(main_frame)
        title_frame.pack(fill=tk.X, pady=(0, 15))

        ttk.Label(title_frame, text="DCT VisuLoss",
                  style='Title.TLabel').pack(side=tk.LEFT)
        ttk.Label(title_frame,
                  text="视觉无损图像压缩 | Visually Lossless Compression",
                  style='Subtitle.TLabel').pack(side=tk.LEFT, padx=(15, 0), pady=(5, 0))

        ttk.Label(title_frame, text=f"v{self.VERSION}",
                  style='Subtitle.TLabel').pack(side=tk.RIGHT, pady=(5, 0))

        # ---- 分隔线 ----
        sep = ttk.Separator(main_frame, orient='horizontal')
        sep.pack(fill=tk.X, pady=(0, 15))

        # ---- 内容区域 (左右布局) ----
        content_frame = ttk.Frame(main_frame)
        content_frame.pack(fill=tk.BOTH, expand=True)

        # 左侧面板 - 文件和设置
        left_panel = ttk.Frame(content_frame, width=380)
        left_panel.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 15))
        left_panel.pack_propagate(False)

        self._create_file_panel(left_panel)
        self._create_settings_panel(left_panel)
        self._create_action_panel(left_panel)

        # 右侧面板 - 结果预览
        right_panel = ttk.Frame(content_frame)
        right_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self._create_result_panel(right_panel)

    def _create_file_panel(self, parent):
        """文件选择面板"""
        # 文件区标题
        file_frame = tk.LabelFrame(parent, text="  文件选择  ", bg=self.bg_color,
                                    fg=self.accent_color, font=('Microsoft YaHei UI', 10, 'bold'),
                                    bd=1, relief=tk.GROOVE, padx=10, pady=10)
        file_frame.pack(fill=tk.X, pady=(0, 10))

        btn_frame = ttk.Frame(file_frame)
        btn_frame.pack(fill=tk.X, pady=(0, 8))

        ttk.Button(btn_frame, text="选择图片", command=self._select_files,
                   width=14).pack(side=tk.LEFT, padx=(0, 5))
        ttk.Button(btn_frame, text="选择文件夹", command=self._select_folder,
                   width=14).pack(side=tk.LEFT, padx=(0, 5))
        ttk.Button(btn_frame, text="清空", command=self._clear_files,
                   width=8).pack(side=tk.RIGHT)

        # 文件列表
        list_frame = tk.Frame(file_frame, bg=self.surface_color, bd=1, relief=tk.FLAT)
        list_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 5))

        self.file_listbox = tk.Listbox(list_frame, bg=self.surface_color,
                                        fg=self.fg_color, selectbackground=self.accent_color,
                                        selectforeground=self.bg_color,
                                        font=('Consolas', 9), height=6,
                                        borderwidth=0, highlightthickness=0)
        scrollbar = ttk.Scrollbar(list_frame, command=self.file_listbox.yview)
        self.file_listbox.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.file_listbox.pack(fill=tk.BOTH, expand=True)

        # 文件信息
        self.file_info_label = ttk.Label(file_frame, text="未选择文件",
                                          style='Info.TLabel')
        self.file_info_label.pack(anchor=tk.W)

        # 输出目录
        out_frame = ttk.Frame(file_frame)
        out_frame.pack(fill=tk.X, pady=(8, 0))

        ttk.Label(out_frame, text="输出目录:", style='Info.TLabel').pack(side=tk.LEFT)
        self.output_label = ttk.Label(out_frame, text="与源文件相同",
                                       style='Info.TLabel', foreground=self.warning_color)
        self.output_label.pack(side=tk.LEFT, padx=(5, 0))

        ttk.Button(out_frame, text="更改", command=self._select_output_dir,
                   width=6).pack(side=tk.RIGHT)

    def _create_settings_panel(self, parent):
        """压缩设置面板"""
        settings_frame = tk.LabelFrame(parent, text="  压缩设置  ", bg=self.bg_color,
                                        fg=self.accent_color, font=('Microsoft YaHei UI', 10, 'bold'),
                                        bd=1, relief=tk.GROOVE, padx=10, pady=10)
        settings_frame.pack(fill=tk.X, pady=(0, 10))

        # 模式切换：智能（逐块自适应）/ 质量滑杆
        mode_frame = ttk.Frame(settings_frame)
        mode_frame.pack(fill=tk.X, pady=(0, 8))
        ttk.Label(mode_frame, text="压缩模式:").pack(side=tk.LEFT)
        ttk.Radiobutton(mode_frame, text="智能模式 (推荐)",
                        variable=self.mode_var, value='smart',
                        command=self._on_mode_change).pack(side=tk.LEFT, padx=(10, 0))
        ttk.Radiobutton(mode_frame, text="质量模式",
                        variable=self.mode_var, value='quality',
                        command=self._on_mode_change).pack(side=tk.LEFT, padx=(10, 0))

        tier_frame = ttk.Frame(settings_frame)
        tier_frame.pack(fill=tk.X, pady=(0, 8))
        ttk.Label(tier_frame, text="智能档位:").pack(side=tk.LEFT)
        for val, label in [(0, "均衡"), (1, "强力"), (2, "极致")]:
            ttk.Radiobutton(tier_frame, text=label, variable=self.tier_var,
                            value=val).pack(side=tk.LEFT, padx=(10, 0))

        # 质量滑块
        quality_frame = ttk.Frame(settings_frame)
        quality_frame.pack(fill=tk.X, pady=(0, 8))

        ttk.Label(quality_frame, text="压缩质量:").pack(side=tk.LEFT)

        self.quality_label = tk.Label(quality_frame, text="75",
                                       bg=self.bg_color, fg=self.accent_color,
                                       font=('Consolas', 14, 'bold'))
        self.quality_label.pack(side=tk.RIGHT)

        self.quality_scale = ttk.Scale(quality_frame, from_=1, to=100,
                                        variable=self.quality_var, orient=tk.HORIZONTAL,
                                        command=self._on_quality_change)
        self.quality_scale.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(10, 10))

        # 质量描述
        self.quality_desc = ttk.Label(settings_frame, text="高质量 | 文件较大",
                                       style='Info.TLabel', foreground=self.warning_color)
        self.quality_desc.pack(anchor=tk.W, pady=(0, 5))

        # 感知优化开关
        perc_frame = ttk.Frame(settings_frame)
        perc_frame.pack(fill=tk.X, pady=(5, 0))

        ttk.Checkbutton(perc_frame, text="感知优化量化 (推荐)",
                        variable=self.perceptual_var,
                        command=self._on_perceptual_change).pack(side=tk.LEFT)

        # 预估信息
        self.estimate_frame = tk.Frame(settings_frame, bg=self.surface_color,
                                        bd=1, relief=tk.FLAT)
        self.estimate_frame.pack(fill=tk.X, pady=(10, 0))

        est_inner = ttk.Frame(self.estimate_frame)
        est_inner.pack(padx=8, pady=6, fill=tk.X)

        ttk.Label(est_inner, text="预估压缩效果:", style='Info.TLabel').pack(anchor=tk.W)

        self.estimate_labels = {}
        for key, text in [("ratio", "压缩率:"), ("savings", "节省空间:"),
                          ("size", "预估大小:")]:
            row = ttk.Frame(est_inner)
            row.pack(fill=tk.X, pady=1)
            ttk.Label(row, text=text, style='Info.TLabel').pack(side=tk.LEFT)
            lbl = ttk.Label(row, text="--", style='Info.TLabel',
                           foreground=self.success_color)
            lbl.pack(side=tk.RIGHT)
            self.estimate_labels[key] = lbl

    def _create_action_panel(self, parent):
        """操作按钮面板"""
        action_frame = tk.Frame(parent, bg=self.bg_color)
        action_frame.pack(fill=tk.X, pady=(0, 10))

        # 进度条
        self.progress_bar = ttk.Progressbar(action_frame, variable=self.progress_var,
                                             maximum=100, mode='determinate',
                                             style='Custom.Horizontal.TProgressbar')
        self.progress_bar.pack(fill=tk.X, pady=(0, 8))

        # 状态文字
        self.status_label = ttk.Label(action_frame, text="就绪", style='Info.TLabel')
        self.status_label.pack(anchor=tk.W, pady=(0, 8))

        # 按钮
        btn_frame = ttk.Frame(action_frame)
        btn_frame.pack(fill=tk.X)

        self.compress_btn = ttk.Button(btn_frame, text="开始压缩",
                                        command=self._start_compress,
                                        style='Accent.TButton', width=20)
        self.compress_btn.pack(side=tk.LEFT, padx=(0, 10))

        ttk.Button(btn_frame, text="打开输出目录",
                   command=self._open_output, width=14).pack(side=tk.RIGHT)

    def _create_result_panel(self, parent):
        """结果展示面板"""
        result_frame = tk.LabelFrame(parent, text="  压缩结果  ", bg=self.bg_color,
                                      fg=self.accent_color, font=('Microsoft YaHei UI', 10, 'bold'),
                                      bd=1, relief=tk.GROOVE, padx=10, pady=10)
        result_frame.pack(fill=tk.BOTH, expand=True)

        # 结果文本区
        text_frame = tk.Frame(result_frame, bg=self.surface_color, bd=1, relief=tk.FLAT)
        text_frame.pack(fill=tk.BOTH, expand=True)

        self.result_text = tk.Text(text_frame, bg=self.surface_color, fg=self.fg_color,
                                    font=('Consolas', 10), wrap=tk.WORD, borderwidth=0,
                                    highlightthickness=0, padx=10, pady=10,
                                    insertbackground=self.fg_color)
        text_scrollbar = ttk.Scrollbar(text_frame, command=self.result_text.yview)
        self.result_text.configure(yscrollcommand=text_scrollbar.set)
        text_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.result_text.pack(fill=tk.BOTH, expand=True)

        # 配置文本标签
        self.result_text.tag_configure('title', foreground=self.accent_color,
                                        font=('Microsoft YaHei UI', 12, 'bold'))
        self.result_text.tag_configure('subtitle', foreground=self.fg_color,
                                        font=('Microsoft YaHei UI', 10, 'bold'))
        self.result_text.tag_configure('success', foreground=self.success_color)
        self.result_text.tag_configure('warning', foreground=self.warning_color)
        self.result_text.tag_configure('error', foreground=self.error_color)
        self.result_text.tag_configure('info', foreground=self.fg_color)
        self.result_text.tag_configure('dim', foreground=self.surface2_color)
        self.result_text.tag_configure('highlight', foreground=self.accent_color,
                                        font=('Consolas', 10, 'bold'))

        # 初始显示说明
        self._show_welcome()

    def _show_welcome(self):
        """显示欢迎信息"""
        self.result_text.delete(1.0, tk.END)

        welcome = """
DCT视觉无损图像压缩工具
========================================

核心原理
--------
本工具基于 JPEG 标准的 DCT (离散余弦变换) 压缩原理:

1. 颜色空间转换: RGB → YCbCr
   将亮度(Y)和色度(Cb/Cr)分离,
   人眼对亮度敏感、对色彩不敏感

2. 色度子采样: 4:2:0
   色度通道降采样50%, 人眼几乎无法察觉

3. DCT 变换: 8×8像素块 → 频率系数
   低频=大面积色块, 高频=精细纹理

4. 感知量化 (核心创新)
   根据人眼视觉敏感度曲线定制量化矩阵:
   - 低频系数: 精细量化 (保留)
   - 高频系数: 粗糙量化 (丢弃)

5. Huffman 熵编码
   进一步无损压缩量化后的数据

智能模式 (v2 新增, 默认)
-----------------------------------
不再全图用同一个质量: 把照片切成小块逐块打分
(块PSNR / 块边界跳变 / 亮度均值比),
搜索刚好看不出损失的最强量化。
纹理区压得狠, 天空、肤色等平坦区自动保守;
已经高度压缩的图会自动跳过, 不越压越糊。

使用方法
--------
1. 选择图片文件或文件夹
2. 智能模式选档位 (均衡/强力/极致), 或切到质量模式拉滑杆
3. 点击"开始压缩"
4. 查看压缩结果和节省空间

""".strip()

        self.result_text.insert(tk.END, welcome, 'info')

    # ---- 事件处理 ----

    def _select_files(self):
        """选择图片文件"""
        files = filedialog.askopenfilenames(
            title="选择图片文件",
            filetypes=[
                ("图片文件", "*.jpg *.jpeg *.png *.bmp *.tiff *.webp"),
                ("JPEG文件", "*.jpg *.jpeg"),
                ("PNG文件", "*.png"),
                ("所有文件", "*.*"),
            ]
        )
        if files:
            for f in files:
                if f not in self.file_paths:
                    self.file_paths.append(f)
            self._update_file_list()

    def _select_folder(self):
        """选择文件夹"""
        folder = filedialog.askdirectory(title="选择图片文件夹")
        if folder:
            extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
            for f in os.listdir(folder):
                if Path(f).suffix.lower() in extensions:
                    self.file_paths.append(os.path.join(folder, f))
            self._update_file_list()

    def _clear_files(self):
        """清空文件列表"""
        self.file_paths.clear()
        self._update_file_list()

    def _select_output_dir(self):
        """选择输出目录"""
        folder = filedialog.askdirectory(title="选择输出目录")
        if folder:
            self.output_dir = folder
            self.output_label.config(text=folder, foreground=self.success_color)

    def _on_mode_change(self):
        smart = self.mode_var.get() == 'smart'
        state = 'disabled' if smart else 'normal'
        self.quality_scale.config(state=state)
        if smart:
            self.quality_desc.config(text="智能模式: 逐块自动找刚好看不出损失的量化强度")
        else:
            self._on_quality_change(self.quality_var.get())

    def _on_quality_change(self, value):
        """质量滑块变化"""
        q = int(float(value))
        self.quality_label.config(text=str(q))

        # 更新描述
        if q >= 90:
            desc = "极高视觉质量 | 文件较大"
        elif q >= 75:
            desc = "高质量 | 推荐日常使用"
        elif q >= 60:
            desc = "中等质量 | 文件显著减小"
        elif q >= 40:
            desc = "较低质量 | 文件大幅减小"
        else:
            desc = "低质量 | 极致压缩"

        self.quality_desc.config(text=desc)

        # 更新预估
        self._update_estimate()

    def _on_perceptual_change(self):
        """感知优化开关变化"""
        self._update_estimate()

    def _update_estimate(self):
        """更新压缩预估"""
        if not self.file_paths:
            for lbl in self.estimate_labels.values():
                lbl.config(text="--")
            return

        q = self.quality_var.get()
        use_perc = self.perceptual_var.get()

        total_orig = sum(os.path.getsize(f) for f in self.file_paths)

        if self.mode_var.get() == 'smart':
            est_ratio = {0: 3.0, 1: 4.0, 2: 5.5}[self.tier_var.get()]
        else:
            # 经验曲线: 质量 -> 大致压缩倍数 (粗估, 实际取决于图片内容)
            points = [(20, 9.0), (40, 6.0), (60, 4.0), (75, 2.8),
                      (85, 2.0), (92, 1.5), (100, 1.1)]
            est_ratio = points[-1][1]
            for (q0, r0), (q1, r1) in zip(points, points[1:]):
                if q0 <= q <= q1:
                    est_ratio = r0 + (r1 - r0) * (q - q0) / (q1 - q0)
                    break
            if use_perc:
                est_ratio *= 1.1

        est_compressed = total_orig / est_ratio
        savings = (1 - est_compressed / total_orig) * 100

        self.estimate_labels["ratio"].config(text=f"~{est_ratio:.1f}x")
        self.estimate_labels["savings"].config(text=f"~{savings:.0f}%")
        self.estimate_labels["size"].config(text=self._format_size(est_compressed))

    def _update_file_list(self):
        """更新文件列表显示"""
        self.file_listbox.delete(0, tk.END)
        for path in self.file_paths:
            name = os.path.basename(path)
            size = self._format_size(os.path.getsize(path))
            self.file_listbox.insert(tk.END, f"{name}  ({size})")

        total = sum(os.path.getsize(f) for f in self.file_paths)
        self.file_info_label.config(
            text=f"共 {len(self.file_paths)} 个文件, 总计 {self._format_size(total)}"
        )
        self._update_estimate()

    def _start_compress(self):
        """开始压缩"""
        if self.is_processing:
            return

        if not self.file_paths:
            messagebox.showwarning("提示", "请先选择图片文件!")
            return

        self.is_processing = True
        self.compress_btn.config(state='disabled')
        self.progress_var.set(0)

        # 清空结果区
        self.result_text.delete(1.0, tk.END)
        self.result_text.insert(tk.END, "正在压缩中...\n\n", 'info')

        # 在新线程中执行压缩
        thread = threading.Thread(target=self._compress_worker, daemon=True)
        thread.start()

    def _compress_worker(self):
        """压缩工作线程"""
        quality = self.quality_var.get()
        use_perc = self.perceptual_var.get()
        mode = self.mode_var.get()
        tier = self.tier_var.get()
        total = len(self.file_paths)
        total_original = 0
        total_compressed = 0

        start_time = time.time()
        results = []
        used_outputs = set()

        for i, path in enumerate(self.file_paths):
            try:
                # 确定输出路径
                if self.output_dir:
                    out_name = Path(path).stem + '_compressed.jpg'
                    out_path = os.path.join(self.output_dir, out_name)
                else:
                    out_path = str(Path(path).parent / (Path(path).stem + '_compressed.jpg'))

                # 同名文件防覆盖: a/photo.jpg 与 b/photo.jpg 输出到同一目录时加后缀
                base_out, n = out_path, 2
                while out_path in used_outputs:
                    out_path = base_out[:-4] + f'_{n}.jpg'
                    n += 1
                used_outputs.add(out_path)

                # 执行压缩
                result = self.compressor.compress_image(
                    path, out_path, quality, use_perc,
                    mode=mode, smart_tier=tier)

                total_original += result['original_size']
                total_compressed += result['compressed_size']
                results.append(result)

                # 更新进度
                progress = (i + 1) / total * 100
                self.root.after(0, self._update_progress, progress,
                               i + 1, total, result)

            except Exception as e:
                self.root.after(0, self._show_error, path, str(e))

        elapsed = time.time() - start_time
        self.root.after(0, self._compression_done, total_original,
                       total_compressed, elapsed, results)

    def _update_progress(self, progress, current, total, result):
        """更新进度"""
        self.progress_var.set(progress)
        if 'error' not in result:
            self.status_label.config(
                text=f"处理中... [{current}/{total}] {os.path.basename(result['input'])}"
            )
        else:
            self.status_label.config(text=f"错误: {result.get('error', '未知错误')}")

    def _compression_done(self, total_original, total_compressed, elapsed,
                          results=None):
        """压缩完成"""
        self.is_processing = False
        self.compress_btn.config(state='normal')
        self.progress_var.set(100)

        if total_original > 0:
            total_ratio = total_original / total_compressed
            savings = (1 - total_compressed / total_original) * 100
        else:
            total_ratio = 0
            savings = 0

        self.status_label.config(
            text=f"压缩完成! 共节省 {self._format_size(total_original - total_compressed)}"
        )

        # 显示详细结果
        self.result_text.delete(1.0, tk.END)

        summary = f"""
压缩完成!
========

  处理文件数:     {len(self.file_paths)}
  压缩模式:       {"智能模式" if self.mode_var.get() == "smart" else ("感知优化" if self.perceptual_var.get() else "标准JPEG")}
  压缩质量:       {self.quality_var.get()}

  原始总大小:     {self._format_size(total_original)}
  压缩后总大小:   {self._format_size(total_compressed)}
  总压缩率:       {total_ratio:.2f}x
  节省空间:       {savings:.1f}% ({self._format_size(total_original - total_compressed)})
  处理耗时:       {elapsed:.2f}秒

""".strip()

        self.result_text.insert(tk.END, summary, 'title')
        self.result_text.insert(tk.END, "\n\n" + "=" * 50 + "\n\n", 'dim')

        # 详细信息
        self.result_text.insert(tk.END, "逐文件结果:\n\n", 'subtitle')

        for result in (results or []):
            try:
                name = os.path.basename(result['input'])
                self.result_text.insert(tk.END, f"  {name}\n", 'info')
                self.result_text.insert(tk.END,
                    f"    原始: {self._format_size(result['original_size'])}  →  "
                    f"压缩: {self._format_size(result['compressed_size'])}  "
                    f"({result['ratio']:.2f}x, -{result['reduction_pct']:.1f}%)\n",
                    'success')
                self.result_text.insert(tk.END,
                    f"    PSNR: {result['psnr']:.1f} dB  "
                    f"(>30dB为视觉无损, >40dB为高质量)\n", 'info')
                self.result_text.insert(tk.END, "\n")

            except Exception as e:
                self.result_text.insert(tk.END, f"  {name}: 错误 - {str(e)}\n", 'error')

        # 技术说明
        self.result_text.insert(tk.END, "\n" + "=" * 50 + "\n\n", 'dim')
        self.result_text.insert(tk.END, "关于压缩质量\n\n", 'subtitle')
        self.result_text.insert(tk.END,
            "  PSNR (峰值信噪比) 是衡量图像质量的客观指标:\n\n"
            "  > 40 dB  : 高质量, 与原图几乎无差别\n"
            "  30-40 dB : 良好质量, 人眼难以分辨差异\n"
            "  20-30 dB : 可接受质量, 细看可能有差异\n"
            "  < 20 dB  : 较差质量, 明显可见失真\n\n", 'info')

        # 输出路径
        out_dir = self.output_dir or str(Path(self.file_paths[0]).parent)
        self.result_text.insert(tk.END, f"  输出目录: {out_dir}\n", 'dim')

    def _show_error(self, path, error):
        """显示错误信息"""
        self.result_text.insert(tk.END, f"\n  错误: {os.path.basename(path)} - {error}\n", 'error')

    def _open_output(self):
        """打开输出目录"""
        out_dir = self.output_dir
        if not out_dir and self.file_paths:
            out_dir = str(Path(self.file_paths[0]).parent)

        if out_dir and os.path.exists(out_dir):
            os.startfile(out_dir)
        else:
            messagebox.showinfo("提示", "没有可打开的输出目录")

    @staticmethod
    def _format_size(size_bytes):
        """格式化文件大小"""
        if size_bytes < 1024:
            return f"{size_bytes} B"
        elif size_bytes < 1024 * 1024:
            return f"{size_bytes / 1024:.2f} KB"
        else:
            return f"{size_bytes / (1024 * 1024):.2f} MB"

    def run(self):
        """启动应用"""
        self.root.mainloop()


# ============================================================
#  命令行接口
# ============================================================

def cli_compress(args):
    """命令行压缩接口"""
    compressor = DCTCompressor()

    smart = '--smart' in args
    heatmap = '--heatmap' in args
    tier = 0
    if '--tier' in args:
        i = args.index('--tier')
        tier = float(args[i + 1]) if i + 1 < len(args) else 0.0
        args = args[:i] + args[i + 2:]
    args = [a for a in args if a not in ('--smart', '--heatmap')]

    input_path = args[0] if args else None
    if not input_path or not os.path.exists(input_path):
        print("用法: python dct_compressor.py <图片路径> [质量(1-100)] [输出路径]")
        print("      python dct_compressor.py --smart [--tier 0-2] [--heatmap] <图片路径> [输出路径]")
        print("示例: python dct_compressor.py photo.jpg 75 output.jpg")
        print("      python dct_compressor.py --smart photo.jpg output.jpg")
        return

    if smart:
        quality = 75
        output_path = args[1] if len(args) > 1 else str(
            Path(input_path).parent / (Path(input_path).stem + '_compressed.jpg')
        )
    else:
        quality = int(args[1]) if len(args) > 1 else 75
        output_path = args[2] if len(args) > 2 else str(
            Path(input_path).parent / (Path(input_path).stem + '_compressed.jpg')
        )

    print(f"\nDCT VisuLoss v{DCTCompressorApp.VERSION}")
    print("=" * 40)
    print(f"输入文件: {input_path}")
    print(f"输出文件: {output_path}")
    print(f"压缩模式: {'智能模式 档位' + str(tier) if smart else '质量 ' + str(quality)}")
    print()

    result = compressor.compress_image(input_path, output_path, quality,
                                       use_perceptual=True,
                                       mode='smart' if smart else 'quality',
                                       smart_tier=tier)

    print(f"压缩完成!")
    print(f"  原始大小: {result['original_size'] / 1024:.2f} KB")
    print(f"  压缩大小: {result['compressed_size'] / 1024:.2f} KB")
    print(f"  压缩率:   {result['ratio']:.2f}x")
    print(f"  节省:     {result['reduction_pct']:.1f}%")
    print(f"  PSNR:     {result['psnr']:.1f} dB")
    if result.get('skipped'):
        print(f"  说明:     {result.get('note', '已跳过')}")
    if heatmap and result.get('aqf_map') is not None:
        heat_path = str(Path(output_path).with_suffix('')) + '_aqf.png'
        DCTCompressor.save_aqf_heatmap(result['aqf_map'], heat_path)
        print(f"  热力图:   {heat_path}")
    print()


# ============================================================
#  入口
# ============================================================

if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] not in ('--gui', '-g'):
        cli_compress(sys.argv[1:])
    else:
        app = DCTCompressorApp()
        app.run()
