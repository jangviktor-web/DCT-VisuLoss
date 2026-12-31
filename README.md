# DCT VisuLoss

<p align="center">
  <img src="https://img.shields.io/badge/Version-2.0.1-blue?style=flat-square" alt="version">
  <img src="https://img.shields.io/badge/Python-3.8+-green?style=flat-square" alt="python">
  <img src="https://img.shields.io/badge/License-MIT-yellow?style=flat-square" alt="license">
  <img src="https://img.shields.io/badge/Platform-Windows-lightgrey?style=flat-square" alt="platform">
</p>

<p align="center">
  <b>DCT-based Visually Lossless Image Compression Tool</b><br>
  <i>Reduce image file size by 50-80% with zero perceptible quality loss</i>
</p>

<p align="center">
  <b>基于DCT离散余弦变换的视觉无损图像压缩工具</b><br>
  <i>文件体积缩小50-80%，肉眼无法分辨画质差异</i>
</p>

---

## The Problem / 问题场景

You have a 400KB JPEG. You need it under 200KB — but you can't *see* any difference.

一张400KB的JPEG，你需要压到200KB以下，但又不想看出任何画质差异。

That's not a hypothetical. We tested exactly this scenario:

我们实际测试了这个场景：

| File / 文件 | Size / 大小 | Quantization Avg / 量化均值 | Visual Difference / 像素差异 |
|------|------|-----------------|-------------------|
| `yuan.jpg` (standard JPEG / 标准JPEG) | 402 KB | 3.5 | — |
| `001.jpg` (DCT optimized / DCT优化) | 180 KB | 17.1 | **0.6 / 255** |

**Same image. Half the size. Pixel difference of 0.2%.** Human eyes literally cannot tell.

**同一张图片，体积缩小一半，像素差异仅0.2%。** 人眼完全无法分辨。

The secret? Both are JPEG. Both use DCT compression. The only difference is *how* you quantize the frequency coefficients.

秘密是什么？两张图都是JPEG，都用DCT压缩，唯一的区别是*如何*量化频率系数。

## How It Works / 工作原理

DCT VisuLoss v2 adds a smart mode: instead of one fixed quality for the whole photo, it searches per tile for the strongest quantization that still looks identical — open, local, and free, with no uploads.

DCT VisuLoss v2 新增智能模式：不再全图用同一个质量，而是逐块搜索「刚好看不出损失」的最强量化——开源、本地、免费，数据不上传任何服务器。

### The DCT Pipeline / DCT压缩流程

```
Original Image (RGB) / 原始图像
        │
        ▼
┌─────────────────────┐
│  RGB → YCbCr        │  Separate luminance from chrominance
│  颜色空间转换        │  分离亮度(Y)和色度(Cb/Cr)
└─────────────────────┘  人眼对亮度敏感，对色彩不敏感
        │
        ▼
┌─────────────────────┐
│  4:2:0 Subsampling  │  Downsample color channels by 50%
│  色度子采样          │  色彩通道降采样50%
└─────────────────────┘  人眼几乎无法察觉
        │
        ▼
┌─────────────────────┐
│  8×8 DCT Transform  │  Convert pixel blocks to frequency domain
│  离散余弦变换        │  将8×8像素块转换为频率系数
└─────────────────────┘  低频=大面积色块  高频=精细纹理
        │
        ▼
┌─────────────────────┐
│  Perceptual          │  ★ THE KEY OPTIMIZATION / 核心优化 ★
│  Quantization        │  高频系数大幅量化(人眼不敏感)
│  感知量化            │  低频系数精细保留(人眼敏感)
└─────────────────────┘
        │
        ▼
┌─────────────────────┐
│  Huffman Entropy     │  Lossless encoding of quantized data
│  Huffman熵编码       │  对量化后的数据进行无损编码
└─────────────────────┘
        │
        ▼
   Compressed JPEG / 压缩后的JPEG
```

### Why "Visually Lossless"? / 为什么叫"视觉无损"？

True lossless compression (PNG, lossless JPEG) can only achieve ~2:1 ratio on photos. That's not enough.

真正的无损压缩（PNG、无损JPEG）对照片最多只能达到约2:1的压缩率，远远不够。

**Visually lossless** means: the mathematical difference is real, but below the threshold of human perception. Our tool targets **PSNR > 40dB** — the industry standard where even trained observers cannot distinguish original from compressed.

**视觉无损**意味着：数学上确实有差异，但低于人眼感知阈值。我们的工具目标是**PSNR > 40dB**——这是业界公认的"人眼无法区分原图与压缩图"的标准。

| PSNR Range / 范围 | Quality / 质量 | Perception / 感知效果 |
|-----------|---------|------------|
| > 48 dB | Excellent / 极佳 | Indistinguishable from original / 与原图完全一致 |
| 40-48 dB | Very Good / 优秀 | Visually lossless — no visible artifacts / 视觉无损，无可见伪影 |
| 30-40 dB | Good / 良好 | Minor artifacts on close inspection / 仔细观察可能有轻微差异 |
| 20-30 dB | Acceptable / 可接受 | Visible quality reduction / 可见画质下降 |
| < 20 dB | Poor / 较差 | Obvious distortion / 明显失真 |

## Performance / 性能实测

Tested on real-world images / 真实图片测试结果：

```
Image                   Quality   Original    Compressed   Ratio    PSNR
─────────────────────────────────────────────────────────────────────────
photograph.jpg           Q85      512 KB  →   223 KB      2.3x    41.9 dB
photograph.jpg           Q75      512 KB  →   182 KB      2.8x    39.4 dB
screenshot.png           Q85      379 KB  →   170 KB      2.2x    43.1 dB
screenshot.png           Q75      379 KB  →   141 KB      2.7x    40.5 dB
highres_photo.jpg        Q85     2098 KB  →  2042 KB      1.0x    35.9 dB  ← already optimized / 已优化
```

**Typical result: 2-3x compression with PSNR > 40dB (visually lossless)**

**典型效果：2-3倍压缩，PSNR > 40dB（视觉无损）**

> Note: Already-optimized JPEGs have less room to compress. Best results come from PNG→JPEG conversion, camera originals, or high-quality JPEGs.
>
> 注意：已经高度优化的JPEG压缩空间较小。最佳效果来自PNG转JPEG、相机原片或高质量JPEG。

## Features / 功能特性

- **Smart Mode / 智能模式** — Per-tile adaptive quantization: textured areas compress harder, flat areas stay conservative; already-compressed images are skipped automatically / 逐块自适应量化，纹理区压得狠、平坦区自动保守，已高度压缩的图自动跳过
- **AQF Heatmap / 量化热力图** — Visualize how hard each tile was compressed / 把每块压得多狠画成热力图
- **GUI Interface / 图形界面** — Visual preview, quality slider, batch processing / 可视化预览、质量滑块、批量处理
- **CLI Mode / 命令行模式** — Scriptable, supports drag-and-drop / 可脚本化，支持拖拽
- **Perceptual Quantization / 感知量化** — Smart frequency-aware compression / 基于人眼视觉的智能频率压缩
- **Batch Processing / 批量处理** — Compress entire folders at once / 一键压缩整个文件夹
- **PSNR Reporting / PSNR报告** — Know exactly how much quality you retain / 精确了解画质保留程度
- **100% Local / 纯本地运行** — No cloud, no uploads, your images stay on your machine / 无云端，无上传，图片始终在你的电脑上

## Quick Start / 快速开始

### Requirements / 环境要求

```
Python 3.8+
pip install Pillow NumPy
```

### Launch GUI / 启动图形界面

```bash
# Double-click on Windows / Windows双击启动
DCTVisuLoss.vbs

# Or via command line / 或命令行启动
python dct_compressor.py
```

### CLI Usage / 命令行用法

```bash
# Smart mode (recommended, no quality guessing) / 智能模式（推荐，不用猜质量）
python dct_compressor.py --smart photo.jpg output.jpg
python dct_compressor.py --smart --tier 1 --heatmap photo.jpg output.jpg

# Single image, fixed quality / 单张图片，固定质量
python dct_compressor.py photo.jpg 85 output.jpg

# Batch / 批量处理
cli.bat
```

### Python API

```python
from dct_compressor import DCTCompressor

compressor = DCTCompressor()

# Smart mode / 智能模式
result = compressor.compress_image(
    input_path="photo.jpg",
    output_path="compressed.jpg",
    mode="smart",      # per-tile adaptive quantization / 逐块自适应量化
    smart_tier=0,      # 0=balanced 1=strong 2=extreme / 0=均衡 1=强力 2=极致
)

# Or fixed quality with perceptual tables / 或固定质量 + 感知量化表
result = compressor.compress_image(
    input_path="photo.jpg",
    output_path="compressed.jpg",
    quality=85,
    use_perceptual=True,
)

print(f"Original:    {result['original_size'] / 1024:.1f} KB")
print(f"Compressed:  {result['compressed_size'] / 1024:.1f} KB")
print(f"Ratio:       {result['ratio']:.2f}x")
print(f"PSNR:        {result['psnr']:.1f} dB")
```

## Quality Presets / 质量预设

| Preset / 预设 | Quality / 质量 | Best For / 适用场景 | Typical PSNR |
|--------|---------|----------|-------------|
| **Maximum / 极致** | 90-100 | Archival, print / 存档、印刷 | > 50 dB |
| **Recommended / 推荐** | 75-89 | Daily use, web / 日常使用、网页 | 42-48 dB |
| **Balanced / 均衡** | 60-74 | Social media, email / 社交媒体、邮件 | 38-42 dB |
| **Aggressive / 极限** | 40-59 | Storage-constrained / 存储空间紧张 | 35-38 dB |

**Our recommendation / 推荐设置: Quality 85 with perceptual quantization enabled.**

**质量85 + 开启感知量化**，这与我们分析中 `001.jpg` 的压缩策略一致——实现50%以上的体积缩减，同时保持PSNR > 40dB。

## Project Structure / 项目结构

```
DCT-VisuLoss/
├── dct_compressor.py    # GUI + CLI + quality mode / 图形界面+命令行+质量模式
├── adaptive_engine.py   # Smart mode: per-tile adaptive quantization / 智能模式引擎
├── jpeg_dct.py          # Reads source JPEG DCT coefficients / 源JPEG系数读取
├── DCTVisuLoss.vbs      # Windows launcher / Windows双击启动
├── run.bat              # Command line launcher / 命令行启动
├── cli.bat              # CLI mode / 命令行模式
├── README.md            # This file
└── LICENSE              # MIT License / MIT开源协议
```

## Technical Deep Dive / 技术深入

### Perceptual Quantization Matrix / 感知量化矩阵

The standard JPEG quantization table (ISO reference, Q50) treats all frequencies equally. Our perceptual quantization applies a weighted matrix that matches the Human Visual System (HVS):

标准JPEG量化表（ISO参考，Q50）对所有频率一视同仁。我们的感知量化使用匹配人眼视觉系统（HVS）的加权矩阵：

```
Standard Q50 (luminance):          Perceptual (optimized):
标准Q50 亮度量化表:                 感知优化量化表:
┌─────────────────────────────┐    ┌─────────────────────────────┐
│ 16  11  10  16  24  40  51  61│    │  8   6   6   8  12  18  24  28│
│ 12  12  14  19  26  58  60  55│    │  6   7   8  10  14  24  26  22│
│ 14  13  16  24  40  57  69  56│    │  7   7   9  13  18  26  30  24│
│ 14  17  22  29  51  87  80  62│    │  8   9  12  16  22  34  36  28│
│ 18  22  37  56  68 109 103  77│    │ 10  12  18  24  30  40  40  32│
│ 24  35  55  64  81 104 113  92│    │ 14  16  22  28  34  42  44  36│
│ 49  64  78  87 103 121 120 101│    │ 22  26  30  34  40  46  46  40│
│ 72  92  95  98 112 100 103  99│    │ 30  38  38  40  44  42  44  42│
└─────────────────────────────┘    └─────────────────────────────┘
  ↑ Low frequencies                   ↑ Low frequencies preserved
    heavily quantized                   (smaller values = finer detail)
    低频也被大量量化                     低频被精细保留(值越小=细节越丰富)
  ↑ High frequencies                   ↑ High frequencies aggressively
    also preserved                      quantized (larger values = more
    高频也被保留                         高频被大幅量化(值越大=越多系数
                                        被归零，实现压缩)
```

**Result: 50%+ file size reduction with identical visual appearance.**

**效果：文件体积缩减50%以上，视觉效果完全一致。**

### Why This Works / 原理说明

The Human Visual System has a **contrast sensitivity function (CSF)** that peaks at ~4 cycles/degree and drops off at higher spatial frequencies. In practical terms:

人眼的**对比敏感度函数（CSF）**在约4周/度时达到峰值，随后随空间频率升高而下降。通俗地说：

- You can see large color transitions clearly (low frequency) → **keep these**
- You cannot see fine texture details in a 8×8 pixel block (high frequency) → **safe to discard**

- 你能清楚看到大面积的色彩过渡（低频）→ **保留这些**
- 你看不出8×8像素块里的细微纹理（高频）→ **安全丢弃**

Our perceptual quantization table is designed to match this CSF curve, ensuring we only throw away information your eyes wouldn't notice anyway.

我们的感知量化表正是根据这条CSF曲线设计的，确保只丢弃你的眼睛本就不会注意到的信息。

## FAQ / 常见问题

**Q: Is this truly lossless? / 这真的是无损压缩吗？**

A: Mathematically, no — it's lossy JPEG compression. But *visually* it is lossless: the difference is below human perception threshold (PSNR > 40dB). True lossless formats (PNG) cannot achieve the compression ratios needed for web delivery.

数学上不是——它仍然是有损JPEG压缩。但*视觉上*是无损的：差异低于人眼感知阈值（PSNR > 40dB）。真正的无损格式（PNG）无法达到网页所需的压缩率。

**Q: How is smart mode different from a fixed quality? / 智能模式和固定质量有什么区别？**

A: Fixed quality applies one quantization table to the whole photo. Smart mode scores every tile (block PSNR, block-boundary jumps, brightness ratio) and searches for the strongest quantization that still passes the visual threshold, so detailed areas shrink more while skies and skin tones stay clean. Everything runs locally.

固定质量是全图一张量化表；智能模式逐块打分（块PSNR、块边界跳变、亮度均值比），搜索刚好过视觉阈值的最强量化，细节区多压、天空和肤色区保干净。全部本地运行。

**Q: What image formats are supported? / 支持哪些图片格式？**

A: Input: JPG, PNG, BMP, TIFF, WebP. Output: optimized JPEG.

输入：JPG、PNG、BMP、TIFF、WebP。输出：优化后的JPEG。

**Q: Can I use this commercially? / 可以商用吗？**

A: Yes. MIT License — use it however you want.

可以。MIT开源协议，随意使用。

## License

MIT License - see [LICENSE](LICENSE) for details.

---

<p align="center">
  <i>Built with Python, Pillow, and NumPy.</i><br>
  <i>No GPU required. No cloud dependency. Your images stay on your machine.</i><br><br>
  <i>基于 Python、Pillow 和 NumPy 构建。</i><br>
  <i>无需GPU，无需云端，图片始终在你的电脑上。</i>
</p>
