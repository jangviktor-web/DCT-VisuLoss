# -*- coding: utf-8 -*-
"""界面多语言：简体中文 / 繁體中文 / English / 日本語。"""
LANGS = [("zh", "简体中文"), ("zh_tw", "繁體中文"), ("en", "English"), ("ja", "日本語")]
STRINGS = {
 "zh": dict(drop="拖入照片或文件夹", drop_hint="或点击选择 · JPG / PNG / WebP / BMP / TIFF",
   headline="照片变小，画质不变。", sub="智能逐块量化 · 本地处理 · 不上传任何照片",
   start="开始优化", clear="清空", cancel="取消", settings="设置", total_saved="累计节省",
   photos="照片", reduced="已优化", mb_saved="节省", avg_size="平均体积", psnr="典型 PSNR",
   local="本地处理", tiers=["均衡","强力","极致"], language="界面语言", language_desc="切换后立即生效",
   resize="尺寸调整", resize_desc="导出时按规则缩放（不放大）",
   resize_opts=["原始尺寸","小 (960×720)","中 (1600×1200)","大 (2592×1944)","最大宽度","最大高度","最长边","最短边"],
   warn_replace="覆盖原图前提醒", warn_replace_desc="覆盖模式开始前弹出确认"),
 "zh_tw": dict(drop="拖入照片或資料夾", drop_hint="或點擊選擇 · JPG / PNG / WebP / BMP / TIFF",
   headline="照片變小，畫質不變。", sub="智能逐塊量化 · 本地處理 · 不上傳任何照片",
   start="開始優化", clear="清空", cancel="取消", settings="設定", total_saved="累計節省",
   photos="照片", reduced="已優化", mb_saved="節省", avg_size="平均體積", psnr="典型 PSNR",
   local="本地處理", tiers=["均衡","強力","極致"], language="介面語言", language_desc="切換後立即生效",
   resize="尺寸調整", resize_desc="匯出時按規則縮放（不放大）",
   resize_opts=["原始尺寸","小 (960×720)","中 (1600×1200)","大 (2592×1944)","最大寬度","最大高度","最長邊","最短邊"],
   warn_replace="覆寫原圖前提醒", warn_replace_desc="覆寫模式開始前彈出確認"),
 "en": dict(drop="Drop photos or folders here", drop_hint="or click to choose · JPG / PNG / WebP / BMP / TIFF",
   headline="Smaller photos, same quality.", sub="Adaptive per-block quantization · local only · nothing uploaded",
   start="Optimize", clear="Clear", cancel="Cancel", settings="Settings", total_saved="TOTAL SAVED",
   photos="PHOTOS", reduced="REDUCED", mb_saved="SAVED", avg_size="avg. size", psnr="typical PSNR",
   local="on-device", tiers=["Balanced","Strong","Extreme"], language="Language", language_desc="Applies immediately",
   resize="Resize", resize_desc="Scale on export (never upscale)",
   resize_opts=["Original Size","Small (960×720)","Medium (1600×1200)","Large (2592×1944)","Max Width","Max Height","Max Long edge","Max Short edge"],
   warn_replace="Warn before replacing", warn_replace_desc="Confirm before overwrite mode starts"),
 "ja": dict(drop="写真やフォルダをドロップ", drop_hint="またはクリックして選択 · JPG / PNG / WebP / BMP / TIFF",
   headline="写真は小さく、画質はそのまま。", sub="適応ブロック量子化 · ローカル処理 · アップロードなし",
   start="最適化", clear="クリア", cancel="キャンセル", settings="設定", total_saved="累計削減",
   photos="写真", reduced="最適化済み", mb_saved="削減", avg_size="平均サイズ", psnr="代表 PSNR",
   local="ローカル処理", tiers=["バランス","強力","極致"], language="表示言語", language_desc="すぐに反映されます",
   resize="リサイズ", resize_desc="書き出し時に縮小（拡大しない）",
   resize_opts=["元のサイズ","小 (960×720)","中 (1600×1200)","大 (2592×1944)","最大幅","最大高さ","長辺","短辺"],
   warn_replace="上書き前に警告", warn_replace_desc="上書きモード開始前に確認"),
}
def tr(lang, key):
    return STRINGS.get(lang, STRINGS["zh"]).get(key, STRINGS["zh"].get(key, key))
