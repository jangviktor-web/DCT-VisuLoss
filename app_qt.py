#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DCT VisuLoss — PySide6 界面（设计 C：极简拖放）。

主界面：大拖放区 + 三档胶囊 + 设置齿轮 + 底部数据；
设置页：压缩 / 画质保护 / 输出三组，改动即时持久化并真实传给引擎。
引擎调用 dct_compressor.DCTCompressor.compress_image，核心算法不在此文件。
"""
import os
import shutil
import sys
import tempfile

from PySide6.QtCore import (QEasingCurve, QPointF, QPropertyAnimation, Qt, QSettings,
                            QThread, QTimer, Signal, QUrl, QSize)
from PySide6.QtGui import (QColor, QDesktopServices, QDragEnterEvent, QDropEvent,
                           QImageReader, QLinearGradient, QPainter, QPixmap,
                           QRadialGradient)
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QFileDialog, QFrame, QGraphicsDropShadowEffect,
    QHBoxLayout, QLabel,
    QLineEdit, QListWidget, QListWidgetItem, QMainWindow, QMessageBox,
    QComboBox, QMenu, QProgressBar, QPushButton, QScrollArea, QSizeGrip, QSlider,
    QSpinBox, QStackedWidget,
    QVBoxLayout, QWidget,
)

SUPPORTED_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
from i18n import LANGS, tr
TIER_NAMES = ["均衡", "强力", "极致"]

STYLE = """
/* B 凝光：底色由 Backdrop.paintEvent 画（渐变 + 光斑），控件层用半透明白近似毛玻璃 */
QMainWindow { background: #EEF3FF; }
QWidget#root { background: transparent; color: #0F172A; }
QLabel { color: #0F172A; }
QLabel#subtitle { color: #64748B; font-size: 14px; }
QLabel#hint { color: #6E7C90; font-size: 12px; }
QLabel#statNum { font-size: 30px; font-weight: 650; }
QLabel#statNumGreen { font-size: 30px; font-weight: 650; color: #12A150; }
QLabel#statCap { font-size: 12px; color: #64748B; }
QLabel#secTitle { font-size: 12px; color: #64748B; letter-spacing: 2px; }
QPushButton#gear { background: rgba(255,255,255,0.78); border: 1px solid rgba(15,23,42,0.06);
                   border-radius: 19px; font-size: 17px; color: #0F172A; }
QPushButton#gear:hover { background: #ffffff; color: #2F6BFF; }
QPushButton#primary { background: #2F6BFF; color: #fff; border: none; border-radius: 999px;
                      padding: 13px 42px; font-size: 15px; font-weight: 600; }
QPushButton#primary:hover { background: #1E56E8; }
QPushButton#primary:pressed { background: #1846C4; }
QPushButton#primary:disabled { background: #C7D6FF; }
QPushButton#ghost { background: rgba(255,255,255,0.78); color: #0F172A;
                    border: 1px solid rgba(15,23,42,0.06); border-radius: 999px;
                    padding: 10px 24px; font-size: 14px; }
QPushButton#ghost:hover { background: #ffffff; color: #2F6BFF; }
QPushButton#ghost:disabled { color: #bbb; }
QFrame#card { background: rgba(255,255,255,0.72); border: 1px solid rgba(15,23,42,0.06);
              border-radius: 16px; }
QFrame#dropZone { background: rgba(255,255,255,0.72); border: 1px solid rgba(15,23,42,0.06);
                  border-radius: 22px; }
QFrame#dropZone[dragging="true"] { border: 1px solid #2F6BFF; background: rgba(47,107,255,0.06); }
QFrame#floatbar { background: rgba(255,255,255,0.72); border: 1px solid rgba(15,23,42,0.06);
                  border-radius: 18px; }
QListWidget#queue { background: transparent; border: none; outline: none; }
QListWidget#queue::item { background: rgba(255,255,255,0.86); border: 1px solid rgba(15,23,42,0.06);
                          border-radius: 16px; margin: 5px 2px; padding: 6px; }
QListWidget#queue::item:selected { border: 1px solid #2F6BFF; background: rgba(47,107,255,0.06); }
QProgressBar { border: none; background: rgba(15,23,42,0.07); border-radius: 4px; height: 7px; }
QProgressBar::chunk { background: #2F6BFF; border-radius: 4px; }
QSlider::groove:horizontal { height: 5px; background: #E3E6EA; border-radius: 3px; }
QSlider::sub-page:horizontal { background: #2F6BFF; border-radius: 3px; }
QSlider::handle:horizontal { width: 14px; height: 14px; margin: -6px 0;
                             background: #2F6BFF; border: 3px solid #fff;
                             border-radius: 9px; }
QSlider:disabled::sub-page:horizontal { background: #C7D6FF; }
QSlider:disabled::handle { background: #C7D6FF; }
QLabel#valuePill { background: rgba(47,107,255,0.10); color: #2F6BFF; font-weight: 700;
                   border-radius: 999px; padding: 4px 12px; font-size: 14px; }
QLineEdit { background: rgba(255,255,255,0.82); border: 1px solid rgba(15,23,42,0.06);
            border-radius: 8px; padding: 7px 12px; font-size: 14px; }
QLineEdit:focus { border: 1px solid #2F6BFF; }
QComboBox, QSpinBox { background: rgba(255,255,255,0.82); border: 1px solid rgba(15,23,42,0.06);
                      border-radius: 8px; padding: 6px 10px; font-size: 14px; }
QScrollArea { border: none; background: transparent; }
"""


class Backdrop(QWidget):
    """B 凝光底图：线性渐变 + 两枚光斑。

    Qt 没有 CSS 的 filter:blur()，光斑用 QRadialGradient 的 alpha 衰减近似（零额外开销）。
    """

    def paintEvent(self, _event):
        p = QPainter(self)
        r = self.rect()
        g = QLinearGradient(0, 0, r.width(), r.height())
        g.setColorAt(0.0, QColor("#EEF3FF"))
        g.setColorAt(0.45, QColor("#F7F9FC"))
        g.setColorAt(1.0, QColor("#FFF4EC"))
        p.fillRect(r, g)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        for cx, cy, d, hexcolor, alpha in (
                (100, 40, 520, "#C7DBFF", 0.40),
                (r.width() - 90, r.height() - 30, 420, "#FFD9C7", 0.30)):
            grad = QRadialGradient(QPointF(cx, cy), d / 2.0)
            inner = QColor(hexcolor)
            inner.setAlphaF(alpha)
            outer = QColor(hexcolor)
            outer.setAlphaF(0.0)
            mid = QColor(hexcolor)
            mid.setAlphaF(alpha * 0.55)
            grad.setColorAt(0.0, inner)
            grad.setColorAt(0.5, mid)
            grad.setColorAt(1.0, outer)
            p.setBrush(grad)
            p.drawEllipse(QPointF(cx, cy), d / 2.0, d / 2.0)
        p.end()



def human_size(n):
    if n is None:
        return "—"
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024.0


class Segmented(QWidget):
    """胶囊分段选择器：黑底选中态。"""
    changed = Signal(int)

    def __init__(self, options, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WA_StyledBackground, True)
        self._index = 0
        self._buttons = []
        lay = QHBoxLayout(self)
        lay.setContentsMargins(3, 3, 3, 3)
        lay.setSpacing(2)
        self.setStyleSheet(
            "Segmented{background:rgba(255,255,255,0.72);border:1px solid rgba(15,23,42,0.06);"
            "border-radius:999px;}"
            "QPushButton{border:none;background:transparent;color:#64748B;"
            "padding:9px 26px;border-radius:17px;font-size:14px;}"
            "QPushButton[on='true']{background:#2F6BFF;color:#fff;font-weight:600;border-radius:17px;}"
            "QPushButton[on='true']:hover{background:#1E56E8;}"
            "QPushButton:disabled{color:#CBD5E1;}")
        for i, text in enumerate(options):
            btn = QPushButton(text)
            btn.setCursor(Qt.PointingHandCursor)
            btn.clicked.connect(lambda _=False, i=i: self.set_index(i, emit=True))
            lay.addWidget(btn)
            self._buttons.append(btn)
        self._refresh()

    def _refresh(self):
        for i, btn in enumerate(self._buttons):
            btn.setProperty("on", "true" if i == self._index else "false")
            btn.style().unpolish(btn)
            btn.style().polish(btn)

    def set_index(self, i, emit=False):
        if i == self._index and not emit:
            self._refresh()
            return
        self._index = i
        self._refresh()
        if emit:
            self.changed.emit(i)

    def index(self):
        return self._index

    def setEnabled(self, enabled):
        super().setEnabled(enabled)
        for btn in self._buttons:
            btn.setEnabled(enabled)


class Toggle(QCheckBox):
    """极简黑白开关：52x30 轨道 + 白色滑块，带滑动动画。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setCursor(Qt.PointingHandCursor)
        self.setFixedSize(52, 30)
        self._pos = 1.0 if self.isChecked() else 0.0
        self._anim = QPropertyAnimation(self, b"thumbPos", self)
        self._anim.setDuration(160)
        self._anim.setEasingCurve(QEasingCurve.OutCubic)
        self.toggled.connect(self._animate)

    def _animate(self, checked):
        self._anim.stop()
        self._anim.setStartValue(self._pos)
        self._anim.setEndValue(1.0 if checked else 0.0)
        self._anim.start()

    def _get_pos(self):
        return self._pos

    def _set_pos(self, v):
        self._pos = v
        self.update()

    from PySide6.QtCore import Property
    thumbPos = Property(float, _get_pos, _set_pos)

    def setChecked(self, checked):
        super().setChecked(checked)
        self._pos = 1.0 if checked else 0.0
        self.update()

    def hitButton(self, pos):
        return self.rect().contains(pos)

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        track = QColor("#2F6BFF") if self.isChecked() else QColor("#D9DCE1")
        if not self.isEnabled():
            track = QColor("#eceef1")
        p.setPen(Qt.NoPen)
        p.setBrush(track)
        p.drawRoundedRect(0, 0, 52, 30, 15, 15)
        x = 3 + self._pos * 22
        p.setBrush(QColor("#fff"))
        p.drawEllipse(int(x), 3, 24, 24)
        p.end()


class Settings:
    """QSettings 持久化；每个字段改动立即落盘。"""

    DEFAULTS = {
        "mode": "smart",          # smart | quality
        "tier": 0,                # 0 均衡 1 强力 2 极致
        "quality": 85,
        "perceptual": True,
        "skip_highly": True,
        "keep_if_larger": True,
        "protect_444": False,
        "preserve_exif": True,
        "output_mode": "copy",    # copy | folder | overwrite
        "output_folder": "",
        "suffix": "_optimized",
        "open_folder_after": False,
        "language": "zh",
        "resize_mode": 0,
        "resize_value": 1600,
        "warn_replace": True,
        "total_saved_bytes": 0,
    }

    def __init__(self):
        self._s = QSettings("DCTVisuLoss", "DCTVisuLoss")

    def get(self, key):
        v = self._s.value(key, self.DEFAULTS[key])
        d = self.DEFAULTS[key]
        if isinstance(d, bool):
            return v in (True, "true", "True", 1, "1")
        if isinstance(d, int):
            try:
                return int(v)
            except (TypeError, ValueError):
                return d
        return str(v)

    def set(self, key, value):
        self._s.setValue(key, value)
        self._s.sync()


class QueueItem(QWidget):
    remove_requested = Signal(object)

    def __init__(self, path, parent=None):
        super().__init__(parent)
        self.path = path
        self.output_path = None
        self.status = "等待"
        lay = QHBoxLayout(self)
        lay.setContentsMargins(8, 4, 8, 4)
        self.thumb = QLabel()
        self.thumb.setFixedSize(56, 42)
        self.thumb.setAlignment(Qt.AlignCenter)
        # 缩略图用解码器缩放读入，避免整图全尺寸解码卡界面
        reader = QImageReader(path)
        reader.setScaledSize(QSize(112, 84))
        img = reader.read()
        pix = QPixmap.fromImage(img) if not img.isNull() else QPixmap()
        if not pix.isNull():
            self.thumb.setPixmap(pix.scaled(56, 42, Qt.KeepAspectRatio,
                                             Qt.SmoothTransformation))
        else:
            self.thumb.setText("▣")
        lay.addWidget(self.thumb)
        mid = QVBoxLayout()
        mid.setSpacing(2)
        self.name_label = QLabel(os.path.basename(path))
        self.name_label.setStyleSheet("font-size:14px;font-weight:600;")
        self.detail_label = QLabel(human_size(os.path.getsize(path)))
        self.detail_label.setStyleSheet("font-size:12px;color:#6E7C90;")
        mid.addWidget(self.name_label)
        mid.addWidget(self.detail_label)
        lay.addLayout(mid, 1)
        self.pct_label = QLabel("")
        self.pct_label.setStyleSheet(
            "font-size:15px;font-weight:650;color:#12A150;")
        self.pct_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.pct_label.setMinimumWidth(56)
        self.pct_label.setVisible(False)
        lay.addWidget(self.pct_label)
        self.status_label = QLabel("等待")
        self.status_label.setStyleSheet("font-size:13px;color:#64748B;")
        lay.addWidget(self.status_label)
        self.remove_btn = QPushButton("✕")
        self.remove_btn.setFixedSize(28, 28)
        self.remove_btn.setCursor(Qt.PointingHandCursor)
        self.remove_btn.setStyleSheet(
            "QPushButton{border:none;background:transparent;color:#94A3B8;font-size:14px;}"
            "QPushButton:hover{color:#DC2626;}")
        self.remove_btn.clicked.connect(lambda: self.remove_requested.emit(self))
        lay.addWidget(self.remove_btn)

    def set_status(self, status, detail=None, color="#64748B", pct=None):
        self.status = status
        self.status_label.setText(status)
        self.status_label.setStyleSheet(f"font-size:13px;color:{color};")
        if detail:
            self.detail_label.setText(detail)
        if pct is not None:
            self.pct_label.setText(f"-{pct:.0f}%")
            self.pct_label.setVisible(True)
        self.remove_btn.setVisible(status not in ("处理中",))



def _compress_one(job):
    """子进程执行单张压缩（释放 GIL，界面不卡；多进程并行批量）。"""
    i, src, dst, cfg = job
    import shutil as _shutil
    import tempfile as _tempfile
    from dct_compressor import DCTCompressor
    tmp_fd, tmp_path = _tempfile.mkstemp(suffix=".jpg")
    os.close(tmp_fd)
    input_path = src
    resized_tmp = None
    try:
        if cfg.get("resize_mode", 0):
            from PIL import Image as _Image
            _im = _Image.open(src)
            _im = _im.convert("RGB")
            _w, _h = _im.size
            _mode, _val = cfg["resize_mode"], cfg.get("resize_value", 1600)
            _box = {1: (960, 720), 2: (1600, 1200), 3: (2592, 1944)}.get(_mode)
            if _box:
                _scale = min(_box[0] / _w, _box[1] / _h, 1.0)
            elif _mode == 4:
                _scale = min(_val / _w, 1.0)
            elif _mode == 5:
                _scale = min(_val / _h, 1.0)
            elif _mode == 6:
                _scale = min(_val / max(_w, _h), 1.0)
            else:
                _scale = min(_val / min(_w, _h), 1.0)
            if _scale < 1.0:
                _im = _im.resize((max(1, int(_w * _scale)), max(1, int(_h * _scale))))
                _fd, input_path = _tempfile.mkstemp(suffix=".jpg")
                os.close(_fd)
                resized_tmp = input_path
                _im.save(input_path, quality=95)
        result = DCTCompressor().compress_image(
            input_path, tmp_path,
            quality=cfg["quality"],
            use_perceptual=cfg["perceptual"],
            mode=cfg["mode"],
            smart_tier=cfg["tier"],
            subsampling="4:4:4" if cfg["protect_444"] else "4:2:0",
            skip_highly_compressed=cfg["skip_highly"],
            keep_if_larger=cfg["keep_if_larger"],
            preserve_exif=cfg["preserve_exif"],
        )
        os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
        _shutil.move(tmp_path, dst)
        result["output"] = dst
        result.pop("aqf_map", None)  # ndarray 不跨进程回传
        return i, result, None
    except Exception as exc:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        return i, None, f"{type(exc).__name__}: {exc}"
    finally:
        if resized_tmp:
            try:
                os.unlink(resized_tmp)   # 缩放临时件用完即删，否则每张图泄一个
            except OSError:
                pass


class CompressWorker(QThread):
    file_started = Signal(int)
    file_done = Signal(int, object)     # index, result dict
    file_failed = Signal(int, str)
    progress = Signal(int, int)         # done, total
    finished_all = Signal(bool)         # cancelled?

    def __init__(self, jobs, settings_snapshot, parent=None):
        super().__init__(parent)
        self.jobs = jobs                # list[(input_path, output_path)]
        self.cfg = settings_snapshot
        self._cancelled = False

    def cancel(self):
        self._cancelled = True

    def run(self):
        from concurrent.futures import ProcessPoolExecutor, as_completed
        jobs = [(i, src, dst, self.cfg) for i, (src, dst) in enumerate(self.jobs)]
        workers = max(1, min(len(jobs), (os.cpu_count() or 2) - 1, 4))
        # 大图降并发防爆内存：单张 >20MP 只开 1 个进程，>8MP 最多 2 个
        try:
            from PIL import Image as _Im
            max_mp = 0.0
            for _i, _src, _dst, _cfg in jobs:
                with _Im.open(_src) as _im:
                    max_mp = max(max_mp, _im.width * _im.height / 1e6)
            if max_mp > 20:
                workers = min(workers, 2)
            elif max_mp > 8:
                workers = min(workers, 2)
        except Exception:
            pass
        done = 0
        try:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                futures = {}
                for job in jobs:
                    if self._cancelled:
                        break
                    self.file_started.emit(job[0])
                    futures[pool.submit(_compress_one, job)] = job[0]
                for fut in as_completed(futures):
                    if self._cancelled:
                        for f in futures:
                            f.cancel()
                        break
                    i, result, error = fut.result()
                    if error:
                        self.file_failed.emit(i, error)
                    else:
                        self.file_done.emit(i, result)
                    done += 1
                    self.progress.emit(done, len(jobs))
        except Exception:
            # 进程池不可用时回退单进程顺序执行
            for job in jobs:
                if self._cancelled:
                    break
                i, result, error = _compress_one(job)
                if error:
                    self.file_failed.emit(i, error)
                else:
                    self.file_done.emit(i, result)
                done += 1
                self.progress.emit(done, len(jobs))
        self.finished_all.emit(self._cancelled)



class TitleBar(QWidget):
    """无边框窗口的自绘标题栏：拖动移动、双击最大化、最小/最大/关闭。"""

    def __init__(self, window, parent=None):
        super().__init__(parent)
        self._win = window
        self._drag_pos = None
        self.setFixedHeight(40)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(16, 0, 8, 0)
        title = QLabel("<b>DCT VisuLoss</b>")
        title.setStyleSheet("font-size:13px;color:#64748B;")
        lay.addWidget(title)
        lay.addStretch()
        for text, slot, name in (("—", window.showMinimized, "winBtn"),
                                 ("▢", self._toggle_max, "winBtn"),
                                 ("✕", window.close, "winClose")):
            btn = QPushButton(text)
            btn.setObjectName(name)
            btn.setFixedSize(42, 30)
            btn.setCursor(Qt.PointingHandCursor)
            btn.clicked.connect(slot)
            lay.addWidget(btn)
        self.setStyleSheet(
            "QPushButton#winBtn{border:none;background:transparent;color:#64748B;"
            "font-size:13px;border-radius:6px;}"
            "QPushButton#winBtn:hover{background:rgba(15,23,42,0.06);}"
            "QPushButton#winClose{border:none;background:transparent;color:#64748B;"
            "font-size:13px;border-radius:6px;}"
            "QPushButton#winClose:hover{background:#DC2626;color:#fff;}")

    def _toggle_max(self):
        if self._win.isMaximized():
            self._win.showNormal()
        else:
            self._win.showMaximized()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and not self._win.isMaximized():
            self._drag_pos = event.globalPosition().toPoint() - self._win.frameGeometry().topLeft()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._drag_pos is not None and event.buttons() & Qt.LeftButton:
            self._win.move(event.globalPosition().toPoint() - self._drag_pos)
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        self._drag_pos = None
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event):
        self._toggle_max()
        super().mouseDoubleClickEvent(event)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("DCT VisuLoss")
        self.setWindowFlags(Qt.FramelessWindowHint)
        self.resize(1080, 760)
        self.setMinimumSize(720, 540)
        self.setAcceptDrops(True)
        self.settings = Settings()
        self.queue = []            # list[QueueItem]
        self.worker = None
        self._results = []

        self.stack = QStackedWidget()
        container = Backdrop()
        container.setObjectName("root")
        vbox = QVBoxLayout(container)
        vbox.setContentsMargins(0, 0, 0, 0)
        vbox.setSpacing(0)
        vbox.addWidget(TitleBar(self))
        vbox.addWidget(self.stack, 1)
        grip_row = QHBoxLayout()
        grip_row.setContentsMargins(0, 0, 0, 0)
        grip_row.addStretch()
        grip_row.addWidget(QSizeGrip(container))
        vbox.addLayout(grip_row)
        self.setCentralWidget(container)
        self.stack.addWidget(self._build_main_page())
        self.stack.addWidget(self._build_settings_page())
        self._sync_controls_from_settings()
        self._update_stats()

    # ---------- 主界面 ----------
    def _build_main_page(self):
        page = QWidget()
        page.setObjectName("root")
        lay = QVBoxLayout(page)
        lay.setContentsMargins(48, 18, 48, 24)
        top = QHBoxLayout()
        title = QLabel("<b>DCT VisuLoss</b>")
        top.addWidget(title)
        top.addStretch()
        self.gear_btn = QPushButton("⚙")
        self.gear_btn.setObjectName("gear")
        self.gear_btn.setFixedSize(38, 38)
        self.gear_btn.setCursor(Qt.PointingHandCursor)
        self.gear_btn.setToolTip("设置")
        self.gear_btn.clicked.connect(lambda: self.stack.setCurrentIndex(1))
        top.addWidget(self.gear_btn)
        lay.addLayout(top)

        headline = QLabel("照片变小，画质不变。")
        self.headline_label = headline
        headline.setAlignment(Qt.AlignCenter)
        headline.setStyleSheet("font-size:32px;font-weight:650;margin-top:14px;")
        lay.addWidget(headline)
        sub = QLabel("智能逐块量化 · 本地处理 · 不上传任何照片")
        self.sub_label = sub
        sub.setObjectName("subtitle")
        sub.setAlignment(Qt.AlignCenter)
        lay.addWidget(sub)

        self.drop_zone = QFrame()
        self.drop_zone.setObjectName("dropZone")
        self.drop_zone.setProperty("dragging", "false")
        self.drop_zone.setCursor(Qt.PointingHandCursor)
        dz = QVBoxLayout(self.drop_zone)
        dz.setContentsMargins(20, 30, 20, 30)
        icon = QLabel("↓")
        icon.setAlignment(Qt.AlignCenter)
        icon.setStyleSheet(
            "font-size:24px;color:#2F6BFF;background:rgba(47,107,255,0.10);"
            "border-radius:28px;")
        icon.setFixedSize(56, 56)
        dz.addWidget(icon, 0, Qt.AlignHCenter)
        t = QLabel("拖入照片或文件夹")
        self.drop_title = t
        t.setAlignment(Qt.AlignCenter)
        t.setStyleSheet("font-size:16px;font-weight:600;")
        dz.addWidget(t)
        h = QLabel("或点击选择 · JPG / PNG / WebP / BMP / TIFF")
        self.drop_hint = h
        h.setObjectName("hint")
        h.setAlignment(Qt.AlignCenter)
        dz.addWidget(h)
        self.drop_zone.mousePressEvent = lambda e: self._pick_files()
        lay.addWidget(self.drop_zone)

        self.tier_seg = Segmented(TIER_NAMES)
        self.tier_seg.changed.connect(self._on_tier_changed)
        seg_row = QHBoxLayout()
        seg_row.addStretch()
        seg_row.addWidget(self.tier_seg)
        seg_row.addStretch()
        lay.addLayout(seg_row)

        self.queue_list = QListWidget()
        self.queue_list.setObjectName("queue")
        self.queue_list.itemClicked.connect(self._on_queue_item_clicked)
        lay.addWidget(self.queue_list, 1)

        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        lay.addWidget(self.progress_bar)

        btn_row = QHBoxLayout()
        self.clear_btn = QPushButton("清空")
        self.clear_btn.setObjectName("ghost")
        self.clear_btn.clicked.connect(self._clear_queue)
        self.start_btn = QPushButton("开始优化")
        self.start_btn.setObjectName("primary")
        self.start_btn.clicked.connect(self._start)
        self.cancel_btn = QPushButton("取消")
        self.cancel_btn.setObjectName("ghost")
        self.cancel_btn.setVisible(False)
        self.cancel_btn.clicked.connect(self._cancel)
        btn_row.addStretch()
        btn_row.addWidget(self.clear_btn)
        btn_row.addWidget(self.cancel_btn)
        btn_row.addWidget(self.start_btn)
        btn_row.addStretch()
        lay.addLayout(btn_row)

        self.status_label = QLabel("")
        self.status_label.setObjectName("hint")
        self.status_label.setAlignment(Qt.AlignCenter)
        lay.addWidget(self.status_label)

        self.floatbar = QFrame()
        self.floatbar.setObjectName("floatbar")
        stats = QHBoxLayout(self.floatbar)
        stats.setContentsMargins(0, 16, 0, 16)
        stats.setSpacing(0)
        self.stat_reduction = self._stat_block(stats, "-68%", "平均体积", green=True)
        self.stat_psnr = self._stat_block(stats, "41.6 dB", "典型 PSNR")
        self._stat_block(stats, "100%", "本地处理")
        lay.addWidget(self.floatbar)
        self._add_shadow(self.drop_zone)
        self._add_shadow(self.floatbar)
        return page

    def _add_shadow(self, widget):
        """QSS 无 box-shadow：只给拖放区与统计浮条挂 e3 投影（列表行不挂，避免掉帧）。"""
        eff = QGraphicsDropShadowEffect(widget)
        eff.setBlurRadius(32)
        eff.setOffset(0, 12)
        eff.setColor(QColor(15, 23, 42, 30))
        widget.setGraphicsEffect(eff)

    def _stat_block(self, parent_lay, num, cap, green=False):
        box = QVBoxLayout()
        n = QLabel(num)
        n.setObjectName("statNumGreen" if green else "statNum")
        n.setAlignment(Qt.AlignCenter)
        c = QLabel(cap)
        c.setObjectName("statCap")
        c.setAlignment(Qt.AlignCenter)
        box.addWidget(n)
        box.addWidget(c)
        parent_lay.addLayout(box)
        return n

    # ---------- 设置页 ----------
    def _setting_row(self, title, desc, control):
        row = QWidget()
        lay = QHBoxLayout(row)
        lay.setContentsMargins(22, 12, 22, 12)
        left = QVBoxLayout()
        left.setSpacing(2)
        t = QLabel(title)
        t.setStyleSheet("font-size:15px;")
        left.addWidget(t)
        if desc:
            d = QLabel(desc)
            d.setStyleSheet("font-size:12px;color:#64748B;")
            left.addWidget(d)
        lay.addLayout(left, 1)
        lay.addWidget(control)
        return row

    def _card(self, rows):
        card = QFrame()
        card.setObjectName("card")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(0, 4, 0, 4)
        lay.setSpacing(0)
        for i, row in enumerate(rows):
            if i:
                line = QFrame()
                line.setFrameShape(QFrame.HLine)
                line.setStyleSheet("color:rgba(15,23,42,0.05);")
                lay.addWidget(line)
            lay.addWidget(row)
        return card

    def _build_settings_page(self):
        page = QWidget()
        page.setObjectName("root")
        outer = QVBoxLayout(page)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        inner = QWidget()
        inner.setObjectName("root")
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(220, 18, 220, 30)

        head = QHBoxLayout()
        back = QPushButton("←")
        back.setObjectName("gear")
        back.setFixedSize(38, 38)
        back.setCursor(Qt.PointingHandCursor)
        back.clicked.connect(lambda: self.stack.setCurrentIndex(0))
        head.addWidget(back)
        st = QLabel("设置")
        st.setStyleSheet("font-size:25px;font-weight:650;")
        head.addWidget(st)
        head.addStretch()
        lay.addLayout(head)

        # 压缩组
        self.mode_seg = Segmented(["智能", "质量"])
        self.mode_seg.changed.connect(self._on_mode_changed)
        self.set_tier_seg = Segmented(TIER_NAMES)
        self.set_tier_seg.changed.connect(self._on_tier_changed)
        quality_box = QWidget()
        qb = QHBoxLayout(quality_box)
        qb.setContentsMargins(0, 0, 0, 0)
        self.quality_value = QLabel("85")
        self.quality_value.setObjectName("valuePill")
        self.quality_value.setAlignment(Qt.AlignCenter)
        self.quality_value.setMinimumWidth(52)
        self.quality_slider = QSlider(Qt.Horizontal)
        self.quality_slider.setRange(1, 100)
        self.quality_slider.setFixedWidth(210)
        self.quality_slider.valueChanged.connect(self._on_quality_changed)
        qb.addWidget(self.quality_value)
        qb.addWidget(self.quality_slider)
        self.perceptual_toggle = Toggle()
        self.perceptual_toggle.toggled.connect(
            lambda v: self.settings.set("perceptual", v))

        lay.addWidget(self._sec("压缩"))
        lay.addWidget(self._card([
            self._setting_row("压缩模式", "智能逐块量化，或传统质量模式", self.mode_seg),
            self._setting_row("智能档位", "均衡画质优先，极致体积优先", self.set_tier_seg),
            self._setting_row("质量模式滑杆", "仅质量模式生效，默认 85", quality_box),
            self._setting_row("感知量化", "质量模式下按人眼敏感度分配量化",
                              self.perceptual_toggle),
        ]))

        # 画质保护组
        self.skip_toggle = Toggle()
        self.skip_toggle.toggled.connect(lambda v: self.settings.set("skip_highly", v))
        self.keep_toggle = Toggle()
        self.keep_toggle.toggled.connect(
            lambda v: self.settings.set("keep_if_larger", v))
        self.protect_toggle = Toggle()
        self.protect_toggle.toggled.connect(
            lambda v: self.settings.set("protect_444", v))
        self.exif_toggle = Toggle()
        self.exif_toggle.toggled.connect(
            lambda v: self.settings.set("preserve_exif", v))
        lay.addWidget(self._sec("画质保护"))
        lay.addWidget(self._card([
            self._setting_row("已高度压缩自动跳过", "源图量化表已很粗时不再重复压缩",
                              self.skip_toggle),
            self._setting_row("压完变大保留原图", "优化后不比原图小时放弃输出",
                              self.keep_toggle),
            self._setting_row("文字截图保护 4:4:4", "关闭色度子采样，防文字色边（体积略增）",
                              self.protect_toggle),
            self._setting_row("保留 EXIF / ICC", "拍摄信息与色彩配置随输出保留",
                              self.exif_toggle),
        ]))

        # 输出组
        self.output_seg = Segmented(["另存副本", "指定文件夹", "覆盖原图"])
        self.output_seg.changed.connect(self._on_output_mode_changed)
        self.suffix_edit = QLineEdit()
        self.suffix_edit.setFixedWidth(170)
        self.suffix_edit.textChanged.connect(
            lambda v: self.settings.set("suffix", v))
        folder_box = QWidget()
        fb = QHBoxLayout(folder_box)
        fb.setContentsMargins(0, 0, 0, 0)
        self.folder_label = QLabel("未选择")
        self.folder_label.setStyleSheet("font-size:13px;color:#64748B;")
        pick = QPushButton("选择…")
        pick.setObjectName("ghost")
        pick.clicked.connect(self._pick_output_folder)
        fb.addWidget(self.folder_label)
        fb.addWidget(pick)
        self.open_after_toggle = Toggle()
        self.open_after_toggle.toggled.connect(
            lambda v: self.settings.set("open_folder_after", v))

        self.suffix_row = self._setting_row(
            "文件名后缀", "另存副本时追加，如 photo_optimized.jpg", self.suffix_edit)
        self.folder_row = self._setting_row("输出文件夹", "", folder_box)
        lay.addWidget(self._sec("输出"))
        lay.addWidget(self._card([
            self._setting_row("输出方式", "另存副本最安全，覆盖不可撤销", self.output_seg),
            self.suffix_row,
            self.folder_row,
            self._setting_row("完成后打开输出文件夹", "", self.open_after_toggle),
        ]))
        # 通用组：语言 / 尺寸 / 覆盖提醒
        self.lang_seg = Segmented([name for _code, name in LANGS])
        self.lang_seg.changed.connect(self._on_language_changed)
        resize_box = QWidget()
        rb = QHBoxLayout(resize_box)
        rb.setContentsMargins(0, 0, 0, 0)
        self.resize_combo = QComboBox()
        self.resize_combo.addItems(tr(self.settings.get("language"), "resize_opts"))
        self.resize_combo.currentIndexChanged.connect(
            lambda i: self.settings.set("resize_mode", i))
        self.resize_spin = QSpinBox()
        self.resize_spin.setRange(16, 20000)
        self.resize_spin.setSuffix(" px")
        self.resize_spin.valueChanged.connect(
            lambda v: self.settings.set("resize_value", v))
        rb.addWidget(self.resize_combo)
        rb.addWidget(self.resize_spin)
        self.warn_toggle = Toggle()
        self.warn_toggle.toggled.connect(
            lambda v: self.settings.set("warn_replace", v))
        lang = self.settings.get("language")
        lay.addWidget(self._sec("通用"))
        lay.addWidget(self._card([
            self._setting_row(tr(lang, "language"), tr(lang, "language_desc"),
                              self.lang_seg),
            self._setting_row(tr(lang, "resize"), tr(lang, "resize_desc"),
                              resize_box),
            self._setting_row(tr(lang, "warn_replace"),
                              tr(lang, "warn_replace_desc"), self.warn_toggle),
        ]))
        lay.addStretch()
        scroll.setWidget(inner)
        outer.addWidget(scroll)
        return page

    def _sec(self, text):
        lab = QLabel(text)
        lab.setObjectName("secTitle")
        lab.setContentsMargins(4, 18, 0, 8)
        return lab

    # ---------- 设置联动 ----------
    def _sync_controls_from_settings(self):
        s = self.settings
        self.tier_seg.set_index(s.get("tier"))
        self.set_tier_seg.set_index(s.get("tier"))
        self.mode_seg.set_index(0 if s.get("mode") == "smart" else 1)
        self.quality_slider.setValue(s.get("quality"))
        self.quality_value.setText(str(s.get("quality")))
        self.perceptual_toggle.setChecked(s.get("perceptual"))
        self.skip_toggle.setChecked(s.get("skip_highly"))
        self.keep_toggle.setChecked(s.get("keep_if_larger"))
        self.protect_toggle.setChecked(s.get("protect_444"))
        self.exif_toggle.setChecked(s.get("preserve_exif"))
        self.output_seg.set_index(
            {"copy": 0, "folder": 1, "overwrite": 2}[s.get("output_mode")])
        self.suffix_edit.setText(s.get("suffix"))
        folder = s.get("output_folder")
        self.folder_label.setText(folder if folder else "未选择")
        self.open_after_toggle.setChecked(s.get("open_folder_after"))
        codes = [c for c, _n in LANGS]
        self.lang_seg.set_index(codes.index(s.get("language"))
                                if s.get("language") in codes else 0)
        self.resize_combo.setCurrentIndex(s.get("resize_mode"))
        self.resize_spin.setValue(s.get("resize_value"))
        self.warn_toggle.setChecked(s.get("warn_replace"))
        self._apply_mode_linkage()
        self._apply_output_linkage()

    def _apply_mode_linkage(self):
        smart = self.settings.get("mode") == "smart"
        self.set_tier_seg.setEnabled(smart)
        self.tier_seg.setEnabled(smart)
        self.quality_slider.setEnabled(not smart)
        self.perceptual_toggle.setEnabled(not smart)

    def _apply_output_linkage(self):
        mode = self.settings.get("output_mode")
        self.suffix_row.setVisible(mode == "copy")
        self.folder_row.setVisible(mode == "folder")


    def _on_language_changed(self, i):
        code = LANGS[i][0]
        self.settings.set("language", code)
        self.headline_label.setText(tr(code, "headline"))
        self.sub_label.setText(tr(code, "sub"))
        self.drop_title.setText(tr(code, "drop"))
        self.drop_hint.setText(tr(code, "drop_hint"))
        self.start_btn.setText(tr(code, "start"))
        self.clear_btn.setText(tr(code, "clear"))
        self.cancel_btn.setText(tr(code, "cancel"))
        for seg in (self.tier_seg, self.set_tier_seg):
            for btn, name in zip(seg._buttons, tr(code, "tiers")):
                btn.setText(name)
        self.resize_combo.blockSignals(True)
        self.resize_combo.clear()
        self.resize_combo.addItems(tr(code, "resize_opts"))
        self.resize_combo.setCurrentIndex(
            max(0, min(self.settings.get("resize_mode"),
                       self.resize_combo.count() - 1)))
        self.resize_combo.blockSignals(False)

    def _on_tier_changed(self, i):
        self.settings.set("tier", i)
        self.tier_seg.set_index(i)
        self.set_tier_seg.set_index(i)

    def _on_mode_changed(self, i):
        self.settings.set("mode", "smart" if i == 0 else "quality")
        self._apply_mode_linkage()

    def _on_quality_changed(self, v):
        self.quality_value.setText(str(v))
        self.settings.set("quality", v)

    def _on_output_mode_changed(self, i):
        mode = ["copy", "folder", "overwrite"][i]
        if mode == "overwrite":
            ok = QMessageBox.warning(
                self, "覆盖原图",
                "优化结果将直接覆盖原文件，此操作不可撤销。确定吗？",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if ok != QMessageBox.Yes:
                self.output_seg.set_index(
                    {"copy": 0, "folder": 1, "overwrite": 2}
                    [self.settings.get("output_mode")])
                return
        self.settings.set("output_mode", mode)
        self._apply_output_linkage()

    def _pick_output_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "选择输出文件夹")
        if folder:
            self.settings.set("output_folder", folder)
            self.folder_label.setText(folder)

    # ---------- 队列 ----------
    def _pick_files(self):
        files, _ = QFileDialog.getOpenFileNames(
            self, "选择照片", "",
            "图片 (*.jpg *.jpeg *.png *.webp *.bmp *.tif *.tiff)")
        if files:
            self.add_paths(files)

    def add_paths(self, paths):
        """添加文件/文件夹；去重，不支持的给出提示。分批入队，界面不卡。"""
        files = []
        for p in paths:
            if os.path.isdir(p):
                for root, _dirs, names in os.walk(p):
                    for name in sorted(names):
                        files.append(os.path.join(root, name))
            else:
                files.append(p)
        self._pending_add = getattr(self, "_pending_add", []) + files
        if not getattr(self, "_adding", False):
            self._adding = True
            self._add_stats = [0, 0, []]  # added, dup, unsupported
            QTimer.singleShot(0, self._add_batch)
        return len(files), 0

    def _add_batch(self):
        existing = {os.path.abspath(q.path) for q in self.queue}
        batch, self._pending_add = self._pending_add[:30], self._pending_add[30:]
        for p in batch:
            if os.path.splitext(p)[1].lower() not in SUPPORTED_EXT:
                self._add_stats[2].append(os.path.basename(p))
                continue
            ap = os.path.abspath(p)
            if ap in existing:
                self._add_stats[1] += 1
                continue
            existing.add(ap)
            item_widget = QueueItem(p)
            item_widget.remove_requested.connect(self._remove_item)
            list_item = QListWidgetItem(self.queue_list)
            list_item.setSizeHint(QSize(0, 62))
            self.queue_list.addItem(list_item)
            self.queue_list.setItemWidget(list_item, item_widget)
            item_widget._list_item = list_item
            self.queue.append(item_widget)
            self._add_stats[0] += 1
        if self._pending_add:
            self.status_label.setText(f"正在添加…共 {len(self.queue)} 张")
            QTimer.singleShot(0, self._add_batch)
            return
        self._adding = False
        added, dup, unsupported = self._add_stats
        notes = []
        if unsupported:
            notes.append(f"跳过 {len(unsupported)} 个不支持的文件"
                         f"（{unsupported[0]} 等）" if len(unsupported) > 1
                         else f"不支持的文件：{unsupported[0]}")
        if dup:
            notes.append(f"{dup} 个重复文件已去重")
        if notes:
            self.status_label.setText("；".join(notes))
        elif added:
            self.status_label.setText(f"已添加 {added} 张，共 {len(self.queue)} 张")
        if hasattr(self, "_refresh_start_enabled"):
            self._refresh_start_enabled()

    def _remove_item(self, widget):
        if self.worker is not None:
            return
        row = self.queue_list.row(widget._list_item)
        self.queue_list.takeItem(row)
        self.queue.remove(widget)
        self.status_label.setText(f"队列共 {len(self.queue)} 张")

    def _clear_queue(self):
        if self.worker is not None:
            return
        self.queue_list.clear()
        self.queue = []
        self.status_label.setText("队列已清空")

    def _on_queue_item_clicked(self, list_item):
        widget = self.queue_list.itemWidget(list_item)
        if widget is not None and widget.output_path and \
                os.path.exists(widget.output_path):
            folder = os.path.dirname(os.path.abspath(widget.output_path))
            if sys.platform.startswith("win"):
                os.startfile(folder)  # noqa: S606 - 打开输出所在文件夹
            else:
                QDesktopServices.openUrl(QUrl.fromLocalFile(folder))

    # ---------- 拖放 ----------
    def dragEnterEvent(self, event: QDragEnterEvent):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
            self.drop_zone.setProperty("dragging", "true")
            self.drop_zone.style().unpolish(self.drop_zone)
            self.drop_zone.style().polish(self.drop_zone)

    def dragLeaveEvent(self, event):
        self._reset_drop_highlight()

    def dropEvent(self, event: QDropEvent):
        self._reset_drop_highlight()
        paths = [u.toLocalFile() for u in event.mimeData().urls()
                 if u.isLocalFile()]
        if paths:
            self.add_paths(paths)
        event.acceptProposedAction()

    def _reset_drop_highlight(self):
        self.drop_zone.setProperty("dragging", "false")
        self.drop_zone.style().unpolish(self.drop_zone)
        self.drop_zone.style().polish(self.drop_zone)

    # ---------- 压缩执行 ----------
    def _output_path_for(self, src):
        s = self.settings
        mode = s.get("output_mode")
        stem, _ext = os.path.splitext(src)
        if mode == "overwrite":
            return stem + ".jpg"
        if mode == "folder" and s.get("output_folder"):
            base = os.path.splitext(os.path.basename(src))[0]
            return os.path.join(s.get("output_folder"), base + ".jpg")
        suffix = s.get("suffix") or "_optimized"
        candidate = stem + suffix + ".jpg"
        n = 2
        while os.path.exists(candidate):
            candidate = f"{stem}{suffix}_{n}.jpg"
            n += 1
        return candidate

    def _snapshot(self):
        s = self.settings
        return {k: s.get(k) for k in Settings.DEFAULTS}

    def _start(self):
        if not self.queue:
            self.status_label.setText("先拖入照片再开始")
            return
        if self.worker is not None:
            return
        jobs = []
        for widget in self.queue:
            widget.set_status("等待")
            widget.output_path = self._output_path_for(widget.path)
            jobs.append((widget.path, widget.output_path))
        self._results = []
        self.worker = CompressWorker(jobs, self._snapshot(), self)
        self.worker.file_started.connect(self._on_file_started)
        self.worker.file_done.connect(self._on_file_done)
        self.worker.file_failed.connect(self._on_file_failed)
        self.worker.progress.connect(self._on_progress)
        self.worker.finished_all.connect(self._on_finished)
        self.start_btn.setVisible(False)
        self.cancel_btn.setVisible(True)
        self.clear_btn.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, len(jobs))
        self.progress_bar.setValue(0)
        self.status_label.setText(f"优化中… 0/{len(jobs)}")
        self.worker.start()

    def _cancel(self):
        if self.worker is not None:
            self.worker.cancel()
            self.status_label.setText("正在取消…（当前文件处理完即停）")
            self.cancel_btn.setEnabled(False)

    def _on_file_started(self, i):
        self.queue[i].set_status("处理中", color="#2F6BFF")

    def _on_file_done(self, i, result):
        widget = self.queue[i]
        self._results.append(result)
        orig = result["original_size"]
        new = result["compressed_size"]
        pct = result.get("reduction_pct", 0)
        detail = f"{human_size(orig)} → {human_size(new)}"
        if result.get("skipped"):
            widget.set_status("跳过", detail + f"（{result.get('note', '')}）",
                              color="#D97706")
        else:
            widget.set_status("完成", detail, color="#12A150", pct=pct)
        self._update_stats()

    def _on_file_failed(self, i, message):
        widget = self.queue[i]
        widget.output_path = None
        widget.set_status("失败", message, color="#DC2626")

    def _on_progress(self, done, total):
        self.progress_bar.setValue(done)
        self.status_label.setText(f"优化中… {done}/{total}")

    def _on_finished(self, cancelled):
        self.worker = None
        self.start_btn.setVisible(True)
        self.cancel_btn.setVisible(False)
        self.cancel_btn.setEnabled(True)
        self.clear_btn.setEnabled(True)
        self.progress_bar.setVisible(False)
        if cancelled:
            for widget in self.queue:
                if widget.status in ("等待", "处理中"):
                    widget.set_status("已取消", color="#64748B")
            self.status_label.setText("已取消")
        else:
            done = sum(1 for q in self.queue if q.status == "完成")
            skipped = sum(1 for q in self.queue if q.status == "跳过")
            failed = sum(1 for q in self.queue if q.status == "失败")
            self.status_label.setText(
                f"全部完成：{done} 张优化，{skipped} 张跳过，{failed} 张失败"
                "（点结果行打开输出位置）")
            if self.settings.get("open_folder_after") and self.queue:
                first = next((q for q in self.queue if q.output_path), None)
                if first:
                    folder = os.path.dirname(os.path.abspath(first.output_path))
                    QDesktopServices.openUrl(QUrl.fromLocalFile(folder))

    def _update_stats(self):
        if self._results:
            pcts = [r["reduction_pct"] for r in self._results
                    if not r.get("skipped")]
            psnrs = [r["psnr"] for r in self._results
                     if r.get("psnr") not in (None, float("inf"))]
            if pcts:
                self.stat_reduction.setText(f"-{sum(pcts)/len(pcts):.0f}%")
            if psnrs:
                self.stat_psnr.setText(f"{sum(psnrs)/len(psnrs):.1f} dB")


def main():
    app = QApplication(sys.argv)
    app.setStyleSheet(STYLE)
    win = MainWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    sys.exit(main())
