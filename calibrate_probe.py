"""Calibrate Probe • drag in a 4D-STEM acquisition or use the synthetic example."""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PyQt5 import QtWidgets as W
from PyQt5.QtCore import QLocale, Qt, QThread, QTimer, QUrl, pyqtSignal
from PyQt5.QtGui import QDesktopServices, QKeySequence

from probe_core import Settings, calibrate, highpass, make_probe, require
from probe_io import H5_TYPES, Source, datasets, export
from probe_view import Panel, label, logo

STYLE = """
QWidget {color:#183345; font-size:13px;}
QWidget#root {background:#EFF4F6;}
QFrame#top, QFrame#footer {background:#fff; border:0;}
QFrame#panel {background:white; border-radius:11px; border:1px solid #DBE5EB;}
QLabel {background:transparent;}
QLabel#brand {font-size:20px; font-weight:700; color:#15354B;}
QLabel#title {font-size:14px; font-weight:600;}
QLabel#muted {font-size:12px; color:#526A7F;}
QLabel#sub {font-weight:600; font-size:12px; color:#14786F;}
QLabel#value {font-size:15px; font-weight:600; color:#08766A;}
QLabel#tag {font-size:12px; background:#DFF5EF; color:#006C60; border-radius:6px; padding:5px 8px;}
QLabel#file {font-size:13px; color:#314E63; font-weight:600;}
QLabel#err {color:#9C381D; font-size:12px; background:#FFF0E5; padding:5px;}
QFrame#rule {background:#E2E9EF; border:0;}
QPushButton {background:white; border-radius:7px; font-weight:500; border:1px solid #C8D6E0; padding:7px 13px;}
QPushButton:hover {background:#EEF8F6; border-color:#7DBCAA;}
QPushButton:pressed {background:#C6EAE1;}
QPushButton#primary {background:#047D70;border:1px solid #047D70;font-weight:600;color:white;}
QPushButton#primary:hover {background:#006659;}
QPushButton#soft {background:#E3F5F1;border:1px solid #B2DED4;color:#006B60;}
QPushButton:disabled, QPushButton#primary:disabled, QPushButton#soft:disabled {color:#8499A9;background:#EDF3F6;border:1px solid #DFE8ED;}
QComboBox,QDoubleSpinBox,QSpinBox,QLineEdit,QPlainTextEdit {background:#FAFCFD; border:1px solid #CFDCE5; border-radius:6px; padding:5px; selection-background-color:#087E70;}
QComboBox:focus,QDoubleSpinBox:focus,QSpinBox:focus,QLineEdit:focus {border:1px solid #009F90;}
QTabWidget::pane {border:0; padding:0;}
QTabBar::tab {background:transparent; color:#536D82; margin-right:8px; border:0; padding:9px 13px; border-bottom:3px solid transparent;}
QTabBar::tab:selected {color:#007C6E; font-weight:600; border-bottom:3px solid #008978;}
QProgressBar {background:#E1EBEF; border:0; border-radius:3px; height:6px;}
QProgressBar::chunk {background:#079884; border-radius:3px;}
QToolTip {background:#143548; color:white; border:0; padding:5px;}
QScrollArea {background:transparent;border:0;}
"""


def spin(lo, hi, value, digits=0, unit=""):
    s = W.QDoubleSpinBox() if digits else W.QSpinBox()
    if digits:
        s.setDecimals(digits)
        s.setSingleStep(1 if digits < 3 else 10.0 ** (-digits + 1))
    s.setRange(lo, hi)
    s.setValue(value)
    s.setKeyboardTracking(False)
    if unit:
        s.setSuffix("  " + unit)
    return s


def button(title, slot, kind=""):
    w = W.QPushButton(title)
    w.setObjectName(kind)
    w.clicked.connect(slot)
    return w


def rule():
    w = W.QFrame()
    w.setObjectName("rule")
    w.setFixedHeight(1)
    return w


def options(texts, index):
    w = W.QComboBox()
    w.addItems(texts)
    w.setCurrentIndex(index)
    return w


def advanced(parent, cfg):
    dialog = W.QDialog(parent)
    dialog.setWindowTitle("分区与拟合设置")
    form = W.QFormLayout(dialog)
    form.setContentsMargins(22, 18, 22, 18)
    form.setVerticalSpacing(10)
    deep = spin(1, 500, cfg.deep_steps, unit="步")
    inside = spin(1, 500, cfg.interior_steps, unit="步")
    adf = spin(0, 10000, cfg.dark_radius or 0, 2, "px")
    threshold = spin(0, 0.99999999, cfg.threshold or 0, 8)
    adf.setSpecialValueText("自动")
    threshold.setSpecialValueText("自动 · Otsu")
    smooth = spin(0.01, 20, cfg.smooth, 2, "步")
    swap = options(
        ["自动", "保持原轴序", "交换 qy 与 qx"],
        ["auto", False, True].index(cfg.transpose),
    )
    branch = options(
        ["自动 · iCOM 与 ADF", "基本解 (0°)", "相反方向 (180°)"],
        ["auto", 0, 180].index(cfg.branch),
    )
    order = spin(4, 6, cfg.order)
    freq = W.QPlainTextEdit()
    freq.setPlaceholderText("留空自动选峰。手动时每行输入 qy, qx（1/Å），至少四行。")
    freq.setPlainText(
        "\n".join(f"{a:.10g}, {b:.10g}" for a, b in (cfg.frequencies or []))
    )
    freq.setFixedSize(305, 110)
    for name, w in [
        ("深真空距边缘", deep),
        ("片内距边缘", inside),
        ("虚拟 ADF 内半径", adf),
        ("ADF 分区阈值", threshold),
        ("质心平滑 σ", smooth),
        ("探测器轴序", swap),
        ("180° 分支", branch),
        ("像差最高阶", order),
        ("片内空间频率", freq),
    ]:
        form.addRow(name, w)
    bar = W.QDialogButtonBox()
    bar.addButton("取消", W.QDialogButtonBox.RejectRole)
    bar.addButton("应用", W.QDialogButtonBox.AcceptRole)
    bar.rejected.connect(dialog.reject)
    bar.accepted.connect(dialog.accept)
    form.addRow(bar)
    if not dialog.exec_():
        return cfg
    q = tuple(
        tuple(map(float, line.replace(",", " ").replace("，", " ").split()))
        for line in freq.toPlainText().splitlines()
        if line.strip()
    )
    require(
        not q or (len(q) >= 4 and all(len(x) == 2 for x in q)),
        "每行请输入两个数，至少四行。",
    )
    return replace(
        cfg,
        deep_steps=deep.value(),
        interior_steps=inside.value(),
        dark_radius=adf.value() or None,
        threshold=threshold.value() or None,
        smooth=smooth.value(),
        transpose=["auto", False, True][swap.currentIndex()],
        branch=["auto", 0, 180][branch.currentIndex()],
        order=order.value(),
        frequencies=q or None,
    )


class Task(QThread):
    progress = pyqtSignal(int, str)
    preview = pyqtSignal(object)

    def __init__(self, fn):
        super().__init__()
        self.fn = fn
        self.previous = None
        self.error = None
        self.result = None

    def tick(self, pct, msg):
        if self.isInterruptionRequested():
            raise InterruptedError("已取消标定")
        if self.previous != (pct, msg):
            self.previous = pct, msg
            self.progress.emit(pct, msg)

    def run(self):
        try:
            self.result = self.fn(self)
        except Exception as e:
            self.error = e


def compute(task, src, cfg, k):
    task.tick(1, "正在生成示例" if src.path is None else "正在读取衍射数据")
    stamp = src.stamp()
    with src.open() as raw:
        cal = calibrate(raw, cfg, task.tick, task.preview.emit)
        task.tick(98, "生成复数探针")
        require(src.stamp() == stamp, "计算期间文件发生变化，请重新打开。")
        return cal, make_probe(cal, k), raw if src.path is None else None, stamp


class Window(W.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Calibrate Probe   ·   4D-STEM")
        self.setWindowIcon(logo())
        self.resize(1220, 850)
        self.setMinimumSize(940, 695)
        self.setAcceptDrops(True)
        self.task = None
        self.source = Source()
        self.cfg = Settings()
        self.cal = self.mode = self.demo = self.stamp = self.folder = None
        self.root = W.QWidget()
        self.root.setObjectName("root")
        self.setCentralWidget(self.root)
        page = W.QVBoxLayout(self.root)
        page.setContentsMargins(0, 0, 0, 0)
        page.setSpacing(0)
        top = W.QFrame()
        top.setObjectName("top")
        header = W.QHBoxLayout(top)
        header.setContentsMargins(18, 12, 18, 12)
        header.setSpacing(12)
        badge = label("")
        badge.setPixmap(logo().pixmap(38, 38))
        header.addWidget(badge)
        header.addWidget(label("Calibrate Probe", "brand"))
        header.addWidget(label("4D-STEM", "tag"))
        header.addStretch()
        self.demo_button = button("合成示例", self.example)
        self.open_button = button("打开数据…", self.choose_file)
        self.save_button = button("导出探针…", self.choose_export, "primary")
        for w in [self.demo_button, self.open_button, self.save_button]:
            header.addWidget(w)
        page.addWidget(top)
        page.addWidget(rule())
        body = W.QHBoxLayout()
        body.setContentsMargins(15, 11, 15, 12)
        body.setSpacing(16)
        page.addLayout(body, 1)
        side = W.QFrame()
        side.setObjectName("panel")
        side.setFixedWidth(274)
        sidebar = W.QVBoxLayout(side)
        sidebar.setSpacing(11)
        sidebar.setContentsMargins(16, 16, 16, 16)
        sidebar.addWidget(label("输入数据", "title"))
        self.fname = label("合成晶格 · 18°", "file")
        self.fname.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Preferred)
        self.shape = label("96 × 96  /  48 × 48", "muted")
        sidebar.addWidget(self.fname)
        sidebar.addWidget(self.shape)
        sidebar.addWidget(rule())
        sidebar.addWidget(label("实验与探针", "title"))
        form = W.QFormLayout()
        form.setLabelAlignment(Qt.AlignLeft)
        form.setFieldGrowthPolicy(W.QFormLayout.AllNonFixedFieldsGrow)
        form.setHorizontalSpacing(12)
        form.setVerticalSpacing(9)
        self.kv = spin(0.1, 3000, 60, 1, "kV")
        self.angle = spin(0.01, 500, 32, 2, "mrad")
        self.step = spin(0.000001, 1e3, 0.03125, 6, "nm")
        self.k = spin(1, 64, 3)
        self.npix = spin(0, 8192, 0, unit="px")
        self.npix.setSingleStep(2)
        self.npix.setSpecialValueText("全帧")
        self.npix.setToolTip(
            "设为 0 保留全部衍射像素。正偶数按盘中心取窗，扫描点不变。"
        )
        self.inputs = [self.kv, self.angle, self.step, self.npix, self.k]
        for title, w in zip(
            ["加速电压", "会聚半角", "扫描步长", "探针边长", "模式数"], self.inputs
        ):
            form.addRow(title, w)
        sidebar.addLayout(form)
        self.settings_button = button("分区与拟合设置…", self.change_settings)
        sidebar.addWidget(self.settings_button)
        self.fit_button = button("开始标定", self.start, "primary")
        self.fit_button.setMinimumHeight(37)
        sidebar.addWidget(self.fit_button)
        sidebar.addWidget(rule())
        sidebar.addWidget(label("标定读数", "title"))
        numbers = W.QGridLayout()
        numbers.setVerticalSpacing(8)
        self.values = []
        for i, key in enumerate(
            ["扫描旋转", "光阑半径", "角采样", "实空间采样", "相干参数 σ"]
        ):
            val = label("—", "value")
            numbers.addWidget(label(key, "muted"), i, 0)
            numbers.addWidget(val, i, 1, Qt.AlignRight)
            self.values.append(val)
        sidebar.addLayout(numbers)
        sidebar.addStretch()
        self.counts = label("保留全部扫描点", "sub")
        sidebar.addWidget(self.counts)
        scroller = W.QScrollArea()
        scroller.setWidgetResizable(True)
        scroller.setWidget(side)
        scroller.setFixedWidth(288)
        scroller.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        body.addWidget(scroller)
        self.tabs = W.QTabWidget()
        body.addWidget(self.tabs, 1)
        tab = W.QWidget()
        layout = W.QGridLayout(tab)
        layout.setContentsMargins(0, 12, 0, 0)
        layout.setSpacing(12)
        self.adf = Panel("虚拟 ADF  ·  标定分区")
        self.disk = Panel("真空衍射  ·  光阑轮廓")
        layout.addWidget(self.adf, 0, 0, 1, 3)
        layout.addWidget(self.disk, 0, 3, 1, 3)
        self.thumbs = [Panel(f"模式 0{i + 1}") for i in range(3)]
        for i, t in enumerate(self.thumbs):
            layout.addWidget(t, 1, 2 * i, 1, 2)
        for i in range(6):
            layout.setColumnStretch(i, 1)
        layout.setRowStretch(0, 4)
        layout.setRowStretch(1, 3)
        self.tabs.addTab(tab, "总览")
        optics = W.QWidget()
        grid = W.QGridLayout(optics)
        grid.setContentsMargins(0, 12, 0, 0)
        grid.setSpacing(10)
        self.optics = [
            Panel(x)
            for x in [
                "iCOM  ·  去背景",
                "真空光阑振幅",
                "瞳面像差相位",
                "片内 iCOM 频谱",
            ]
        ]
        for i, p in enumerate(self.optics):
            grid.addWidget(p, i // 2, i % 2)
        self.tabs.addTab(optics, "光阑与像差")
        modes = W.QWidget()
        ml = W.QVBoxLayout(modes)
        ml.setContentsMargins(0, 12, 0, 0)
        b = W.QHBoxLayout()
        self.select = W.QComboBox()
        self.select.setMinimumWidth(160)
        self.select.currentIndexChanged.connect(self.draw_mode)
        b.addWidget(label("选择模式", "title"))
        b.addWidget(self.select)
        b.addStretch()
        self.retain = label("", "sub")
        b.addWidget(self.retain)
        ml.addLayout(b)
        panels = W.QHBoxLayout()
        self.intensity = Panel("实空间强度  |P|²")
        self.phase = Panel("实空间相位  arg P")
        for p in (self.intensity, self.phase):
            panels.addWidget(p)
        ml.addLayout(panels, 1)
        ml.addWidget(
            label(
                "滚轮缩放  ·  拖动平移  ·  双击复位     各模式按自身峰值显示", "muted"
            )
        )
        self.tabs.addTab(modes, "全部模式")
        tab = W.QWidget()
        vl = W.QVBoxLayout(tab)
        vl.setContentsMargins(0, 12, 0, 0)
        self.report = W.QPlainTextEdit()
        self.report.setReadOnly(True)
        self.report.setPlaceholderText("标定后显示扫描矩阵、频率、像差系数和模式功率。")
        vl.addWidget(self.report)
        foot = W.QHBoxLayout()
        self.copy_button = button("复制 init_params", self.copy_yaml, "soft")
        self.reveal_button = button("打开导出目录", self.reveal)
        foot.addWidget(self.copy_button)
        foot.addWidget(self.reveal_button)
        foot.addStretch()
        vl.addLayout(foot)
        self.tabs.addTab(tab, "参数与导出")
        footer = W.QFrame()
        footer.setObjectName("footer")
        footerlayout = W.QHBoxLayout(footer)
        footerlayout.setContentsMargins(18, 8, 18, 8)
        self.status = label("拖入四维 NPY 或 HDF5 数据", "muted")
        self.status.setWordWrap(True)
        self.progress = W.QProgressBar()
        self.progress.setFixedSize(154, 6)
        self.progress.setTextVisible(False)
        self.cancel = button("取消", self.stop)
        footerlayout.addWidget(self.status, 1)
        footerlayout.addWidget(self.progress)
        footerlayout.addWidget(self.cancel)
        page.addWidget(rule())
        page.addWidget(footer)
        self.setStyleSheet(STYLE)
        self.open_button.setShortcut(QKeySequence.Open)
        self.save_button.setShortcut(QKeySequence.Save)
        for w in self.inputs[:-1]:
            w.valueChanged.connect(self.invalidate)
        self.k.valueChanged.connect(self.remix)
        self.refresh()

    def refresh(self):
        free = self.task is None
        for w in [
            *self.inputs,
            self.settings_button,
            self.open_button,
            self.demo_button,
            self.fit_button,
        ]:
            w.setEnabled(free)
        self.cancel.setVisible(not free and self.job == "fit")
        self.save_button.setEnabled(free and self.mode is not None)
        for w in (self.copy_button, self.reveal_button):
            w.setEnabled(free and self.folder is not None)
        self.fit_button.setText("重新标定" if self.cal is not None else "开始标定")

    def message(self, text, failed=False):
        self.status.setText(text)
        self.status.setToolTip(text)
        self.status.setObjectName("err" if failed else "muted")
        self.status.style().unpolish(self.status)
        self.status.style().polish(self.status)

    def invalidate(self):
        self.cal = self.mode = self.folder = self.demo = None
        self.report.clear()
        self.select.clear()
        self.retain.clear()
        for p in [
            self.adf,
            self.disk,
            *self.optics,
            *self.thumbs,
            self.intensity,
            self.phase,
        ]:
            p.clear()
        for lab in self.values:
            lab.setText("—")
        self.counts.setText("保留全部扫描点")
        self.progress.setValue(0)
        self.message("请核对实验参数，点击“开始标定”。")
        self.refresh()

    def change_settings(self):
        try:
            cfg = advanced(self, self.cfg)
            if cfg != self.cfg:
                self.cfg = cfg
                self.invalidate()
        except ValueError as e:
            self.message(str(e), True)

    def example(self):
        self.cfg = Settings()
        for w, val in zip(self.inputs, [60, 32, 0.03125, 0, 3]):
            w.setValue(val)
        self.source = Source()
        self.fname.setText("合成晶格  ·  已知旋转 +18°")
        self.fname.setToolTip("")
        self.shape.setText("96 × 96   /   48 × 48 px")
        self.start()

    def dragEnterEvent(self, e):
        if (
            self.task is None
            and e.mimeData().hasUrls()
            and e.mimeData().urls()[0].isLocalFile()
        ):
            e.acceptProposedAction()

    def dropEvent(self, e):
        if self.task is None:
            self.load(e.mimeData().urls()[0].toLocalFile())

    def choose_file(self):
        path, _ = W.QFileDialog.getOpenFileName(
            self,
            "打开 4D-STEM",
            "",
            "衍射数据 (*.npy *.h5 *.hdf5);;全部文件 (*)",
        )
        if path:
            self.load(path)

    def load(self, path):
        if self.task is not None:
            return
        try:
            p = Path(path).expanduser().resolve()
            src = Source(p)
            require(p.is_file(), "数据文件不存在。")
            if p.suffix.lower() in H5_TYPES:
                data = datasets(p)
                pick = 0
                if len(data) > 1:
                    opts = [f"{key}    {shape}" for key, shape in data]
                    name, ok = W.QInputDialog.getItem(
                        self, "选择四维数据", "HDF5 数据集", opts, 0, False
                    )
                    if not ok:
                        return
                    pick = opts.index(name)
                src = Source(p, data[pick][0])
            elif p.suffix.lower() == ".npy":
                a = np.load(p, mmap_mode="r", allow_pickle=False)
                if a.ndim == 3:
                    y, ok = W.QInputDialog.getInt(
                        self,
                        "展平帧列表",
                        "慢扫描轴 Y 的点数",
                        max(1, int(np.sqrt(len(a)))),
                        1,
                        len(a),
                    )
                    if not ok:
                        return
                    require(len(a) % y == 0, "总帧数不能被 Y 整除。")
                    src = Source(p, grid=(y, len(a) // y))
                del a
            else:
                raise ValueError("支持 NPY 与 HDF5 容器。")
            with src.open() as raw:
                require(
                    raw.ndim == 4 and raw.dtype.kind in "fiu",
                    "需要四维实数衍射数据 [Y,X,qy,qx]。",
                )
                sy, sx, hy, hx = raw.shape
                require(
                    min(raw.shape) >= 16 and hy == hx,
                    "每轴至少 16 像素，衍射帧必须为正方形。",
                )
                avg = np.mean(
                    raw[:: max(1, sy // 10), :: max(1, sx // 10)],
                    axis=(0, 1),
                    dtype="f8",
                )
                require(np.isfinite(avg).all(), "抽样衍射图存在 NaN 或无穷值。")
            self.source = src
            self.invalidate()
            self.tabs.setCurrentIndex(0)
            self.fname.setText(
                self.fname.fontMetrics().elidedText(p.name, Qt.ElideMiddle, 230)
            )
            self.fname.setToolTip(str(p) + "\n" + (src.key or ""))
            self.shape.setText(f"{sy} × {sx}   /   {hy} × {hx} px")
            self.disk.view.show_array(avg, "ember")
            self.disk.caption("抽样平均衍射图  ·  尚未标定")
            self.message(
                "已载入文件。参数沿用当前面板，请核对电压、半角、步长和高级设置后开始标定。"
            )
        except Exception as e:
            self.message(f"未打开文件，仍保留之前的数据。{e}", True)

    def start(self):
        if self.task is not None:
            return
        self.invalidate()
        self.tabs.setCurrentIndex(0)
        self.cfg = replace(
            self.cfg,
            kv=self.kv.value(),
            angle=self.angle.value(),
            step_nm=self.step.value(),
            window=self.npix.value() or None,
        )
        source, cfg, k = self.source, self.cfg, self.k.value()
        self.launch("fit", lambda task: compute(task, source, cfg, k))

    def launch(self, job, fn):
        self.job = job
        self.task = Task(fn)
        self.task.progress.connect(self.update_status)
        self.task.preview.connect(self.draw_masks)
        self.task.finished.connect(self.finish)
        self.refresh()
        self.task.start()

    def stop(self):
        if self.task and self.job == "fit":
            self.task.requestInterruption()
            self.message("正在取消，请稍候…")

    def update_status(self, pct, msg):
        self.progress.setValue(pct)
        self.message(f"{msg}    {pct}%")

    def finish(self):
        task = self.task
        self.task = None
        task.deleteLater()
        try:
            if task.error:
                raise task.error
            if self.job == "fit":
                self.cal, self.mode, self.demo, self.stamp = task.result
                self.draw_result()
            elif self.job == "save":
                self.folder = task.result
                self.tabs.setCurrentIndex(3)
                self.update_report()
                self.message(
                    f"回读检查通过，已导出到 {self.folder.name}。可以复制 init_params。"
                )
            self.progress.setValue(100)
        except Exception as e:
            self.progress.setValue(0)
            self.message(
                str(e) or type(e).__name__, not isinstance(e, InterruptedError)
            )
        self.refresh()

    def draw_masks(self, d):
        self.adf.view.show_array(
            d["adf"], regions=[(d["bg"], (1, 214, 189)), (d["inside"], (255, 145, 51))]
        )
        self.adf.caption(
            f"青色  深真空 {d['bg'].sum():,}    /    橙色  片内 {d['inside'].sum():,}"
        )
        if "avg" in d:
            self.disk.view.show_array(
                d["avg"], "ember", circle=(*d["center0"], d["radius0"])
            )
            self.disk.caption(f"初始明场盘   r = {d['radius0']:.2f} px")

    def draw_result(self):
        c = self.cal
        for w, t in zip(
            self.values,
            [
                f"{c['theta']:+.3f}°",
                f"{c['radius']:.3f} px",
                f"{c['da']:.4f} mrad/px",
                f"{c['dx']:.5f} Å/px",
                f"{c['sigma']:.4f}",
            ],
        ):
            w.setText(t)
        self.counts.setText(f"保留全部 {len(c['scan']):,} 个扫描位置")
        y, x = c["center"] - c["crop"][:2]
        self.disk.view.show_array(c["vac"], "ember", circle=(y, x, c["radius"]))
        self.disk.caption(
            f"盘中心  Y {y:.2f}  ·  X {x:.2f} px      半径 {c['radius']:.2f} px"
        )
        ic, amp, chi, freq = self.optics
        ic.view.show_array(highpass(c["icom"]))
        ic.caption(f"扫描至衍射 {c['theta']:+.3f}°    /    分支 {c['branch']}°")
        amp.view.show_array(c["amplitude"], "ice")
        amp.caption(f"真空平均强度开方   /   {c['crop'][-1]} × {c['crop'][-1]} px")
        chi.view.show_array(
            np.where(c["support"], np.angle(np.exp(1j * c["chi"])), np.nan),
            "phase",
            (-np.pi, np.pi),
        )
        chi.caption(f"−π 至 +π rad    /    {c['cfg'].order} 阶多项式")
        spec = c["spectrum"]
        freq.view.show_array(np.log1p(spec / max(np.median(spec), 1.0e-18)), "ember")
        freq.view.markers = (c["Q"] * c["step_A"] + 0.5) * np.array(spec.shape)
        freq.caption(f"青圈为拟合频率    /    相关中位数 {np.median(c['corr']):.3f}")
        self.present_modes()

    def remix(self):
        if self.cal is None or self.task is not None:
            return
        self.folder = None
        try:
            self.mode = make_probe(self.cal, self.k.value())
            self.present_modes()
        except ValueError as e:
            self.mode = None
            self.report.clear()
            self.select.clear()
            self.retain.clear()
            for p in [*self.thumbs, self.intensity, self.phase]:
                p.clear()
            self.message(str(e), True)
        self.refresh()

    def present_modes(self):
        m = self.mode
        self.select.blockSignals(True)
        self.select.clear()
        for i, p in enumerate(m["power"]):
            self.select.addItem(f"模式 {i + 1:02d}   ·   {100 * p:.4f}%")
        self.select.blockSignals(False)
        self.draw_mode(0)
        self.retain.setText(f"截断前累计能量  {m['retained']:.5%}")
        for i, panel in enumerate(self.thumbs):
            if i >= len(m["power"]):
                panel.title.setText(f"模式 {i + 1:02d}")
                panel.clear()
                panel.view.clear("未选用")
            else:
                panel.title.setText(f"模式 {i + 1:02d}    ·    {m['power'][i]:.3%}")
                self.draw_intensity(panel, m["probe"][i])
        self.update_report()
        weak = np.min(self.cal["corr"]) < 0.7
        self.message(
            (
                "部分频率相关性较弱，请核对分区和拟合详情。"
                if weak
                else "标定完成，强度与正交性检查通过。"
            )
            + "   可调整模式数，或导出到新目录。",
            weak,
        )

    def draw_intensity(self, panel, p):
        power = abs(p) ** 2
        panel.view.show_array(np.sqrt(power / power.max()), "ember", (0, 1))
        panel.title.setToolTip("按各自峰值归一，强度开平方以显示弱信号")
        panel.caption(f"强度开方显示   /   视野 {p.shape[-1] * self.cal['dx']:.1f} Å")

    def draw_mode(self, i):
        if i < 0 or self.mode is None:
            return
        p = self.mode["probe"][i]
        self.draw_intensity(self.intensity, p)
        mask = abs(p) ** 2 > 1e-3 * abs(p).max() ** 2
        self.phase.view.show_array(
            np.where(mask, np.angle(p), np.nan), "phase", (-np.pi, np.pi)
        )
        self.phase.caption("−π 至 +π rad  ·  隐藏峰值 0.1% 以下区域")

    def update_report(self):
        c, m = self.cal, self.mode
        md = [
            f"探测器转置   {'是' if c['swap'] else '否'}       最小旋度分支 {c['branch']}°       基本解与 ADF 相关 {c['rho']:+.4f}",
            f"平均绝对旋度最小值     原轴序 {c['scores'][0]:.6g}       交换轴序 {c['scores'][1]:.6g}",
            f"角度 {c['theta']:+.5f}°       电子波长 {c['lam_A']:.6f} Å        dx {c['dx']:.7f} Å/px",
            f"光阑半径 {c['radius']:.4f} px       总帧数 {len(c['scan']):,}      仅标定排除 {c['bad'].sum():,} 帧",
            f"ADF 阈值 {c['threshold']:.8g}     内半径 {c['inner_adf']:.3f} px     负值占比 {c['negative']:.4%}",
            "",
            "扫描仿射矩阵 (Y, X)",
            np.array2string(c["M"], precision=8),
            "",
            "模式占比   " + "   /   ".join(f"{p:.5%}" for p in m["power"]),
            f"截断保留 {m['retained']:.6%}     强度误差 {m['intensity_error']:.3g}      正交误差 {m['orthogonality_error']:.3g}",
            "",
            "频率 (qy, qx) / Å⁻¹      归一化相关",
        ]
        md.extend(
            f"{qy:+.6f}   {qx:+.6f}      {r:.5f}  {'较弱' if r < 0.7 else ''}"
            for (qy, qx), r in zip(c["Q"], c["corr"])
        )
        md.extend(["", "像差多项式系数 / rad（非显微镜 Cnm 读数）"])
        md.extend(
            f"n={n}   m={l}   {kind}    {v:+.6f}"
            for (n, l, kind), v in zip(c["terms"], c["p"][5:])
        )
        if self.folder:
            md = [
                f"已导出到 {self.folder}",
                "请把 init_params.yaml 中的同名项合并到 PtyRAD 配置。",
                "",
            ] + md
        self.report.setPlainText("\n".join(md))

    def choose_export(self):
        if self.mode is None or self.task is not None:
            return
        folder = W.QFileDialog.getExistingDirectory(
            self, "选择输出目录，将在其中新建标定文件夹"
        )
        if folder:
            self.save_to(folder)

    def save_to(self, folder):
        src, stamp, c, m, example = (
            self.source,
            self.stamp,
            self.cal,
            self.mode,
            self.demo,
        )

        def save(task):
            task.tick(95, "写入并回读 HDF5")
            return export(folder, src, stamp, c, m, example)

        self.launch("save", save)

    def copy_yaml(self):
        if self.folder:
            try:
                W.QApplication.clipboard().setText(
                    (self.folder / "init_params.yaml").read_text(encoding="utf-8")
                )
                self.message("已复制配置片段，请合并到已有 init_params 中。")
            except OSError as e:
                self.message(str(e), True)

    def reveal(self):
        if self.folder:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.folder)))

    def closeEvent(self, event):
        if self.task is not None:
            self.stop()
            event.ignore()
            self.message("正在结束后台任务，请稍后关闭。")
        else:
            event.accept()


def main():
    parser = argparse.ArgumentParser(description="Calibrate Probe")
    parser.add_argument("source", nargs="?", type=Path)
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="用合成数据离屏验证界面、拟合及 HDF5 导出",
    )
    args = parser.parse_args()
    if args.self_test:
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
    QLocale.setDefault(QLocale.c())
    W.QApplication.setAttribute(Qt.AA_EnableHighDpiScaling)
    W.QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps)
    app = W.QApplication(sys.argv[:1])
    app.setStyle("Fusion")
    app.setApplicationName("Calibrate Probe")
    window = Window()
    window.show()
    if args.self_test:
        with TemporaryDirectory() as folder:

            def check():
                if window.task is not None:
                    return
                if window.job == "fit" and window.mode is not None:
                    if abs(window.cal["theta"] - 18) < 0.5 and window.mode[
                        "probe"
                    ].shape == (3, 48, 48):
                        window.save_to(folder)
                        return
                ok = (
                    window.folder is not None
                    and (window.folder / "probe_3m.h5").is_file()
                )
                if sys.stdout:
                    print(window.status.text())
                app.exit(0 if ok else 1)

            timer = QTimer(window)
            timer.timeout.connect(check)
            window.example()
            timer.start(50)
            return app.exec_()
    if args.source:
        window.load(args.source)
    else:
        QTimer.singleShot(0, window.example)
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
