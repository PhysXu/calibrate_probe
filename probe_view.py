"""Lightweight native Qt image panels with pixel-preserving zoom."""

from __future__ import annotations

import numpy as np
from PyQt5 import QtWidgets as W
from PyQt5.QtCore import QPointF, QRectF, Qt
from PyQt5.QtGui import QColor, QIcon, QImage, QLinearGradient, QPainter, QPen, QPixmap

PALETTES = {
    "ember": [
        "081221",
        "231a47",
        "532063",
        "98295d",
        "d84b47",
        "f78d47",
        "ffe599",
        "fffbd8",
    ],
    "ice": ["081425", "11375b", "155879", "15878f", "32b6a1", "94dfba", "e9f8c8"],
    "phase": [
        "27477f",
        "458eb5",
        "98dbcb",
        "f2f1df",
        "f6ad75",
        "c34b57",
        "73366f",
        "27477f",
    ],
    "gray": ["0c1723", "ffffff"],
}


def image_of(array, palette, limits=None, regions=None):
    a = np.asarray(array, dtype=float)
    vals = a[np.isfinite(a)]
    if not vals.size:
        raise ValueError("预览图没有有效像素")
    if limits is None:
        lo, hi = np.percentile(vals, [0.3, 99.7])
    else:
        lo, hi = limits
    if hi <= lo:
        lo, hi = vals.min(), vals.max()
    scaled = np.clip((a - lo) / max(hi - lo, 1.0e-30), 0.0, 1.0)
    stops = np.array([list(bytes.fromhex(h)) for h in PALETTES[palette]])
    ramp = np.stack(
        [
            np.interp(np.linspace(0, 1, 256), np.linspace(0, 1, len(s)), s)
            for s in stops.T
        ],
        axis=-1,
    )
    rgb = ramp[np.uint8(255 * np.nan_to_num(scaled))]
    rgb[~np.isfinite(a)] = [10, 21, 35]
    if regions:
        for mask, color in regions:
            rgb[mask] = 0.52 * rgb[mask] + 0.48 * np.array(color)
    data = np.ascontiguousarray(rgb, dtype="uint8")
    h, w = data.shape[:2]
    return QImage(data.data, w, h, data.strides[0], QImage.Format_RGB888).copy()


def logo(size=128):
    pix = QPixmap(size, size)
    pix.fill(Qt.transparent)
    p = QPainter(pix)
    p.scale(size / 128, size / 128)
    p.setRenderHint(QPainter.Antialiasing)
    grad = QLinearGradient(0, 0, 128, 128)
    grad.setColorAt(0, QColor("#0B3E53"))
    grad.setColorAt(1, QColor("#008778"))
    p.setBrush(grad)
    p.setPen(Qt.NoPen)
    p.drawRoundedRect(QRectF(1, 1, 126, 126), 31, 31)
    p.setBrush(Qt.NoBrush)
    for rad, col, width in [(44, "#65c5b6", 3), (31, "#b4f0d8", 4), (18, "#ffffff", 4)]:
        p.setPen(QPen(QColor(col), width))
        p.drawEllipse(QPointF(64, 64), rad, rad)
    p.setBrush(QColor("#ffc76a"))
    p.setPen(Qt.NoPen)
    p.drawEllipse(QPointF(64, 64), 8, 8)
    p.drawEllipse(QPointF(95, 33), 7, 7)
    p.end()
    return QIcon(pix)


class Canvas(W.QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumSize(105, 95)
        self.setSizePolicy(W.QSizePolicy.Expanding, W.QSizePolicy.Expanding)
        self.setToolTip("滚轮缩放 · 拖动平移 · 双击复位")
        self.image = None
        self.zoom = 1.0
        self.pan = QPointF()
        self.drag = None
        self.circle = None
        self.placeholder = "等待标定"

    def clear(self, txt="等待标定"):
        self.image = None
        self.placeholder = txt
        self.update()

    def show_array(self, array, palette="gray", limits=None, regions=None, circle=None):
        self.image = image_of(array, palette, limits, regions)
        self.markers = []
        self.circle = circle
        self.reset()

    def reset(self):
        self.pan = QPointF()
        self.zoom = 1.0
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#0C1725"))
        p.drawRoundedRect(QRectF(self.rect()), 7, 7)
        if self.image is None:
            p.setPen(QColor("#98AFBD"))
            p.drawText(self.rect(), Qt.AlignCenter, self.placeholder)
            return
        w, h = self.image.width(), self.image.height()
        k = min(self.width() / w, self.height() / h) * self.zoom
        delta = (
            QPointF((self.width() - w * k) / 2, (self.height() - h * k) / 2) + self.pan
        )
        p.setRenderHint(QPainter.SmoothPixmapTransform, k < 5)
        p.drawImage(QRectF(delta.x(), delta.y(), w * k, h * k), self.image)
        if len(self.markers):
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(QColor("#54FADE"), 1.6))
            for my, mx in self.markers:
                p.drawEllipse(delta + QPointF((mx + 0.5) * k, (my + 0.5) * k), 6.0, 6.0)
        if self.circle:
            y, x, r = self.circle
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(QColor("#60FFDC"), 1.4, Qt.DashLine))
            p.drawEllipse(delta + QPointF((x + 0.5) * k, (y + 0.5) * k), r * k, r * k)

    def wheelEvent(self, e):
        if self.image is None:
            return
        z = np.clip(self.zoom * 1.25 ** (e.angleDelta().y() / 120), 1, 32)
        if z == 1:
            self.reset()
            return
        rel = e.position() - QPointF(self.width() / 2, self.height() / 2)
        self.pan = rel - (rel - self.pan) * float(z / self.zoom)
        self.zoom = float(z)
        self.update()

    def mouseDoubleClickEvent(self, e):
        self.reset()

    def mousePressEvent(self, e):
        self.drag = e.localPos()
        self.setCursor(Qt.ClosedHandCursor)

    def mouseMoveEvent(self, e):
        if self.drag is not None and self.zoom > 1:
            self.pan += e.localPos() - self.drag
            self.drag = e.localPos()
            self.update()

    def mouseReleaseEvent(self, e):
        self.drag = None
        self.unsetCursor()


def label(text, role=""):
    item = W.QLabel(text)
    item.setTextFormat(Qt.PlainText)
    if role:
        item.setObjectName(role)
    return item


class Panel(W.QFrame):
    def __init__(self, name):
        super().__init__()
        self.setObjectName("panel")
        grid = W.QVBoxLayout(self)
        grid.setSpacing(7)
        grid.setContentsMargins(12, 10, 12, 10)
        self.title = label(name, "title")
        self.view = Canvas()
        self.note = label("—", "muted")
        self.note.setMinimumWidth(0)
        self.note.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Preferred)
        grid.addWidget(self.title)
        grid.addWidget(self.view, 1)
        grid.addWidget(self.note)

    def caption(self, txt):
        self.note.setText(txt)
        self.note.setToolTip(txt)

    def clear(self):
        self.view.clear()
        self.caption("—")
