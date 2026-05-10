"""Programmatically generate the Bitcoin ₿ icon as a QPixmap."""

from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QBrush, QColor, QFont, QPainter, QPixmap


def btc_icon_pixmap(size: int = 64) -> QPixmap:
    """Return an orange circle with white ₿ text as a QPixmap."""
    px = QPixmap(size, size)
    px.fill(Qt.GlobalColor.transparent)

    p = QPainter(px)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)

    # Orange circle
    p.setBrush(QBrush(QColor("#F7931A")))
    p.setPen(Qt.PenStyle.NoPen)
    p.drawEllipse(0, 0, size, size)

    # White ₿ text
    font = QFont("Arial", int(size * 0.45), QFont.Weight.Bold)
    p.setFont(font)
    p.setPen(QColor("white"))
    p.drawText(px.rect(), Qt.AlignmentFlag.AlignCenter, "₿")

    p.end()
    return px
