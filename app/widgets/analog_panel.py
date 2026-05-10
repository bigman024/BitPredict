"""Analog outcomes bar chart — drawn with QPainter, no matplotlib dependency."""

from __future__ import annotations

import pandas as pd
from PyQt6.QtCore import QRect, QRectF, Qt
from PyQt6.QtGui import QBrush, QColor, QFont, QPainter, QPen
from PyQt6.QtWidgets import QScrollArea, QSizePolicy, QWidget


class AnalogChart(QWidget):
    """Custom widget: horizontal bar chart of 20 analog 14d outcomes."""

    _BAR_HEIGHT = 22
    _BAR_GAP = 4
    _LABEL_WIDTH = 90
    _SCALE_WIDTH = 30
    _PADDING = 12

    def __init__(self, parent=None):
        super().__init__(parent)
        self._analogs: pd.DataFrame = pd.DataFrame()
        self._horizon_col = "outcome_14d"
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_data(self, analogs: pd.DataFrame, horizon: int = 14):
        self._analogs = analogs.copy() if analogs is not None else pd.DataFrame()
        self._horizon_col = f"outcome_{horizon}d"
        self.update()

    def sizeHint(self):
        from PyQt6.QtCore import QSize
        n = max(len(self._analogs), 5)
        h = self._PADDING * 2 + n * (self._BAR_HEIGHT + self._BAR_GAP) + 30
        return QSize(500, h)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor("#1a1a2e"))

        if self._analogs.empty or self._horizon_col not in self._analogs.columns:
            p.setPen(QColor("#7f8c8d"))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "No analog data")
            p.end()
            return

        col = self._horizon_col
        data = self._analogs[["analog_date", "similarity", col]].dropna()
        if data.empty:
            p.setPen(QColor("#7f8c8d"))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "No outcome data")
            p.end()
            return

        outcomes = data[col].values
        max_abs = max(abs(outcomes).max(), 0.01)

        chart_x = self._LABEL_WIDTH + self._PADDING
        chart_w = self.width() - chart_x - self._SCALE_WIDTH - self._PADDING
        if chart_w <= 0:
            p.end()
            return

        zero_x = chart_x + int(chart_w * 0.5)

        # Zero line
        p.setPen(QPen(QColor("#34495e"), 1))
        p.drawLine(zero_x, self._PADDING, zero_x,
                   self._PADDING + len(data) * (self._BAR_HEIGHT + self._BAR_GAP))

        font_sm = QFont("Courier New", 9)
        p.setFont(font_sm)

        for i, row in enumerate(data.itertuples()):
            y = self._PADDING + i * (self._BAR_HEIGHT + self._BAR_GAP)
            outcome = getattr(row, col.replace("-", "_").replace("%", "pct"))
            sim = row.similarity
            date_str = str(row.analog_date)[:10]

            # Date label
            p.setPen(QColor("#7f8c8d"))
            p.drawText(
                QRect(0, y, self._LABEL_WIDTH - 4, self._BAR_HEIGHT),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                date_str,
            )

            # Bar
            fraction = outcome / (2 * max_abs)  # -0.5 to +0.5
            bar_w = abs(int(fraction * chart_w))
            bar_w = min(bar_w, chart_w // 2)

            if outcome >= 0:
                bar_rect = QRect(zero_x, y + 2, bar_w, self._BAR_HEIGHT - 4)
                color = QColor("#2ecc71")
            else:
                bar_rect = QRect(zero_x - bar_w, y + 2, bar_w, self._BAR_HEIGHT - 4)
                color = QColor("#e74c3c")

            p.setBrush(QBrush(color))
            p.setPen(Qt.PenStyle.NoPen)
            p.drawRect(bar_rect)

            # Outcome text on bar
            p.setPen(QColor("white"))
            label = f"{outcome:+.1%}"
            p.drawText(bar_rect, Qt.AlignmentFlag.AlignCenter, label)

        p.end()

    def mouseMoveEvent(self, event):
        if self._analogs.empty:
            self.setToolTip("")
            return
        y = event.pos().y() - self._PADDING
        i = y // (self._BAR_HEIGHT + self._BAR_GAP)
        if 0 <= i < len(self._analogs):
            row = self._analogs.iloc[i]
            col = self._horizon_col
            outcome = row.get(col, float("nan"))
            sim = row.get("similarity", 0)
            self.setToolTip(
                f"Date: {str(row['analog_date'])[:10]}  "
                f"Similarity: {sim:.2%}  "
                f"Outcome: {outcome:+.1%}"
            )
        else:
            self.setToolTip("")


class AnalogPanel(QScrollArea):
    """Scrollable wrapper around AnalogChart."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._chart = AnalogChart()
        self.setWidget(self._chart)
        self.setWidgetResizable(True)
        self.setStyleSheet("background: #1a1a2e; border: none;")

    def set_data(self, analogs: pd.DataFrame, horizon: int = 14):
        self._chart.set_data(analogs, horizon)
        n = max(len(analogs), 5)
        h = 24 + n * (AnalogChart._BAR_HEIGHT + AnalogChart._BAR_GAP) + 30
        self._chart.setMinimumHeight(h)
