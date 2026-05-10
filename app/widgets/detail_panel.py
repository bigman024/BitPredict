"""Detail panel — raw indicator table shown in the Dashboard tab."""

from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget


class DetailPanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)

        self._table = QTableWidget(0, 2)
        self._table.setHorizontalHeaderLabels(["Field", "Value"])
        self._table.horizontalHeader().setStretchLastSection(True)
        self._table.verticalHeader().setVisible(False)
        self._table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._table.setAlternatingRowColors(True)
        self._table.setStyleSheet(
            "QTableWidget { background: #1a1a2e; color: #ecf0f1; gridline-color: #2c3e50; }"
            "QTableWidget::item:alternate { background: #16213e; }"
            "QHeaderView::section { background: #0f3460; color: #ecf0f1; padding: 4px; }"
        )
        layout.addWidget(self._table)

    def update(self, sig: dict):
        _ROWS = [
            ("Signal", sig.get("signal", "—")),
            ("Signal strength", f"{sig.get('signal_strength', 0)}/3"),
            ("Regime", sig.get("regime", "—").replace("_", " ").title()),
            ("Regime note", sig.get("regime_note", "—")),
            ("RSI(14)", f"{sig.get('rsi', 0):.1f}"),
            ("RSI pct rank (90d)", f"{sig.get('rsi_pct_rank', 0):.1%}"),
            ("BB%", f"{sig.get('bb_pct', 0):.3f}"),
            ("MACD hist", f"{sig.get('macd_hist', 0):.0f}"),
            ("ATR dist from MA20", f"{sig.get('atr_dist_ma20', 0):+.2f} ATRs"),
            ("7d realized vol", f"{sig.get('realized_vol_7d', 0):.1%} ann."),
            ("Current price", f"${sig.get('current_price', 0):,.2f}"),
            ("Suggested target", _fmt_price(sig.get("suggested_target"))),
            ("Suggested stop", _fmt_price(sig.get("suggested_stop"))),
            ("Rationale", sig.get("rationale", "—")),
            ("Timestamp", str(sig.get("timestamp", "—"))[:19]),
        ]

        self._table.setRowCount(len(_ROWS))
        for i, (field, value) in enumerate(_ROWS):
            self._table.setItem(i, 0, QTableWidgetItem(field))
            self._table.setItem(i, 1, QTableWidgetItem(str(value)))

        self._table.resizeRowsToContents()


def _fmt_price(v) -> str:
    if v is None:
        return "—"
    return f"${float(v):,.0f}"
