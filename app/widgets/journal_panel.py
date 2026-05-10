"""Trading journal panel — mandatory before logging any trade.

Storage: ~/.bitpredict/journal.json
Required fields before log button activates: reason (non-empty), actual_size_pct (≤ suggested).
After 10 closed trades: surfaces hit rate vs. backtested 64.9%.
After 20 closed trades: surfaces P&L vs. buy-and-hold.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

_JOURNAL_PATH = Path.home() / ".bitpredict" / "journal.json"
_BACKTESTED_WIN_RATE = 0.649


def _load_journal() -> list[dict]:
    try:
        return json.loads(_JOURNAL_PATH.read_text())
    except Exception:
        return []


def _save_journal(trades: list[dict]) -> None:
    _JOURNAL_PATH.parent.mkdir(parents=True, exist_ok=True)
    _JOURNAL_PATH.write_text(json.dumps(trades, indent=2))


class JournalPanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._trades: list[dict] = _load_journal()
        self._current_signal: dict = {}
        self._build_ui()
        self._refresh_history()

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 8, 12, 8)
        root.setSpacing(8)

        title = QLabel("Trading Journal")
        title.setStyleSheet("font-size: 13px; font-weight: bold; color: #ecf0f1;")
        root.addWidget(title)

        sub = QLabel(
            "Log every trade before you enter. Required fields: reason and actual position size. "
            "Log button stays disabled until all fields are valid."
        )
        sub.setWordWrap(True)
        sub.setStyleSheet("font-size: 10px; color: #7f8c8d; margin-bottom: 4px;")
        root.addWidget(sub)

        # ── Log new trade form ──────────────────────────────────────────────
        form_box = QGroupBox("Log New Trade")
        form_box.setStyleSheet(
            "QGroupBox { border: 1px solid #2c3e50; border-radius: 4px; "
            "margin-top: 6px; color: #bdc3c7; font-size: 11px; } "
            "QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 3px; }"
        )
        form_layout = QVBoxLayout(form_box)
        form_layout.setSpacing(6)

        # Pre-filled signal info (read-only display)
        self._signal_info = QLabel("No BUY signal active — form pre-fills when signal fires.")
        self._signal_info.setWordWrap(True)
        self._signal_info.setStyleSheet("font-size: 11px; color: #2ecc71;")
        form_layout.addWidget(self._signal_info)

        # Entry price
        ep_row = QHBoxLayout()
        ep_row.addWidget(QLabel("Entry price ($):"))
        self._entry_price_edit = QLineEdit()
        self._entry_price_edit.setPlaceholderText("e.g. 95000")
        self._entry_price_edit.setStyleSheet("background: #16213e; color: #ecf0f1; padding: 3px;")
        ep_row.addWidget(self._entry_price_edit)
        form_layout.addLayout(ep_row)

        # Suggested vs actual position size
        sz_row = QHBoxLayout()
        sz_row.addWidget(QLabel("Suggested size (%):"))
        self._suggested_size_label = QLabel("—")
        self._suggested_size_label.setStyleSheet("color: #bdc3c7;")
        sz_row.addWidget(self._suggested_size_label)
        sz_row.addSpacing(16)
        sz_row.addWidget(QLabel("Your size (%):"))
        self._actual_size_spin = QSpinBox()
        self._actual_size_spin.setRange(1, 10)
        self._actual_size_spin.setValue(5)
        self._actual_size_spin.setStyleSheet("background: #16213e; color: #ecf0f1; padding: 3px;")
        self._actual_size_spin.valueChanged.connect(self._validate_form)
        sz_row.addWidget(self._actual_size_spin)
        form_layout.addLayout(sz_row)

        # Target / stop (pre-filled, editable)
        tgt_row = QHBoxLayout()
        tgt_row.addWidget(QLabel("Target ($):"))
        self._target_edit = QLineEdit()
        self._target_edit.setStyleSheet("background: #16213e; color: #ecf0f1; padding: 3px;")
        tgt_row.addWidget(self._target_edit)
        tgt_row.addSpacing(12)
        tgt_row.addWidget(QLabel("Stop ($):"))
        self._stop_edit = QLineEdit()
        self._stop_edit.setStyleSheet("background: #16213e; color: #ecf0f1; padding: 3px;")
        tgt_row.addWidget(self._stop_edit)
        form_layout.addLayout(tgt_row)

        # Reason (required, non-empty)
        form_layout.addWidget(QLabel("Reason (required):"))
        self._reason_edit = QTextEdit()
        self._reason_edit.setPlaceholderText(
            "Why are you taking this trade? (cannot be empty)"
        )
        self._reason_edit.setFixedHeight(60)
        self._reason_edit.setStyleSheet(
            "background: #16213e; color: #ecf0f1; padding: 3px;"
        )
        self._reason_edit.textChanged.connect(self._validate_form)
        form_layout.addWidget(self._reason_edit)

        # Log button
        btn_row = QHBoxLayout()
        btn_row.addStretch()
        self._log_btn = QPushButton("Log Trade")
        self._log_btn.setEnabled(False)
        self._log_btn.setStyleSheet(
            "QPushButton { background: #27ae60; color: #ecf0f1; border: none; "
            "border-radius: 4px; padding: 6px 20px; font-weight: bold; }"
            "QPushButton:disabled { background: #2c3e50; color: #7f8c8d; }"
            "QPushButton:hover:enabled { background: #2ecc71; }"
        )
        self._log_btn.clicked.connect(self._log_trade)
        btn_row.addWidget(self._log_btn)
        form_layout.addLayout(btn_row)

        root.addWidget(form_box)

        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setStyleSheet("color: #2c3e50;")
        root.addWidget(sep)

        # ── Trade history ───────────────────────────────────────────────────
        history_hdr = QLabel("Trade History")
        history_hdr.setStyleSheet("font-size: 12px; font-weight: bold; color: #bdc3c7;")
        root.addWidget(history_hdr)

        # Close open trade row
        close_row = QHBoxLayout()
        close_row.addWidget(QLabel("Exit price ($):"))
        self._exit_price_edit = QLineEdit()
        self._exit_price_edit.setPlaceholderText("Enter exit price to close latest open trade")
        self._exit_price_edit.setStyleSheet("background: #16213e; color: #ecf0f1; padding: 3px;")
        close_row.addWidget(self._exit_price_edit)
        self._close_btn = QPushButton("Close Trade")
        self._close_btn.setStyleSheet(
            "QPushButton { background: #2c3e50; color: #ecf0f1; border: 1px solid #34495e; "
            "border-radius: 4px; padding: 4px 12px; }"
            "QPushButton:hover { background: #34495e; }"
        )
        self._close_btn.clicked.connect(self._close_trade)
        close_row.addWidget(self._close_btn)
        root.addLayout(close_row)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet("QScrollArea { border: none; }")
        self._history_widget = QWidget()
        self._history_layout = QVBoxLayout(self._history_widget)
        self._history_layout.setSpacing(4)
        self._history_layout.addStretch()
        scroll.setWidget(self._history_widget)
        root.addWidget(scroll, stretch=1)

        # ── Performance summary ─────────────────────────────────────────────
        self._perf_label = QLabel("")
        self._perf_label.setWordWrap(True)
        self._perf_label.setStyleSheet("font-size: 11px; color: #bdc3c7; margin-top: 4px;")
        root.addWidget(self._perf_label)

    def _validate_form(self):
        reason_ok = bool(self._reason_edit.toPlainText().strip())
        suggested = self._current_signal.get("position_size_pct", 10) or 10
        size_ok = self._actual_size_spin.value() <= suggested
        self._log_btn.setEnabled(reason_ok and size_ok)

    def _log_trade(self):
        try:
            entry_price = float(self._entry_price_edit.text().replace(",", ""))
        except ValueError:
            return

        sig = self._current_signal
        trade = {
            "id":                str(uuid.uuid4()),
            "logged_at":         datetime.now(timezone.utc).isoformat(),
            "signal_date":       sig.get("signal_date", ""),
            "entry_price":       entry_price,
            "suggested_target":  sig.get("suggested_target"),
            "suggested_stop":    sig.get("suggested_stop"),
            "position_size_pct": sig.get("position_size_pct", 0),
            "actual_size_pct":   self._actual_size_spin.value(),
            "reason":            self._reason_edit.toPlainText().strip(),
            "status":            "open",
            "exit_price":        None,
            "exit_date":         None,
            "pnl_pct":           None,
        }
        try:
            t_val = self._target_edit.text().replace(",", "")
            trade["suggested_target"] = float(t_val) if t_val else trade["suggested_target"]
        except ValueError:
            pass
        try:
            s_val = self._stop_edit.text().replace(",", "")
            trade["suggested_stop"] = float(s_val) if s_val else trade["suggested_stop"]
        except ValueError:
            pass

        self._trades.append(trade)
        _save_journal(self._trades)
        self._reason_edit.clear()
        self._refresh_history()

    def _close_trade(self):
        try:
            exit_price = float(self._exit_price_edit.text().replace(",", ""))
        except ValueError:
            return

        open_trades = [t for t in self._trades if t["status"] == "open"]
        if not open_trades:
            return

        trade = open_trades[-1]  # close most recent open trade
        trade["status"] = "closed"
        trade["exit_price"] = exit_price
        trade["exit_date"] = datetime.now(timezone.utc).isoformat()
        ep = trade.get("entry_price")
        if ep and ep > 0:
            trade["pnl_pct"] = round((exit_price - ep) / ep, 4)

        _save_journal(self._trades)
        self._exit_price_edit.clear()
        self._refresh_history()

    def _refresh_history(self):
        # Clear existing rows (except stretch at end)
        while self._history_layout.count() > 1:
            item = self._history_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        for trade in reversed(self._trades[-20:]):
            row_w = QWidget()
            row_w.setStyleSheet(
                "background: #16213e; border-radius: 3px; padding: 2px;"
            )
            rl = QHBoxLayout(row_w)
            rl.setContentsMargins(6, 3, 6, 3)

            date_str = trade.get("logged_at", "")[:10]
            entry = trade.get("entry_price", 0)
            size = trade.get("actual_size_pct", 0)
            status = trade.get("status", "open")
            pnl = trade.get("pnl_pct")

            if pnl is not None:
                pnl_str = f"{pnl:+.1%}"
                pnl_color = "#2ecc71" if pnl > 0 else "#e74c3c"
            else:
                pnl_str = "open"
                pnl_color = "#f39c12"

            text = f"{date_str}  entry=${entry:,.0f}  size={size}%  P&L: {pnl_str}"
            lbl = QLabel(text)
            lbl.setStyleSheet(f"font-size: 11px; color: {pnl_color};")
            rl.addWidget(lbl)
            reason = trade.get("reason", "")[:60]
            r_lbl = QLabel(reason)
            r_lbl.setStyleSheet("font-size: 10px; color: #7f8c8d;")
            r_lbl.setAlignment(Qt.AlignmentFlag.AlignRight)
            rl.addWidget(r_lbl)

            self._history_layout.insertWidget(self._history_layout.count() - 1, row_w)

        self._update_performance()

    def _update_performance(self):
        closed = [t for t in self._trades if t["status"] == "closed" and t.get("pnl_pct") is not None]
        n = len(closed)
        if n < 10:
            self._perf_label.setText(
                f"Log {10 - n} more closed trades to see performance summary."
            )
            return

        wins = sum(1 for t in closed if t["pnl_pct"] > 0)
        hit_rate = wins / n
        avg_win  = sum(t["pnl_pct"] for t in closed if t["pnl_pct"] > 0) / max(wins, 1)
        avg_loss = sum(t["pnl_pct"] for t in closed if t["pnl_pct"] <= 0) / max(n - wins, 1)

        lines = [
            f"Your hit rate: {hit_rate:.0%} ({wins}/{n})  |  Backtested: {_BACKTESTED_WIN_RATE:.0%}  "
            f"|  Avg win: {avg_win:+.1%}  |  Avg loss: {avg_loss:+.1%}"
        ]

        if n >= 20:
            total_pnl = sum(t["pnl_pct"] * t.get("actual_size_pct", 5) / 100 for t in closed)
            lines.append(f"Cumulative P&L (size-weighted): {total_pnl:+.1%}")

        self._perf_label.setText("  |  ".join(lines))

    def update(self, sig: dict, rec: dict):
        """Pre-fill the log form from current signal."""
        if rec.get("verdict") != "BUY_SIGNAL":
            self._signal_info.setText("No BUY signal active — form pre-fills when signal fires.")
            self._current_signal = {}
            self._entry_price_edit.clear()
            self._suggested_size_label.setText("—")
            self._target_edit.clear()
            self._stop_edit.clear()
            self._validate_form()
            return

        price = sig.get("current_price", 0)
        pos = rec.get("position_size_pct", 5)
        tgt = rec.get("suggested_target")
        stp = rec.get("suggested_stop")
        ts = sig.get("timestamp")
        date_str = ts.strftime("%Y-%m-%d") if hasattr(ts, "strftime") else str(ts)[:10]

        self._current_signal = {
            "signal_date":       date_str,
            "position_size_pct": pos,
            "suggested_target":  tgt,
            "suggested_stop":    stp,
        }

        self._signal_info.setText(
            f"BUY SIGNAL active — {date_str}  |  Price: ${price:,.0f}  |  "
            f"Confidence: {rec.get('confidence', 0):.0%}"
        )
        self._entry_price_edit.setText(f"{price:,.0f}")
        self._suggested_size_label.setText(f"{pos}%")
        self._actual_size_spin.setMaximum(pos)
        self._actual_size_spin.setValue(min(self._actual_size_spin.value(), pos))
        if tgt:
            self._target_edit.setText(f"{tgt:,.0f}")
        if stp:
            self._stop_edit.setText(f"{stp:,.0f}")
        self._validate_form()

    def show_loading(self):
        pass  # journal doesn't need a loading state
