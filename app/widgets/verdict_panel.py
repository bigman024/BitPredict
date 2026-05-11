"""Verdict panel — the first and most prominent widget in the Dashboard tab."""

from __future__ import annotations

from datetime import datetime, timezone

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor, QFont, QPalette
from PyQt6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

_VERDICT_COLORS = {
    "BUY_SIGNAL":      "#2ecc71",
    "FAVORABLE":       "#2ecc71",
    "UNFAVORABLE":     "#e74c3c",
    "NEUTRAL":         "#95a5a6",
    "EXTREME_CAUTION": "#e67e22",
}

_DISCLAIMER = (
    "Directional signals are currently disabled. Recalibration in May 2026 revealed the original "
    "64.9% accuracy was inflated by a feature scaling bias (raw atr feature caused regime "
    "clustering). After fixing the bias, the strategy shows 56.5% accuracy on out-of-sample test "
    "data, which is not statistically significant (p=0.082). The app will display only NEUTRAL "
    "verdicts until market conditions change or methodology improvements demonstrate measurable "
    "edge on a new test window."
)


class VerdictPanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._build_ui()

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(8)

        # Header row: price left, timestamp right
        header = QHBoxLayout()
        self._price_label = QLabel("$—")
        self._price_label.setStyleSheet("font-size: 18px; font-weight: bold; color: #ecf0f1;")
        header.addWidget(self._price_label)
        header.addStretch()
        self._ts_label = QLabel("")
        self._ts_label.setStyleSheet("font-size: 11px; color: #7f8c8d;")
        header.addWidget(self._ts_label)
        root.addLayout(header)

        # Separator
        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setStyleSheet("color: #2c3e50;")
        root.addWidget(sep)

        # Verdict word
        self._verdict_label = QLabel("—")
        self._verdict_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._verdict_label.setStyleSheet(
            "font-size: 48px; font-weight: bold; color: #95a5a6; margin: 12px 0;"
        )
        root.addWidget(self._verdict_label)

        # Win-rate / position-size subtitle
        self._winrate_label = QLabel("")
        self._winrate_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._winrate_label.setStyleSheet("font-size: 14px; color: #bdc3c7;")
        root.addWidget(self._winrate_label)

        # Target / stop row (only visible for BUY_SIGNAL)
        self._trade_levels_label = QLabel("")
        self._trade_levels_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._trade_levels_label.setStyleSheet(
            "font-size: 13px; font-weight: bold; color: #2ecc71; margin: 2px 24px;"
        )
        root.addWidget(self._trade_levels_label)

        # Rationale (wraps)
        self._rationale_label = QLabel("")
        self._rationale_label.setWordWrap(True)
        self._rationale_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._rationale_label.setStyleSheet(
            "font-size: 13px; color: #ecf0f1; margin: 8px 24px;"
        )
        root.addWidget(self._rationale_label)

        # "Why BUY?" panel — shown only for BUY_SIGNAL
        self._why_buy_label = QLabel("")
        self._why_buy_label.setWordWrap(True)
        self._why_buy_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._why_buy_label.setStyleSheet(
            "font-size: 11px; color: #95a5a6; margin: 2px 24px; font-family: monospace;"
        )
        root.addWidget(self._why_buy_label)

        # Disclaimer
        disc = QLabel(f"⚠  {_DISCLAIMER}")
        disc.setWordWrap(True)
        disc.setAlignment(Qt.AlignmentFlag.AlignCenter)
        disc.setStyleSheet("font-size: 11px; color: #7f8c8d; margin: 4px 24px;")
        root.addWidget(disc)

        sep2 = QFrame()
        sep2.setFrameShape(QFrame.Shape.HLine)
        sep2.setStyleSheet("color: #2c3e50;")
        root.addWidget(sep2)

        # Regime + signal row
        self._regime_label = QLabel("")
        self._regime_label.setStyleSheet("font-size: 12px; color: #bdc3c7;")
        root.addWidget(self._regime_label)

        # Indicator summary row
        self._indicators_label = QLabel("")
        self._indicators_label.setStyleSheet("font-size: 12px; color: #7f8c8d;")
        root.addWidget(self._indicators_label)

        # Suggested target / stop
        self._levels_label = QLabel("")
        self._levels_label.setStyleSheet("font-size: 12px; color: #bdc3c7;")
        root.addWidget(self._levels_label)

        # Refresh button
        btn_row = QHBoxLayout()
        btn_row.addStretch()
        self._refresh_btn = QPushButton("⟳  Refresh")
        self._refresh_btn.setStyleSheet(
            "QPushButton { background: #2c3e50; color: #ecf0f1; border: 1px solid #34495e;"
            " border-radius: 4px; padding: 4px 12px; }"
            "QPushButton:hover { background: #34495e; }"
        )
        btn_row.addWidget(self._refresh_btn)
        root.addLayout(btn_row)

        root.addStretch()

    @property
    def refresh_button(self) -> QPushButton:
        return self._refresh_btn

    def update_live_price(self, price: float) -> None:
        """Update price label only — does not touch signal/verdict state."""
        self._price_label.setText(f"${price:,.2f}  ●")

    def show_loading(self):
        self._verdict_label.setText("Loading…")
        self._verdict_label.setStyleSheet(
            "font-size: 48px; font-weight: bold; color: #7f8c8d; margin: 12px 0;"
        )
        self._winrate_label.setText("")
        self._trade_levels_label.setText("")
        self._rationale_label.setText("")
        self._why_buy_label.setText("")
        self._price_label.setText("$—")
        self._ts_label.setText("")
        self._regime_label.setText("")
        self._indicators_label.setText("")
        self._levels_label.setText("")

    def show_error(self, msg: str):
        self._verdict_label.setText("ERROR")
        self._verdict_label.setStyleSheet(
            "font-size: 36px; font-weight: bold; color: #e74c3c; margin: 12px 0;"
        )
        self._rationale_label.setText(msg)

    def update(self, sig: dict, rec: dict):
        verdict = rec["verdict"]
        color = _VERDICT_COLORS.get(verdict, "#95a5a6")

        display_text = "BUY SIGNAL" if verdict == "BUY_SIGNAL" else verdict.replace("_", " ")
        self._verdict_label.setText(display_text)
        self._verdict_label.setStyleSheet(
            f"font-size: 48px; font-weight: bold; color: {color}; margin: 12px 0;"
        )

        summary = rec["analog_summary"]
        n = summary["n_analogs"]
        wr = summary["win_rate"]

        if verdict == "BUY_SIGNAL":
            pos = rec.get("position_size_pct", 0)
            self._winrate_label.setText(
                f"Position size: {pos}% of budget  |  Analog pool: {n} setups  |  "
                f"Analog win rate (bearish): {wr:.0%}"
            )
            tgt = rec.get("suggested_target")
            stp = rec.get("suggested_stop")
            if tgt and stp:
                self._trade_levels_label.setText(
                    f"Target: ${tgt:,.0f} (+8%)   |   Stop: ${stp:,.0f} (-5.6%)   |   Max hold: 21 days"
                )
            else:
                self._trade_levels_label.setText("")

            # "Why BUY?" — top analogs with their (bearish) outcomes
            reasons = rec.get("buy_reasoning", [])
            if reasons:
                lines = ["Why BUY? These past setups looked bearish but price rose:"]
                for r in reasons[:3]:
                    out = r.get("outcome_14d")
                    out_str = f"{out:+.1%}" if out is not None else "N/A"
                    lines.append(
                        f"  {r['date']}  sim={r['similarity']:.3f}  analog_14d={out_str}"
                    )
                self._why_buy_label.setText("\n".join(lines))
            else:
                self._why_buy_label.setText("")
        else:
            self._winrate_label.setText(f"14-day context: {wr:.0%} win rate ({n} analogs)")
            self._trade_levels_label.setText("")
            self._why_buy_label.setText("")

        self._rationale_label.setText(rec["rationale"])

        price = sig.get("current_price", 0)
        self._price_label.setText(f"${price:,.2f}")

        ts = sig.get("timestamp")
        if isinstance(ts, datetime):
            ts_str = ts.strftime("%H:%M UTC")
        else:
            ts_str = ""
        self._ts_label.setText(f"Updated {ts_str}")

        regime = sig.get("regime", "")
        signal = sig.get("signal", "HOLD")
        strength = sig.get("signal_strength", 0)
        regime_note = sig.get("regime_note", "")
        self._regime_label.setText(
            f"Regime: {regime.replace('_', ' ').title()}   "
            f"Signal: {signal} (strength {strength}/3)"
        )
        if regime_note:
            self._regime_label.setText(self._regime_label.text() + f"   — {regime_note}")

        rsi = sig.get("rsi", 0)
        bb_pct = sig.get("bb_pct", 0)
        rvol = sig.get("realized_vol_7d", 0)
        self._indicators_label.setText(
            f"RSI {rsi:.1f} | BB% {bb_pct:.2f} | 7d Vol {rvol:.0%} ann."
        )

        # Strategy-level target/stop (only show when not already shown via BUY_SIGNAL)
        if verdict != "BUY_SIGNAL":
            tgt = sig.get("suggested_target")
            stp = sig.get("suggested_stop")
            if tgt is not None and stp is not None:
                self._levels_label.setText(
                    f"Suggested target: ${tgt:,.0f}   |   Stop: ${stp:,.0f}"
                )
            else:
                self._levels_label.setText("")
        else:
            self._levels_label.setText("")
