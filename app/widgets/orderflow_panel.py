"""Order Flow panel — CVD (Cumulative Volume Delta) chart and stats.

Displays three vertically stacked subplots sharing the x-axis:
  Top:    BTC close price (last 365 days)
  Middle: Cumulative Volume Delta line
  Bottom: Daily delta bars (green = net buying, red = net selling)

Below the chart: a compact stats block (7d, 30d net delta, 90d percentile).

This panel is informational only — no signal language, no directional claims.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from PyQt6.QtWidgets import QLabel, QVBoxLayout, QWidget
from PyQt6.QtCore import Qt

try:
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
    from matplotlib.figure import Figure
    _MPL_AVAILABLE = True
except ImportError:
    _MPL_AVAILABLE = False

_BG      = "#1a1a2e"
_GRID    = "#2c3e50"
_TEXT    = "#bdc3c7"
_PRICE   = "#95a5a6"
_CVD     = "#9b59b6"
_GREEN   = "#2ecc71"
_RED     = "#e74c3c"
_MUTED   = "#7f8c8d"

_DISCLAIMER = (
    "Order flow is informational only — not a directional signal. "
    "See docs/experiments/onchain_signal_failed.md for why composite signals "
    "require formal calibration before use."
)
_WINDOW = 365


class OrderflowPanel(QWidget):
    """PyQt6 widget embedding a matplotlib CVD chart + stats labels."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._cvd_data: pd.DataFrame | None = None
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(6)

        # ── Header ──────────────────────────────────────────────────────────
        header = QLabel("Order Flow  ·  Cumulative Volume Delta (CVD)")
        header.setStyleSheet(
            f"font-size: 13px; font-weight: bold; color: {_TEXT}; margin-bottom: 2px;"
        )
        root.addWidget(header)

        sub = QLabel(
            "Taker buy volume minus taker sell volume, cumulated from 2019-09 · Binance spot BTCUSDT"
        )
        sub.setStyleSheet(f"font-size: 10px; color: {_MUTED}; margin-bottom: 6px;")
        root.addWidget(sub)

        # ── Chart ────────────────────────────────────────────────────────────
        if _MPL_AVAILABLE:
            self._fig = Figure(figsize=(10, 7), dpi=80)
            self._fig.patch.set_facecolor(_BG)
            self._ax_price, self._ax_cvd, self._ax_delta = self._fig.subplots(
                3, 1, sharex=True,
                gridspec_kw={"height_ratios": [2, 2, 1], "hspace": 0.04},
            )
            self._canvas = FigureCanvas(self._fig)
            self._canvas.setMinimumHeight(380)
            root.addWidget(self._canvas, stretch=1)
            self._init_axes()
        else:
            fallback = QLabel("matplotlib not available — install it to see the CVD chart.")
            fallback.setStyleSheet(f"color: {_MUTED}; font-size: 11px;")
            fallback.setAlignment(Qt.AlignmentFlag.AlignCenter)
            root.addWidget(fallback, stretch=1)

        # ── Stats block ──────────────────────────────────────────────────────
        self._stats_label = QLabel("Loading order flow data…")
        self._stats_label.setStyleSheet(
            f"font-family: monospace; font-size: 11px; color: {_TEXT}; padding: 4px 0;"
        )
        self._stats_label.setWordWrap(True)
        root.addWidget(self._stats_label)

        # ── Disclaimer ───────────────────────────────────────────────────────
        disc = QLabel(_DISCLAIMER)
        disc.setWordWrap(True)
        disc.setAlignment(Qt.AlignmentFlag.AlignLeft)
        disc.setStyleSheet(f"font-size: 9px; color: {_MUTED}; padding-top: 2px;")
        root.addWidget(disc)

    def _init_axes(self) -> None:
        """Style all three axes for the dark theme."""
        for ax in (self._ax_price, self._ax_cvd, self._ax_delta):
            ax.set_facecolor(_BG)
            ax.tick_params(colors=_TEXT, labelsize=8)
            ax.yaxis.label.set_color(_TEXT)
            ax.grid(True, color=_GRID, linewidth=0.5, alpha=0.6)
            for spine in ax.spines.values():
                spine.set_edgecolor(_GRID)

        self._ax_price.set_ylabel("BTC Price (USD)", fontsize=9, color=_TEXT)
        self._ax_cvd.set_ylabel("CVD (BTC)", fontsize=9, color=_TEXT)
        self._ax_delta.set_ylabel("Daily Δ (BTC)", fontsize=9, color=_TEXT)
        self._ax_delta.tick_params(axis="x", labelsize=7)

    def show_loading(self) -> None:
        self._stats_label.setText("Loading order flow data…")
        if not _MPL_AVAILABLE:
            return
        for ax in (self._ax_price, self._ax_cvd, self._ax_delta):
            ax.cla()
        self._init_axes()
        self._ax_cvd.set_title("Loading…", color=_TEXT, fontsize=10)
        self._canvas.draw()

    def update(self, cvd_data: pd.DataFrame | None) -> None:
        """Refresh chart and stats from the CVD DataFrame."""
        self._cvd_data = cvd_data

        if cvd_data is None or cvd_data.empty:
            self._stats_label.setText("No order flow data available.")
            if _MPL_AVAILABLE:
                for ax in (self._ax_price, self._ax_cvd, self._ax_delta):
                    ax.cla()
                self._init_axes()
                self._ax_cvd.set_title("No data", color=_MUTED, fontsize=10)
                self._canvas.draw()
            return

        self._render_chart(cvd_data)
        self._render_stats(cvd_data)

    def _render_chart(self, df: pd.DataFrame) -> None:
        if not _MPL_AVAILABLE:
            return

        # Slice to last _WINDOW calendar days
        win = df.iloc[-_WINDOW:] if len(df) > _WINDOW else df

        for ax in (self._ax_price, self._ax_cvd, self._ax_delta):
            ax.cla()
        self._init_axes()

        dates = win.index

        # ── Top: price (from CVD df — we expect a 'close' column if merged,
        #   but CVD df may not have price; skip gracefully) ──────────────────
        if "close" in df.columns:
            self._ax_price.plot(dates, win["close"], color=_PRICE, linewidth=1.2, label="BTC Close")
            self._ax_price.yaxis.set_major_formatter(
                lambda x, _: f"${x:,.0f}"
            )
        else:
            self._ax_price.text(
                0.5, 0.5, "Price data not merged — see worker.py",
                transform=self._ax_price.transAxes, ha="center", va="center",
                color=_MUTED, fontsize=9,
            )

        # ── Middle: CVD ───────────────────────────────────────────────────────
        if "cvd" in df.columns:
            self._ax_cvd.plot(dates, win["cvd"], color=_CVD, linewidth=1.4, label="CVD")
            self._ax_cvd.axhline(0, color=_GRID, linewidth=0.8, linestyle="--")

        # ── Bottom: daily delta bars ──────────────────────────────────────────
        if "delta" in df.columns:
            delta = win["delta"]
            colors = [_GREEN if v >= 0 else _RED for v in delta]
            self._ax_delta.bar(dates, delta, color=colors, width=0.8, linewidth=0)

        self._fig.tight_layout(pad=0.6)
        self._canvas.draw()

    def _render_stats(self, df: pd.DataFrame) -> None:
        """Update the monospace stats block below the chart."""
        if "delta" not in df.columns:
            self._stats_label.setText("delta column missing — check fetcher.")
            return

        delta = df["delta"].dropna()
        if delta.empty:
            self._stats_label.setText("No delta data.")
            return

        last_7d  = float(delta.iloc[-7:].sum())  if len(delta) >= 7  else float("nan")
        last_30d = float(delta.iloc[-30:].sum()) if len(delta) >= 30 else float("nan")

        # 90d percentile rank of the most recent daily delta
        window_90 = delta.iloc[-90:] if len(delta) >= 30 else delta
        latest_delta = float(delta.iloc[-1])
        pct_rank = float(np.sum(window_90.iloc[:-1] < latest_delta)) / max(len(window_90) - 1, 1)
        pct_rank_pct = round(pct_rank * 100, 1)

        if pct_rank >= 0.70:
            pressure = "buying pressure"
        elif pct_rank <= 0.30:
            pressure = "selling pressure"
        else:
            pressure = "neutral"

        def _fmt(v: float) -> str:
            if not np.isfinite(v):
                return "N/A"
            sign = "+" if v >= 0 else ""
            return f"{sign}{v/1000:,.1f}K BTC"

        lines = [
            f"Last  7d net delta:   {_fmt(last_7d)}",
            f"Last 30d net delta:   {_fmt(last_30d)}",
            f"90d delta percentile: {pct_rank_pct}  —  {pressure}",
        ]
        self._stats_label.setText("\n".join(lines))
