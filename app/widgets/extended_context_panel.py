"""Extended Context panel — plain-English on-chain and macro readings.

No directional calls. Phase 5 verdict (b): macro features contribute
signal above price features alone, but not consistently enough to gate
directional verdicts. This panel shows the raw readings for the user to
form their own view.
"""

from __future__ import annotations

import math

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QFrame,
    QGridLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)

_SECTION_STYLE = "font-size: 12px; font-weight: bold; color: #bdc3c7; margin-top: 6px;"
_VALUE_STYLE   = "font-size: 13px; color: #ecf0f1;"
_LABEL_STYLE   = "font-size: 11px; color: #7f8c8d;"
_CHG_POS       = "font-size: 11px; color: #2ecc71;"
_CHG_NEG       = "font-size: 11px; color: #e74c3c;"
_CHG_NEU       = "font-size: 11px; color: #7f8c8d;"


def _fmt_large(v: float) -> str:
    if v >= 1e9:
        return f"{v/1e9:.2f}B"
    if v >= 1e6:
        return f"{v/1e6:.2f}M"
    if v >= 1e3:
        return f"{v/1e3:.1f}K"
    return f"{v:.2f}"


def _chg_label(v: float | None) -> tuple[str, str]:
    if v is None or math.isnan(v):
        return "—", _CHG_NEU
    sign = "+" if v >= 0 else ""
    style = _CHG_POS if v > 0.005 else _CHG_NEG if v < -0.005 else _CHG_NEU
    return f"{sign}{v:.1%}", style


class _Row:
    def __init__(self, grid: QGridLayout, row: int, label: str):
        lbl = QLabel(label)
        lbl.setStyleSheet(_LABEL_STYLE)
        grid.addWidget(lbl, row, 0)
        self._val = QLabel("—")
        self._val.setStyleSheet(_VALUE_STYLE)
        grid.addWidget(self._val, row, 1)
        self._chg = QLabel("")
        self._chg.setStyleSheet(_CHG_NEU)
        grid.addWidget(self._chg, row, 2)

    def set(self, val_str: str, chg_str: str = "", chg_style: str = _CHG_NEU):
        self._val.setText(val_str)
        self._chg.setText(chg_str)
        self._chg.setStyleSheet(chg_style)


class ExtendedContextPanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._build_ui()

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 8, 12, 8)
        root.setSpacing(4)

        title = QLabel("Extended Market Context")
        title.setStyleSheet("font-size: 13px; font-weight: bold; color: #ecf0f1;")
        root.addWidget(title)

        sub = QLabel(
            "On-chain network data (blockchain.com) and macro/cross-asset prices (yfinance). "
            "Informational only — no directional signal."
        )
        sub.setWordWrap(True)
        sub.setStyleSheet("font-size: 10px; color: #7f8c8d; margin-bottom: 4px;")
        root.addWidget(sub)

        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setStyleSheet("color: #2c3e50;")
        root.addWidget(sep)

        # On-chain section
        oc_hdr = QLabel("On-Chain Network")
        oc_hdr.setStyleSheet(_SECTION_STYLE)
        root.addWidget(oc_hdr)

        oc_grid = QGridLayout()
        oc_grid.setColumnStretch(0, 2)
        oc_grid.setColumnStretch(1, 2)
        oc_grid.setColumnStretch(2, 1)
        self._r_active_addr = _Row(oc_grid, 0, "Active Addresses")
        self._r_tx_count    = _Row(oc_grid, 1, "Transactions / Day")
        self._r_hash_rate   = _Row(oc_grid, 2, "Hash Rate (EH/s)")
        self._r_mempool     = _Row(oc_grid, 3, "Mempool Size")
        root.addLayout(oc_grid)

        sep2 = QFrame()
        sep2.setFrameShape(QFrame.Shape.HLine)
        sep2.setStyleSheet("color: #2c3e50;")
        root.addWidget(sep2)

        # Macro section
        mac_hdr = QLabel("Macro / Cross-Asset  (30-day change)")
        mac_hdr.setStyleSheet(_SECTION_STYLE)
        root.addWidget(mac_hdr)

        mac_grid = QGridLayout()
        mac_grid.setColumnStretch(0, 2)
        mac_grid.setColumnStretch(1, 2)
        mac_grid.setColumnStretch(2, 1)
        self._r_btc  = _Row(mac_grid, 0, "BTC")
        self._r_spy  = _Row(mac_grid, 1, "SPY (S&P 500 ETF)")
        self._r_dxy  = _Row(mac_grid, 2, "DXY (USD Index)")
        self._r_gld  = _Row(mac_grid, 3, "GLD (Gold ETF)")
        self._r_tlt  = _Row(mac_grid, 4, "TLT (20yr Treasury)")
        self._r_vix  = _Row(mac_grid, 5, "VIX (Volatility)")
        self._r_eth  = _Row(mac_grid, 6, "ETH / USD")
        root.addLayout(mac_grid)

        root.addStretch()

    def update(self, sig: dict):
        ctx = sig.get("extended_context", {})

        # On-chain
        aa = ctx.get("active_addresses")
        self._r_active_addr.set(_fmt_large(aa) if aa and not math.isnan(aa) else "—")

        tx = ctx.get("tx_count")
        self._r_tx_count.set(_fmt_large(tx) if tx and not math.isnan(tx) else "—")

        hr = ctx.get("hash_rate")
        if hr and not math.isnan(hr):
            # blockchain.com returns hash rate in TH/s; display as EH/s
            self._r_hash_rate.set(f"{hr / 1e6:.0f}")
        else:
            self._r_hash_rate.set("—")

        mp = ctx.get("mempool_bytes")
        self._r_mempool.set(_fmt_large(mp) + " B" if mp and not math.isnan(mp) else "—")

        # Macro
        btc_chg, btc_style = _chg_label(ctx.get("btc_30d_chg"))
        btc_price = sig.get("current_price")
        self._r_btc.set(
            f"${btc_price:,.0f}" if btc_price else "—",
            btc_chg, btc_style,
        )

        def _macro_row(row_widget: _Row, price_key: str, chg_key: str, fmt: str = ",.2f"):
            price = ctx.get(price_key)
            chg_s, chg_style = _chg_label(ctx.get(chg_key))
            val_str = f"{price:{fmt}}" if price and not math.isnan(price) else "—"
            row_widget.set(val_str, chg_s, chg_style)

        _macro_row(self._r_spy, "spy", "spy_30d_chg")
        _macro_row(self._r_dxy, "dxy", "dxy_30d_chg")
        _macro_row(self._r_gld, "gld", "gld_30d_chg")
        _macro_row(self._r_tlt, "tlt", "tlt_30d_chg")

        vix = ctx.get("vix")
        vix_chg, vix_style = _chg_label(ctx.get("vix_30d_chg"))
        self._r_vix.set(
            f"{vix:.1f}" if vix and not math.isnan(vix) else "—",
            vix_chg, vix_style,
        )

        eth = ctx.get("eth_usd")
        self._r_eth.set(f"${eth:,.2f}" if eth and not math.isnan(eth) else "—")

    def show_loading(self):
        for row in [self._r_active_addr, self._r_tx_count, self._r_hash_rate,
                    self._r_mempool, self._r_btc, self._r_spy, self._r_dxy,
                    self._r_gld, self._r_tlt, self._r_vix, self._r_eth]:
            row.set("…")
