"""Lightweight live BTC price ticker — polls Binance every 30 s."""

from __future__ import annotations

import requests
from PyQt6.QtCore import QThread, pyqtSignal

_BINANCE_URL = "https://api.binance.us/api/v3/ticker/price"
_YFINANCE_FALLBACK = "BTC-USD"


class PriceTicker(QThread):
    """Single-shot thread: fetches current BTC/USD price and emits it."""

    price_ready = pyqtSignal(float)
    error = pyqtSignal(str)

    def run(self) -> None:
        try:
            resp = requests.get(
                _BINANCE_URL, params={"symbol": "BTCUSDT"}, timeout=5
            )
            resp.raise_for_status()
            price = float(resp.json()["price"])
            self.price_ready.emit(price)
        except Exception as binance_err:
            try:
                import yfinance as yf
                ticker = yf.Ticker(_YFINANCE_FALLBACK)
                price = ticker.fast_info["lastPrice"]
                self.price_ready.emit(float(price))
            except Exception:
                self.error.emit(str(binance_err))
