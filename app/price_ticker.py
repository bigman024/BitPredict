"""Lightweight live BTC price ticker — polls CoinGecko every 10 s."""

from __future__ import annotations

import requests
from PyQt6.QtCore import QThread, pyqtSignal

_COINGECKO_URL = "https://api.coingecko.com/api/v3/simple/price"
_YFINANCE_FALLBACK = "BTC-USD"


class PriceTicker(QThread):
    """Single-shot thread: fetches current BTC/USD price and emits it."""

    price_ready = pyqtSignal(float)
    error = pyqtSignal(str)

    def run(self) -> None:
        try:
            resp = requests.get(
                _COINGECKO_URL,
                params={"ids": "bitcoin", "vs_currencies": "usd"},
                timeout=5,
            )
            resp.raise_for_status()
            price = float(resp.json()["bitcoin"]["usd"])
            self.price_ready.emit(price)
        except Exception as cg_err:
            try:
                import yfinance as yf
                price = yf.Ticker(_YFINANCE_FALLBACK).fast_info["lastPrice"]
                self.price_ready.emit(float(price))
            except Exception:
                self.error.emit(str(cg_err))
