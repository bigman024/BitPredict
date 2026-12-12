"""BitPredict main window — Dashboard | Analogs | Settings tabs."""

from __future__ import annotations

import json
from pathlib import Path

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QIcon
from PyQt6.QtWidgets import (
    QComboBox,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSlider,
    QSplitter,
    QStatusBar,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from app.icon import btc_icon_pixmap
from app.widgets.analog_panel import AnalogPanel
from app.widgets.detail_panel import DetailPanel
from app.widgets.extended_context_panel import ExtendedContextPanel
from app.widgets.journal_panel import JournalPanel
from app.widgets.orderflow_panel import OrderflowPanel
from app.widgets.verdict_panel import VerdictPanel
from app.price_ticker import PriceTicker
from app.worker import DataWorker

_TICKER_INTERVAL_MS = 10_000  # 10 seconds

_SETTINGS_FILE = Path.home() / ".bitpredict" / "settings.json"
_DISCLAIMER = "BitPredict describes historical patterns. It does not predict the future. Use at your own risk."

_DARK_STYLE = """
QMainWindow, QWidget { background-color: #1a1a2e; color: #ecf0f1; }
QTabWidget::pane { border: 1px solid #2c3e50; background: #1a1a2e; }
QTabBar::tab { background: #16213e; color: #bdc3c7; padding: 8px 16px; border: none; }
QTabBar::tab:selected { background: #0f3460; color: #ecf0f1; }
QTabBar::tab:hover { background: #1e3a5f; }
QComboBox { background: #2c3e50; color: #ecf0f1; border: 1px solid #34495e;
            border-radius: 4px; padding: 4px; }
QComboBox::drop-down { border: none; }
QSlider::groove:horizontal { background: #2c3e50; height: 6px; border-radius: 3px; }
QSlider::handle:horizontal { background: #3498db; width: 14px; height: 14px;
                              margin: -4px 0; border-radius: 7px; }
QGroupBox { border: 1px solid #2c3e50; border-radius: 6px;
            margin-top: 8px; padding-top: 8px; color: #bdc3c7; }
QGroupBox::title { subcontrol-origin: margin; left: 8px; }
QPushButton { background: #2c3e50; color: #ecf0f1; border: 1px solid #34495e;
              border-radius: 4px; padding: 6px 14px; }
QPushButton:hover { background: #34495e; }
QStatusBar { background: #0f3460; color: #7f8c8d; font-size: 11px; }
QScrollBar:vertical { background: #16213e; width: 8px; }
QScrollBar::handle:vertical { background: #2c3e50; border-radius: 4px; }
"""


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self._settings = self._load_settings()
        self._worker: DataWorker | None = None
        self._ticker: PriceTicker | None = None
        self._sig: dict | None = None
        self._analogs = None
        self._rec: dict | None = None

        self.setWindowTitle("BitPredict")
        _ico = Path(__file__).parent.parent / "bitpredict2.ico"
        self.setWindowIcon(QIcon(str(_ico)) if _ico.exists() else QIcon(btc_icon_pixmap(64)))
        self.setMinimumSize(700, 580)
        self.setStyleSheet(_DARK_STYLE)

        self._build_ui()
        self._status_bar = QStatusBar()
        self.setStatusBar(self._status_bar)

        self._refresh()
        self._start_price_ticker()

    # ── UI construction ──────────────────────────────────────────────────

    def _build_ui(self):
        tabs = QTabWidget()
        tabs.addTab(self._build_dashboard_tab(), "Dashboard")
        tabs.addTab(self._build_analogs_tab(), "Analogs")
        tabs.addTab(self._build_extended_context_tab(), "Market Context")
        tabs.addTab(self._build_orderflow_tab(), "Order Flow")
        tabs.addTab(self._build_journal_tab(), "Journal")
        tabs.addTab(self._build_settings_tab(), "Settings")
        self.setCentralWidget(tabs)

    def _build_dashboard_tab(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self._verdict_panel = VerdictPanel()
        self._verdict_panel.refresh_button.clicked.connect(self._refresh)
        layout.addWidget(self._verdict_panel, stretch=2)

        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setStyleSheet("color: #2c3e50;")
        layout.addWidget(sep)

        self._detail_panel = DetailPanel()
        layout.addWidget(self._detail_panel, stretch=1)

        disc = QLabel(_DISCLAIMER)
        disc.setWordWrap(True)
        disc.setAlignment(Qt.AlignmentFlag.AlignCenter)
        disc.setStyleSheet("font-size: 10px; color: #7f8c8d; padding: 4px 12px;")
        layout.addWidget(disc)

        return w

    def _build_analogs_tab(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setContentsMargins(8, 8, 8, 8)

        header = QLabel("20 Most Similar Historical Setups — 14-Day Outcome")
        header.setStyleSheet("font-size: 13px; font-weight: bold; color: #bdc3c7; margin-bottom: 4px;")
        layout.addWidget(header)

        sub = QLabel("Each bar shows the actual Bitcoin return 14 days after the similar past setup.")
        sub.setStyleSheet("font-size: 11px; color: #7f8c8d; margin-bottom: 8px;")
        layout.addWidget(sub)

        self._analog_panel = AnalogPanel()
        layout.addWidget(self._analog_panel)

        disc = QLabel(_DISCLAIMER)
        disc.setWordWrap(True)
        disc.setAlignment(Qt.AlignmentFlag.AlignCenter)
        disc.setStyleSheet("font-size: 10px; color: #7f8c8d; padding: 4px;")
        layout.addWidget(disc)

        return w

    def _build_journal_tab(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setContentsMargins(8, 8, 8, 8)
        self._journal_panel = JournalPanel()
        layout.addWidget(self._journal_panel)
        return w

    def _build_orderflow_tab(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setContentsMargins(8, 8, 8, 8)
        self._orderflow_panel = OrderflowPanel()
        layout.addWidget(self._orderflow_panel)
        return w

    def _build_extended_context_tab(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setContentsMargins(8, 8, 8, 8)
        self._extended_context_panel = ExtendedContextPanel()
        layout.addWidget(self._extended_context_panel)
        return w

    def _build_settings_tab(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(16)

        s = self._settings

        # Interval
        interval_box = QGroupBox("Candle Interval")
        ib_layout = QHBoxLayout(interval_box)
        self._interval_combo = QComboBox()
        self._interval_combo.addItems(["1d", "4h", "1h"])
        self._interval_combo.setCurrentText(s.get("interval", "1d"))
        ib_layout.addWidget(self._interval_combo)
        ib_layout.addStretch()
        layout.addWidget(interval_box)

        # Horizon
        horizon_box = QGroupBox("Outcome Horizon")
        hb_layout = QHBoxLayout(horizon_box)
        self._horizon_combo = QComboBox()
        self._horizon_combo.addItems(["7 days", "14 days", "21 days"])
        default_h = s.get("horizon", 14)
        self._horizon_combo.setCurrentText(f"{default_h} days")
        hb_layout.addWidget(self._horizon_combo)
        hb_layout.addStretch()
        layout.addWidget(horizon_box)

        # Analog count
        analog_box = QGroupBox("Number of Historical Analogs")
        ab_layout = QHBoxLayout(analog_box)
        self._analog_slider = QSlider(Qt.Orientation.Horizontal)
        self._analog_slider.setMinimum(10)
        self._analog_slider.setMaximum(30)
        self._analog_slider.setValue(s.get("n_analogs", 20))
        self._analog_slider.setTickInterval(5)
        self._analog_count_label = QLabel(f"{self._analog_slider.value()}")
        self._analog_slider.valueChanged.connect(
            lambda v: self._analog_count_label.setText(str(v))
        )
        ab_layout.addWidget(self._analog_slider)
        ab_layout.addWidget(self._analog_count_label)
        layout.addWidget(analog_box)

        # Actions
        btn_row = QHBoxLayout()
        save_btn = QPushButton("Save Settings")
        save_btn.clicked.connect(self._save_settings)
        refresh_btn = QPushButton("Force Refresh Data")
        refresh_btn.clicked.connect(lambda: self._refresh(force=True))
        btn_row.addWidget(save_btn)
        btn_row.addWidget(refresh_btn)
        btn_row.addStretch()
        layout.addLayout(btn_row)

        layout.addStretch()
        return w

    # ── Live price ticker ────────────────────────────────────────────────

    def _start_price_ticker(self) -> None:
        self._price_timer = QTimer(self)
        self._price_timer.setInterval(_TICKER_INTERVAL_MS)
        self._price_timer.timeout.connect(self._poll_price)
        self._price_timer.start()
        self._poll_price()  # fire immediately; don't wait 30 s for first update

    def _poll_price(self) -> None:
        if self._ticker and self._ticker.isRunning():
            return
        self._ticker = PriceTicker()
        self._ticker.price_ready.connect(self._on_live_price)
        self._ticker.start()

    def _on_live_price(self, price: float) -> None:
        self._verdict_panel.update_live_price(price)
        self._status_bar.showMessage(f"Live  ${price:,.2f}  · CoinGecko  (signals updated on refresh)")

    # ── Data loading ─────────────────────────────────────────────────────

    def _refresh(self, force: bool = False):
        if self._worker and self._worker.isRunning():
            return

        self._verdict_panel.show_loading()
        if hasattr(self, "_extended_context_panel"):
            self._extended_context_panel.show_loading()
        if hasattr(self, "_orderflow_panel"):
            self._orderflow_panel.show_loading()
        if hasattr(self, "_status_bar"):
            self._status_bar.showMessage("Fetching data…")

        s = self._settings
        horizon_str = self._horizon_combo.currentText() if hasattr(self, "_horizon_combo") else "14 days"
        horizon = int(horizon_str.split()[0])
        interval = self._interval_combo.currentText() if hasattr(self, "_interval_combo") else s.get("interval", "1d")
        n_analogs = self._analog_slider.value() if hasattr(self, "_analog_slider") else s.get("n_analogs", 20)

        self._worker = DataWorker(
            interval=interval,
            n_analogs=n_analogs,
            horizon=horizon,
            force_refresh=force,
        )
        self._worker.ready.connect(self._on_data_ready)
        self._worker.error.connect(self._on_data_error)
        self._worker.start()

    def _on_data_ready(self, sig: dict, analogs, rec: dict):
        self._sig = sig
        self._analogs = analogs
        self._rec = rec

        self._verdict_panel.update(sig, rec)
        self._poll_price()  # re-fetch live price; update() just wrote the stale OHLCV close
        self._detail_panel.update(sig)
        if hasattr(self, "_extended_context_panel"):
            self._extended_context_panel.update(sig)
        if hasattr(self, "_journal_panel"):
            self._journal_panel.update(sig, rec)
        if hasattr(self, "_orderflow_panel"):
            self._orderflow_panel.update(sig.get("cvd_data"))

        horizon_str = self._horizon_combo.currentText() if hasattr(self, "_horizon_combo") else "14 days"
        horizon = int(horizon_str.split()[0])
        if hasattr(self, "_analog_panel"):
            self._analog_panel.set_data(analogs, horizon)

        self._status_bar.showMessage(f"Updated  |  {sig.get('current_price', 0):,.2f} USD")

    def _on_data_error(self, msg: str):
        self._verdict_panel.show_error(msg)
        self._status_bar.showMessage(f"Error: {msg[:80]}")

    # ── Settings persistence ──────────────────────────────────────────────

    def _load_settings(self) -> dict:
        try:
            return json.loads(_SETTINGS_FILE.read_text())
        except Exception:
            return {"interval": "1d", "n_analogs": 20, "horizon": 14}

    def _save_settings(self):
        horizon_str = self._horizon_combo.currentText()
        self._settings = {
            "interval": self._interval_combo.currentText(),
            "n_analogs": self._analog_slider.value(),
            "horizon": int(horizon_str.split()[0]),
        }
        _SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
        _SETTINGS_FILE.write_text(json.dumps(self._settings, indent=2))
        self._status_bar.showMessage("Settings saved.")
