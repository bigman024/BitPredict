"""BitPredict — QApplication entry point."""

from __future__ import annotations

import sys

from PyQt6.QtGui import QIcon
from PyQt6.QtWidgets import QApplication

from app.icon import btc_icon_pixmap
from app.main_window import MainWindow


def run():
    app = QApplication(sys.argv)
    app.setApplicationName("BitPredict")
    app.setStyle("Fusion")
    app.setWindowIcon(QIcon(btc_icon_pixmap(64)))

    window = MainWindow()
    window.show()

    sys.exit(app.exec())
