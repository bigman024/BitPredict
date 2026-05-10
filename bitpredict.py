"""Launch BitPredict desktop app.

Usage:
    python bitpredict.py
    venv/bin/python bitpredict.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from app.main import run

if __name__ == "__main__":
    run()
