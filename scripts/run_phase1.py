#!/usr/bin/env python3
"""Run from any directory without an editable package installation."""
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
# Keep provider/model caches local and excluded from version control.
os.environ.setdefault("HF_HOME", str(ROOT / ".cache/huggingface"))
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
os.environ.setdefault("TZ", "UTC")

from btc_sentiment.pipeline import main

if __name__ == "__main__":
    main()
