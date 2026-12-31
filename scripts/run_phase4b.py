#!/usr/bin/env python3
"""Entry point for the Phase 4B holdout."""
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/phase2/matplotlib"))

from btc_sentiment.holdout.pipeline import main

if __name__ == "__main__":
    main()
