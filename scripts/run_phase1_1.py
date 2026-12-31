#!/usr/bin/env python3
"""Run Phase 1.1 offline against the preserved Phase 1 snapshots."""
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))

from btc_sentiment.sensitivity import main

if __name__ == "__main__":
    main()
