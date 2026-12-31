#!/usr/bin/env python3
"""Prepare Phase 3 offline from the accepted project artifacts."""
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/phase2/matplotlib"))

from btc_sentiment.features.pipeline import main

if __name__ == "__main__":
    main()
