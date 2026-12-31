#!/usr/bin/env python3
"""Run the pre-2024 forecasting study with the pinned Phase 4A environment."""
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/phase2/matplotlib"))

from btc_sentiment.forecasting.pipeline import main

if __name__ == "__main__":
    main()
