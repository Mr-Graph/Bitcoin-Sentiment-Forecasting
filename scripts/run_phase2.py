#!/usr/bin/env python3
"""Run complete local Phase 2, reusing interrupted or completed inference caches."""
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/phase2/matplotlib"))

from btc_sentiment.sentiment.pipeline import main

if __name__ == "__main__":
    main()
