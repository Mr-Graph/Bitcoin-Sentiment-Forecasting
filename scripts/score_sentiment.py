#!/usr/bin/env python3
"""Score the exact-text union once; cached results are reused by the full pipeline."""
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/phase2/matplotlib"))

if __name__ == "__main__":
    import logging
    import time
    from btc_sentiment.sentiment.settings import load_settings
    from btc_sentiment.sentiment.inference import run_inference

    (ROOT / "logs").mkdir(exist_ok=True)
    logging.Formatter.converter = time.gmtime
    logging.basicConfig(level=logging.INFO, format="%(asctime)sZ %(levelname)s %(name)s: %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(ROOT / "logs/phase2_inference.log")])
    settings = load_settings(ROOT / "config/phase2.yaml")
    report = run_inference(ROOT, settings)
    print("Completed exact-text union inference:", report["unique_exact_texts"], "inputs per method")
