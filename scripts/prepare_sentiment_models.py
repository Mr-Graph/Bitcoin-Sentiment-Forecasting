#!/usr/bin/env python3
"""Download the two pinned pretrained checkpoints, without executing inference."""
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("HF_HOME", str(ROOT / ".cache/phase2/huggingface"))
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")

from btc_sentiment.sentiment.settings import load_settings
from btc_sentiment.sentiment.provenance import prepare_models

if __name__ == "__main__":
    import json
    records = prepare_models(ROOT, load_settings(ROOT / "config/phase2.yaml"))
    print(json.dumps({method: {"revision": value["revision"], "label_mapping": value["canonical_id2label"]}
                      for method, value in records.items()}, indent=2))
