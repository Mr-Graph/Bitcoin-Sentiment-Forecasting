"""Separate Phase 2 settings; accepted acquisition configurations stay unchanged."""
from pathlib import Path
import re

import yaml


def load_settings(path):
    settings = yaml.safe_load(Path(path).read_text())
    options = settings["inference"]
    if options["device"] not in {"auto", "cpu", "mps"}:
        raise ValueError("device must be auto, cpu or mps")
    if options["max_length"] < 4 or min(options["batch_size"], options["cpu_batch_size"]) < 1:
        raise ValueError("Invalid token length or batch size")
    if options["dtype"] != "float32" or options["padding"] != "longest" or not options["truncation"]:
        raise ValueError("This implementation validates float32 with dynamic padding and truncation")
    for model in settings["models"].values():
        if not re.fullmatch(r"[0-9a-f]{40}", model["revision"]):
            raise ValueError("Every neural checkpoint must be pinned to a full commit SHA")
    return settings
