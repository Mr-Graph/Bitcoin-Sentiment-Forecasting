"""Load and validate the single reproducible pipeline configuration."""
from pathlib import Path
import re

import pandas as pd
import yaml

from .timestamps import timestamp_policy


def load_config(path):
    with Path(path).open() as handle:
        config = yaml.safe_load(handle)
    start, stop = bounds(config)
    if start >= stop:
        raise ValueError("The research start date must precede the exclusive end date")
    if not re.fullmatch(r"[0-9a-f]{40}", config["dataset"]["revision"]):
        raise ValueError("Pin the Hugging Face dataset to a full commit SHA")
    if config["dataset"]["config"] != "default":
        raise ValueError("Phase 1 requires the default dataset configuration")
    if config["preprocessing"]["language_policy"] != "remove_confident_non_english":
        raise ValueError("Unsupported language policy")
    timestamp_policy(config)
    return config


def bounds(config):
    start = pd.Timestamp(config["research"]["start_date"], tz="UTC")
    stop = pd.Timestamp(config["research"]["end_date"], tz="UTC") + pd.Timedelta(days=1)
    if start != start.normalize() or stop != stop.normalize():
        raise ValueError("Research bounds must be dates at UTC midnight")
    return start, stop


def calendar(config):
    start, stop = bounds(config)
    return pd.date_range(start, stop, inclusive="left", freq="D", name="date")
