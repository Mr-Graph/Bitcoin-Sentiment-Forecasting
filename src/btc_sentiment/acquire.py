"""Acquire pinned public tweets and a separately cached Yahoo OHLCV snapshot."""
import json
import logging
import shutil
import time
from pathlib import Path

import pandas as pd
from datasets import load_dataset
from huggingface_hub import HfApi, hf_hub_download
import yfinance as yf

from .config import bounds
from .io import sha256, utc_now, write_json

LOG = logging.getLogger(__name__)


def acquire_tweets(config, root):
    source = config["dataset"]
    folder = root / "data/raw/huggingface" / source["revision"]
    folder.mkdir(parents=True, exist_ok=True)
    manifest_path = folder / "provenance.json"
    snapshot = folder / "tweets.parquet"
    if manifest_path.exists() and snapshot.exists():
        manifest = json.loads(manifest_path.read_text())
        if sha256(snapshot) != manifest["snapshot_sha256"]:
            raise ValueError("Cached tweet snapshot checksum mismatch")
        LOG.info("Reusing verified tweet snapshot %s", snapshot)
        return pd.read_parquet(snapshot), manifest

    info = HfApi().dataset_info(source["id"], revision=source["revision"])
    if info.sha != source["revision"]:
        raise ValueError("Hugging Face returned an unexpected dataset revision")
    LOG.info("Loading %s configuration=%s revision=%s", source["id"],
             source["config"], info.sha)
    dataset = load_dataset(source["id"], name=source["config"],
                           revision=info.sha, split=source["split"],
                           cache_dir=str(root / ".cache/datasets"))
    dataset.to_parquet(str(snapshot))
    card = hf_hub_download(source["id"], "README.md", repo_type="dataset",
                           revision=info.sha, cache_dir=str(root / ".cache/huggingface"))
    shutil.copyfile(card, folder / "dataset_card.md")
    manifest = {
        "provider": "Hugging Face; third-party collection by Stephan Akkerman",
        "url": "https://huggingface.co/datasets/" + source["id"],
        "dataset_id": source["id"], "configuration": source["config"],
        "split": source["split"], "revision": info.sha,
        "dataset_version": str(dataset.info.version),
        "dataset_fingerprint": dataset._fingerprint,
        "retrieved_at_utc": utc_now(), "rows": len(dataset),
        "features": str(dataset.features), "license_in_dataset_card": "mit",
        "snapshot_path": str(snapshot.relative_to(root)),
        "snapshot_sha256": sha256(snapshot),
        "card_sha256": sha256(folder / "dataset_card.md"),
        "collection_statement": "Downloaded an existing dataset; we did not scrape Twitter/X.",
    }
    write_json(manifest_path, manifest)
    return dataset.to_pandas(), manifest


def acquire_market(config, root, refresh=False):
    start, stop = bounds(config)
    ticker = config["market"]["ticker"]
    folder = root / "data/raw/market"
    folder.mkdir(parents=True, exist_ok=True)
    stem = f"{ticker}_{start.date()}_{stop.date()}"
    snapshot = folder / (stem + ".parquet")
    manifest_path = folder / (stem + ".json")
    if snapshot.exists() and manifest_path.exists() and not refresh:
        manifest = json.loads(manifest_path.read_text())
        if sha256(snapshot) != manifest["snapshot_sha256"]:
            raise ValueError("Cached market snapshot checksum mismatch")
        LOG.info("Reusing verified market snapshot %s", snapshot)
        return pd.read_parquet(snapshot), manifest
    yf.set_tz_cache_location(str(root / ".cache/yfinance"))
    errors = []
    for attempt in range(1, config["market"]["attempts"] + 1):
        try:
            LOG.info("Downloading %s daily OHLCV (attempt %s)", ticker, attempt)
            data = yf.download(ticker, start=str(start.date()), end=str(stop.date()),
                               interval="1d", auto_adjust=False, back_adjust=False,
                               repair=False, keepna=True, actions=False, progress=False,
                               threads=False, ignore_tz=False, timeout=30,
                               multi_level_index=False)
            if data is None or data.empty:
                raise RuntimeError("yfinance returned no rows; inspect Yahoo/network logs")
            if isinstance(data.columns, pd.MultiIndex):
                data.columns = data.columns.get_level_values(0)
            if data.index.tz is None:
                raise ValueError("yfinance returned naive dates despite ignore_tz=False")
            original_timezone = str(data.index.tz)
            data.index = data.index.tz_convert("UTC")
            data.index.name = "date"
            data = data.rename(columns=lambda c: c.lower().replace(" ", "_"))
            data.to_parquet(snapshot)
            manifest = {
                "provider": "Yahoo Finance via yfinance", "ticker": ticker,
                "start_inclusive": str(start.date()), "end_exclusive": str(stop.date()),
                "interval": "1d", "auto_adjust": False, "repair": False,
                "retrieved_at_utc": utc_now(), "source_timezone": original_timezone,
                "rows": len(data), "previous_attempt_errors": errors,
                "snapshot_path": str(snapshot.relative_to(root)),
                "snapshot_sha256": sha256(snapshot),
            }
            write_json(manifest_path, manifest)
            return data, manifest
        except Exception as exc:
            errors.append(f"{type(exc).__name__}: {exc}")
            LOG.exception("Market acquisition attempt %s failed", attempt)
            if attempt < config["market"]["attempts"]:
                time.sleep(2 * attempt)
    raise RuntimeError("Market acquisition failed: " + "; ".join(errors))
