"""Pretrained neural and rule-based inference with explicit retries and CPU fallback."""
import importlib.metadata
import json
import logging
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from vaderSentiment import vaderSentiment

from ..io import sha256, utc_now
from .cache import canonical_json
from .labels import neural_result, resolve_labels
from .provenance import model_directory
from .validation import validate_predictions

LOG = logging.getLogger(__name__)
SCORE_COLUMNS = ["sentiment_score", "predicted_class", "positive_probability", "negative_probability",
                 "neutral_probability", "vader_positive", "vader_negative", "vader_neutral", "vader_compound",
                 "raw_token_count", "truncated", "original_predicted_class"]


def prediction_frame(texts, identity, cache):
    rows = []
    for text in texts:
        value = cache.get(text, identity)
        if value is None:
            raise ValueError("An input has no cached success or explicit failure")
        rows.append({"model_input_text": text, **value})
    result = pd.DataFrame(rows)
    for column in SCORE_COLUMNS:
        if column not in result:
            result[column] = np.nan
    return result


def vader_provenance(settings):
    version = importlib.metadata.version("vaderSentiment")
    if version != settings["vader"]["version"]:
        raise ValueError("Installed VADER version differs from configuration")
    package = Path(vaderSentiment.__file__).parent
    paths = [Path(vaderSentiment.__file__), package / "vader_lexicon.txt", package / "emoji_utf8_lexicon.txt"]
    return {
        "model_id": "vaderSentiment", "revision": version, "license": "MIT",
        "score_semantics": "Rule-based valence proportions and normalized compound; not neural posterior probabilities",
        "documented_training_period": "VADER was published in 2014; this package includes later lexicon/emoji changes. No dated end-to-end lexicon construction manifest is supplied; no neural training period applies.",
        "temporal_limitations": "The original method predates 2022, but exact resource construction cutoff is not independently certified. No claim of fully point-in-time validation.",
        "source": "https://github.com/cjhutto/vaderSentiment",
        "resource_files": [{"name": path.name, "sha256": sha256(path)} for path in paths],
    }


def score_vader(texts, settings, cache):
    started = time.perf_counter()
    provenance = vader_provenance(settings)
    identity = {"method": "vader", "model": provenance["model_id"], "revision": provenance["revision"],
                "resource_files": provenance["resource_files"], "settings": settings["vader"],
                "input_transform": "exact text_clean, no added normalization", "schema": 1}
    cached = [cache.get(text, identity) for text in texts]
    pending = [text for text, row in zip(texts, cached) if row is None or row["prediction_status"] != "success"]
    analyzer = vaderSentiment.SentimentIntensityAnalyzer()
    values = []
    for text in pending:
        try:
            scores = analyzer.polarity_scores(text)
            label = ("positive" if scores["compound"] >= settings["vader"]["positive_compound_threshold"]
                     else "negative" if scores["compound"] <= settings["vader"]["negative_compound_threshold"] else "neutral")
            payload = {"vader_positive": scores["pos"], "vader_negative": scores["neg"], "vader_neutral": scores["neu"],
                       "vader_compound": scores["compound"], "sentiment_score": scores["compound"],
                       "predicted_class": label, "original_predicted_class": label,
                       "raw_token_count": None, "truncated": False}
            values.append((text, payload, None, "cpu"))
        except Exception as exc:
            values.append((text, None, f"{type(exc).__name__}: {exc}", "cpu"))
        if len(values) == 256:
            cache.put_batch(values, identity)
            values = []
    if values:
        cache.put_batch(values, identity)
    frame = prediction_frame(texts, identity, cache)
    validation = validate_predictions(frame, "vader")
    runtime = {"method": "vader", "completed_at_utc": utc_now(), "unique_inputs": len(texts),
               "cache_hits": len(texts) - len(pending), "inputs_attempted": len(pending),
               "elapsed_seconds": time.perf_counter() - started, "device": "cpu", "validation": validation}
    cache.event("vader", {"event": "inference_session", **runtime})
    return frame, identity, provenance, runtime


class NeuralEngine:
    def __init__(self, method, settings, root, provenance):
        self.method = method
        self.settings = settings
        self.options = settings["inference"]
        self.provenance = provenance
        self.local = model_directory(root, settings["models"][method])
        config = json.loads((self.local / "config.json").read_text())
        self.labels = resolve_labels(config["id2label"], config.get("label2id"))
        self.original_labels = {int(key): value for key, value in config["id2label"].items()}
        self.identity = {
            "method": method, "model": settings["models"][method]["id"],
            "revision": settings["models"][method]["revision"],
            "checkpoint_files": provenance["checkpoint_files"],
            "settings": {key: value for key, value in self.options.items() if key != "log_every_batches"},
            "software": {name: importlib.metadata.version(name) for name in ["torch", "transformers", "tokenizers", "safetensors", "numpy"]},
            "input_transform": "exact text_clean; checkpoint tokenizer only", "schema": 1,
        }
        self.tokenizer = None
        self.model = None
        self.device = "cpu"
        self.events = []

    def load(self):
        torch.set_num_threads(self.options["cpu_threads"])
        torch.manual_seed(self.options["seed"])
        np.random.seed(self.options["seed"])
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.local), use_fast=self.options["tokenizer_use_fast"],
                                                       local_files_only=True, trust_remote_code=False)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            str(self.local), local_files_only=True, trust_remote_code=False, use_safetensors=True,
            torch_dtype=torch.float32, attn_implementation=self.options["attention_implementation"])
        self.model.eval()
        self.model.requires_grad_(False)

    def predict(self, texts, device):
        if self.model.training:
            raise RuntimeError("Neural inference requires model.eval()")
        encoded = self.tokenizer(texts, padding=True, truncation=True, max_length=self.options["max_length"],
                                 return_attention_mask=True, return_tensors="pt")
        if "attention_mask" not in encoded:
            raise ValueError("Tokenizer did not return an attention mask")
        self.model.to(device)
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with torch.inference_mode():
            logits = self.model(**encoded).logits
            probabilities = torch.softmax(logits, dim=-1).to("cpu").numpy()
        return probabilities

    def select_device(self, texts, lengths):
        report = {"requested_device": self.options["device"], "mps_built": bool(torch.backends.mps.is_built()),
                  "mps_available": bool(torch.backends.mps.is_available()), "cpu_threads": torch.get_num_threads()}
        if self.options["device"] == "cpu" or not torch.backends.mps.is_available():
            report.update({"selected_device": "cpu", "mps_cpu_parity": {"status": "not_run_cpu_requested_or_mps_unavailable"}})
            self.device = "cpu"
            return report
        # Deterministic sample includes short, long, truncated and ordinary inputs.
        count = min(self.options["parity_samples"], len(texts))
        ordered = np.argsort(lengths, kind="stable")
        indices = ordered[np.linspace(0, len(texts) - 1, count, dtype=int)]
        sample = [texts[int(index)] for index in indices]
        try:
            cpu = self.predict(sample, "cpu")
            mps = self.predict(sample, "mps")
            close = bool(np.allclose(cpu, mps, atol=self.options["parity_atol"], rtol=self.options["parity_rtol"]))
            agreement = float((cpu.argmax(axis=1) == mps.argmax(axis=1)).mean())
            report["mps_cpu_parity"] = {"status": "passed" if close and agreement == 1 else "failed",
                "samples": count, "input_text_hashes": [__import__("hashlib").sha256(text.encode()).hexdigest() for text in sample],
                "max_absolute_probability_error": float(np.abs(cpu - mps).max()), "class_agreement": agreement,
                "atol": self.options["parity_atol"], "rtol": self.options["parity_rtol"],
                "cpu_reference_probabilities": cpu.tolist(), "mps_probabilities": mps.tolist()}
            self.device = "mps" if close and agreement == 1 else "cpu"
        except Exception as exc:
            self.device = "cpu"
            report["mps_cpu_parity"] = {"status": "failed_cpu_fallback", "error": f"{type(exc).__name__}: {exc}"}
        self.model.to(self.device)
        report["selected_device"] = self.device
        return report

    def score_batch(self, texts, lengths, cache):
        try:
            probabilities = self.predict(texts, self.device)
            values = []
            for text, length, distribution in zip(texts, lengths, probabilities):
                payload = neural_result(distribution, self.labels)
                payload.update({"raw_token_count": int(length), "truncated": bool(length > self.options["max_length"]),
                                "original_predicted_class": self.original_labels[int(distribution.argmax())]})
                values.append((text, payload, None, self.device))
            cache.put_batch(values, self.identity)
        except Exception as exc:
            event = {"event": "batch_failure", "device": self.device, "batch_size": len(texts),
                     "error": f"{type(exc).__name__}: {exc}", "time_utc": utc_now()}
            self.events.append(event)
            cache.event(self.method, event)
            LOG.exception("%s batch failed on %s; retrying explicitly", self.method, self.device)
            if self.device == "mps":
                self.device = "cpu"
                self.model.to("cpu")
                if torch.backends.mps.is_available():
                    torch.mps.empty_cache()
                self.score_batch(texts, lengths, cache)
            elif len(texts) > 1:
                midpoint = len(texts) // 2
                self.score_batch(texts[:midpoint], lengths[:midpoint], cache)
                self.score_batch(texts[midpoint:], lengths[midpoint:], cache)
            else:
                payload = {"raw_token_count": int(lengths[0]), "truncated": bool(lengths[0] > self.options["max_length"])}
                cache.put_batch([(texts[0], payload, event["error"], "cpu")], self.identity)

    def score(self, texts, cache):
        started = time.perf_counter()
        rows = [cache.get(text, self.identity) for text in texts]
        pending = [index for index, row in enumerate(rows) if row is None or row["prediction_status"] != "success"]
        runtime = {"method": self.method, "started_at_utc": utc_now(), "unique_inputs": len(texts),
                   "cache_hits": len(texts) - len(pending), "inputs_attempted": len(pending)}
        if pending:
            self.load()
            raw_lengths = []
            # Count tokens before truncation, including special tokens, without altering text.
            for offset in range(0, len(texts), 512):
                ids = self.tokenizer(texts[offset:offset + 512], padding=False, truncation=False,
                    return_attention_mask=False, return_token_type_ids=False, verbose=False)["input_ids"]
                raw_lengths.extend(len(tokens) for tokens in ids)
            runtime["device_validation"] = self.select_device(texts, raw_lengths)
            cache.event(self.method, {"event": "device_validation", **runtime["device_validation"]})
            # Stable length sorting minimizes padding; output alignment always uses exact keys.
            pending.sort(key=lambda index: min(raw_lengths[index], self.options["max_length"]))
            batch_size = self.options["batch_size"] if self.device == "mps" else self.options["cpu_batch_size"]
            inference_started = time.perf_counter()
            for batch_number, offset in enumerate(range(0, len(pending), batch_size), 1):
                indices = pending[offset:offset + batch_size]
                self.score_batch([texts[i] for i in indices], [raw_lengths[i] for i in indices], cache)
                if batch_number % self.options["log_every_batches"] == 0:
                    LOG.info("%s: %s/%s uncached texts attempted (%s)", self.method,
                             min(offset + batch_size, len(pending)), len(pending), self.device)
            runtime["inference_seconds"] = time.perf_counter() - inference_started
            runtime["final_device"] = self.device
            runtime["runtime_failures"] = self.events
            del self.model
            self.model = None
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
        else:
            runtime["device_validation"] = {"status": "cache_only; see persisted device-validation events"}
            runtime["inference_seconds"] = 0.0
        result = prediction_frame(texts, self.identity, cache)
        runtime["validation"] = validate_predictions(result, self.method)
        runtime["elapsed_seconds"] = time.perf_counter() - started
        runtime["completed_at_utc"] = utc_now()
        cache.event(self.method, {"event": "inference_session", **runtime})
        return result, self.identity, runtime
