"""Transactional, resumable exact-text cache, with explicit failed predictions."""
import hashlib
import json
from pathlib import Path
import sqlite3

from ..io import utc_now


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def text_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def cache_key(text, identity):
    if not isinstance(text, str) or not text:
        raise ValueError("Inference input must be an exact, nonempty string")
    return hashlib.sha256(canonical_json({"schema": 1, "input_text": text, "identity": identity}).encode("utf-8")).hexdigest()


class PredictionCache:
    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(str(path))
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute("""CREATE TABLE IF NOT EXISTS predictions (
            cache_key TEXT PRIMARY KEY, input_text TEXT NOT NULL, identity_json TEXT NOT NULL,
            status TEXT NOT NULL CHECK(status IN ('success','failed')), payload_json TEXT,
            error TEXT, attempts INTEGER NOT NULL, device_used TEXT NOT NULL, updated_at_utc TEXT NOT NULL)""")
        self.connection.execute("""CREATE TABLE IF NOT EXISTS runtime_events (
            event_id INTEGER PRIMARY KEY, method TEXT NOT NULL, details_json TEXT NOT NULL,
            recorded_at_utc TEXT NOT NULL)""")
        self.connection.commit()

    def get(self, text, identity):
        key = cache_key(text, identity)
        row = self.connection.execute(
            "SELECT input_text, identity_json, status, payload_json, error, attempts, device_used FROM predictions WHERE cache_key=?", (key,)).fetchone()
        if row is None:
            return None
        if row[0] != text or row[1] != canonical_json(identity):
            raise ValueError("Cache key/input/settings mismatch; refusing inconsistent cached inference")
        payload = json.loads(row[3]) if row[3] else {}
        return {**payload, "cache_key": key, "input_text_sha256": text_hash(text),
                "prediction_status": row[2], "inference_error": row[4],
                "inference_attempts": row[5], "device_used": row[6]}

    def put_batch(self, values, identity):
        with self.connection:
            for text, payload, error, device in values:
                key = cache_key(text, identity)
                status = "failed" if error else "success"
                if status == "success" and payload is None:
                    raise ValueError("A successful prediction requires a payload")
                self.connection.execute("""INSERT INTO predictions VALUES (?,?,?,?,?,?,?,?,?)
                    ON CONFLICT(cache_key) DO UPDATE SET status=excluded.status,
                    payload_json=excluded.payload_json,error=excluded.error,
                    attempts=predictions.attempts+1,device_used=excluded.device_used,
                    updated_at_utc=excluded.updated_at_utc""",
                    (key, text, canonical_json(identity), status,
                     canonical_json(payload) if payload is not None else None, error, 1, device, utc_now()))

    def event(self, method, details):
        with self.connection:
            self.connection.execute("INSERT INTO runtime_events(method,details_json,recorded_at_utc) VALUES (?,?,?)",
                                    (method, canonical_json(details), utc_now()))

    def close(self):
        self.connection.close()
