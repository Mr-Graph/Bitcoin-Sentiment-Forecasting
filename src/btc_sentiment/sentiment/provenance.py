"""Pin, download and checksum only pretrained safetensors plus tokenizer assets."""
import json
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

from ..io import sha256, utc_now, write_json
from .labels import resolve_labels


def model_directory(root, model):
    return root / ".cache/phase2/models" / (model["id"].replace("/", "--") + "--" + model["revision"])


def prepare_models(root, settings, offline=False):
    manifests = {}
    for method, model in settings["models"].items():
        local = model_directory(root, model)
        record_path = root / "results/phase2/provenance" / method / "provenance.json"
        if record_path.exists():
            record = json.loads(record_path.read_text())
            if record["revision"] != model["revision"] or record["model_id"] != model["id"]:
                raise ValueError("Provenance/checkpoint configuration mismatch")
            for item in record["checkpoint_files"]:
                path = local / item["name"]
                if not path.exists() or sha256(path) != item["sha256"]:
                    raise ValueError(f"Checkpoint checksum mismatch: {method}/{item['name']}")
            manifests[method] = record
            continue
        if offline:
            raise FileNotFoundError("Prepare pinned checkpoints online before offline inference")
        info = HfApi().model_info(model["id"], revision=model["revision"])
        if info.sha != model["revision"]:
            raise ValueError("Hugging Face did not resolve the requested checkpoint revision")
        snapshot_download(repo_id=model["id"], revision=info.sha, local_dir=str(local),
                          allow_patterns=["README.md", "config.json", "model.safetensors", "tokenizer.json",
                                          "tokenizer_config.json", "special_tokens_map.json", "vocab.*", "merges.txt"],
                          max_workers=2)
        classifier = json.loads((local / "config.json").read_text())
        mapping = resolve_labels(classifier["id2label"], classifier.get("label2id"))
        card = info.card_data.to_dict() if info.card_data is not None else {}
        folder = record_path.parent
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "model_card.md").write_bytes((local / "README.md").read_bytes())
        (folder / "classifier_config.json").write_bytes((local / "config.json").read_bytes())
        record = {
            "model_id": model["id"], "revision": info.sha,
            "repository_created_at": str(info.created_at), "repository_last_modified_at": str(info.last_modified),
            "retrieved_at_utc": utc_now(), "license_in_pinned_card": card.get("license"),
            "classifier_id2label": classifier["id2label"], "classifier_label2id": classifier.get("label2id"),
            "canonical_id2label": mapping, "documented_provenance": model["documented_provenance"],
            "checkpoint_format": "safetensors; no remote code; no training or fine-tuning",
            "model_card_sha256": sha256(folder / "model_card.md"),
            "checkpoint_files": [{"name": path.name, "bytes": path.stat().st_size, "sha256": sha256(path)}
                                 for path in sorted(local.iterdir()) if path.is_file()],
        }
        write_json(record_path, record)
        manifests[method] = record
    return manifests
