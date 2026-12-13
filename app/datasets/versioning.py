from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any


def sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def fingerprint_bytes(content: bytes) -> str:
    return sha256_bytes(content)


def fingerprint_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_fingerprint(value: Any) -> str:
    if hasattr(value, "model_dump"):
        value = value.model_dump(mode="json")
    if isinstance(value, (list, tuple)):
        value = [item.model_dump(mode="json") if hasattr(item, "model_dump") else item for item in value]
    if isinstance(value, Path):
        return fingerprint_file(value)
    if isinstance(value, bytes):
        return fingerprint_bytes(value)
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return fingerprint_bytes(payload.encode("utf-8"))


def fingerprint_evaluation_dataset(samples: Any) -> str:
    return canonical_fingerprint(samples)


def fingerprint_source_documents(documents: Mapping[str, Any] | str | Path) -> str:
    if isinstance(documents, (str, Path)):
        root = Path(documents)
        if root.is_file():
            return fingerprint_file(root)
        manifest: dict[str, str] = {}
        for path in sorted(p for p in root.rglob("*") if p.is_file()):
            relative = path.relative_to(root).as_posix()
            manifest[relative] = fingerprint_file(path)
        return canonical_fingerprint(manifest)

    if hasattr(documents, "items"):
        return canonical_fingerprint({str(k): canonical_fingerprint(v) for k, v in documents.items()})
    if isinstance(documents, Iterable):
        return canonical_fingerprint(list(documents))
    return canonical_fingerprint(documents)


fingerprint_dataset = fingerprint_evaluation_dataset
fingerprint_documents = fingerprint_source_documents


def snapshot_source_documents(documents: Mapping[str, Any] | str | Path) -> dict[str, str]:
    if isinstance(documents, (str, Path)):
        root = Path(documents)
        if root.is_file():
            return {root.name: fingerprint_file(root)}
        return {
            path.relative_to(root).as_posix(): fingerprint_file(path)
            for path in sorted(p for p in root.rglob("*") if p.is_file())
        }
    if hasattr(documents, "items"):
        return {str(k): canonical_fingerprint(v) for k, v in documents.items()}
    return {str(index): canonical_fingerprint(value) for index, value in enumerate(documents)}


def detect_document_changes(
    previous: Mapping[str, str] | str | Path,
    current: Mapping[str, str] | str | Path,
) -> dict[str, list[str]]:
    if not isinstance(previous, Mapping):
        previous = snapshot_source_documents(previous)
    if not isinstance(current, Mapping):
        current = snapshot_source_documents(current)

    previous_keys = set(previous)
    current_keys = set(current)
    modified = sorted(key for key in previous_keys & current_keys if previous[key] != current[key])
    return {
        "new": sorted(current_keys - previous_keys),
        "modified": modified,
        "deleted": sorted(previous_keys - current_keys),
    }


# A compatibility-friendly alias for callers that use a more explicit name.
detect_source_document_changes = detect_document_changes
detect_source_changes = detect_document_changes
generate_dataset_fingerprint = fingerprint_evaluation_dataset
generate_corpus_fingerprint = fingerprint_source_documents


class DatasetSnapshotStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def snapshot_path(self, dataset_id: str, dataset_version: str) -> Path:
        safe_dataset = "".join(char if char.isalnum() or char in "._-" else "_" for char in dataset_id)
        safe_version = "".join(char if char.isalnum() or char in "._-" else "_" for char in dataset_version)
        directory = self.root / safe_dataset
        directory.mkdir(parents=True, exist_ok=True)
        return directory / f"{safe_version}.json"

    def store_snapshot(
        self,
        dataset_id: str,
        dataset_version: str,
        corpus_version: str,
        samples: Any,
        corpus_fingerprint: str | None = None,
        source_documents: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        dataset_fingerprint = fingerprint_evaluation_dataset(samples)
        if corpus_fingerprint is None:
            corpus_fingerprint = fingerprint_source_documents(source_documents or {})
        if hasattr(samples, "model_dump"):
            snapshot_samples = samples.model_dump(mode="json")
        elif isinstance(samples, (list, tuple)):
            snapshot_samples = [
                item.model_dump(mode="json") if hasattr(item, "model_dump") else item
                for item in samples
            ]
        else:
            snapshot_samples = samples
        snapshot = {
            "dataset_id": dataset_id,
            "dataset_version": dataset_version,
            "corpus_version": corpus_version,
            "dataset_fingerprint": dataset_fingerprint,
            "corpus_fingerprint": corpus_fingerprint,
            "samples": snapshot_samples,
        }
        path = self.snapshot_path(dataset_id, dataset_version)
        if path.exists():
            existing = json.loads(path.read_text("utf-8"))
            if existing != snapshot:
                raise ValueError(
                    f"Immutable dataset snapshot collision for {dataset_id}@{dataset_version}"
                )
            return existing

        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(snapshot, sort_keys=True, indent=2), encoding="utf-8")
        temporary.replace(path)
        return snapshot

    def load_snapshot(self, dataset_id: str, dataset_version: str) -> dict[str, Any]:
        path = self.snapshot_path(dataset_id, dataset_version)
        if not path.exists():
            raise FileLookupError(str(path))
        return json.loads(path.read_text("utf-8"))


store_immutable_snapshot = DatasetSnapshotStore.store_snapshot


def store_dataset_snapshot(root: str | Path, *args, **kwargs) -> dict[str, Any]:
    return DatasetSnapshotStore(root).store_snapshot(*args, **kwargs)
