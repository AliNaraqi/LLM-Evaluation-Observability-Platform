from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import Any

from app.datasets.versioning import detect_document_changes


def rebuild_affected_samples(
    previous_documents: Mapping[str, Any] | Any,
    current_documents: Mapping[str, Any] | Any,
    existing_samples: Iterable[Any],
    document_to_sample_ids: Callable[[str], Iterable[str]],
    build_sample: Callable[[str, Any], Any],
) -> tuple[list[Any], dict[str, list[str]]]:
    """Rebuild samples associated with new or modified documents.

    Deleted documents remove their associated samples.  Documents that are unchanged
    leave their existing samples untouched.
    """
    if hasattr(previous_documents, "items"):
        previous_manifest = {
            str(key): (
                value if isinstance(value, str) else repr(value)
            )
            for key, value in previous_documents.items()
        }
    else:
        previous_manifest = previous_documents

    if hasattr(current_documents, "items"):
        current_manifest = {
            str(key): (
                value if isinstance(value, str) else repr(value)
            )
            for key, value in current_documents.items()
        }
    else:
        current_manifest = current_documents

    changes = detect_document_changes(previous_manifest, current_manifest)
    affected_ids = set()
    for document in changes["new"] + changes["modified"] + changes["deleted"]:
        affected_ids.update(document_to_sample_ids(document))

    rebuilt = []
    for sample in existing_samples:
        sample_id = getattr(sample, "id", None)
        if sample_id is not None and str(sample_id) not in affected_ids:
            rebuilt.append(sample)

    for document in changes["new"] + changes["modified"]:
        for sample_id in document_to_sample_ids(document):
            rebuilt.append(build_sample(str(sample_id), current_documents[document]))

    return rebuilt, changes


build_evaluation_dataset = rebuild_affected_samples
