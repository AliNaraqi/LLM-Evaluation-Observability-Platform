import json

from app.core.schemas import EvaluationRequest, EvaluationSample
from app.datasets.versioning import (
    DatasetSnapshotStore,
    detect_document_changes,
    fingerprint_evaluation_dataset,
    fingerprint_source_documents,
)
from app.evaluation.regression import dataset_versions_compatible


def test_evaluation_request_has_dataset_versions():
    request = EvaluationRequest(
        dataset_id="rag-fiqa",
        dataset_version="v2",
        corpus_version="corpus-7",
        samples=[EvaluationSample(question="q", answer="a")],
    )
    assert request.dataset_id == "rag-fiqa"
    assert request.dataset_version == "v2"
    assert request.corpus_version == "corpus-7"


def test_dataset_and_document_fingerprints_are_deterministic(tmp_path):
    sample = EvaluationSample(question="q", answer="a", contexts=["ctx"])
    assert fingerprint_evaluation_dataset([sample]) == fingerprint_evaluation_dataset([sample])

    source = tmp_path / "documents"
    source.mkdir()
    (source / "a.txt").write_text("hello", encoding="utf-8")
    assert fingerprint_source_documents(source) == fingerprint_source_documents(source)


def test_immutable_snapshot_is_reproducible(tmp_path):
    store = DatasetSnapshotStore(tmp_path)
    samples = [EvaluationSample(question="q", answer="a")]
    first = store.store_snapshot("rag", "v1", "c1", samples)
    second = store.store_snapshot("rag", "v1", "c1", samples)
    assert first == second

    changed = store.load_snapshot("rag", "v1")
    changed["samples"][0]["answer"] = "changed"
    with (tmp_path / "rag" / "v1.json").open("w", encoding="utf-8") as handle:
        json.dump(changed, handle)

    try:
        store.store_snapshot("rag", "v1", "c1", samples)
        raise AssertionError("immutable snapshot collision was not detected")
    except ValueError:
        pass


def test_detect_new_modified_and_deleted_documents():
    changes = detect_document_changes(
        {"same.txt": "a", "modified.txt": "old", "deleted.txt": "gone"},
        {"same.txt": "a", "modified.txt": "new", "new.txt": "added"},
    )
    assert changes == {
        "new": ["new.txt"],
        "modified": ["modified.txt"],
        "deleted": ["deleted.txt"],
    }


def test_regression_rejects_incompatible_dataset_versions():
    compatible, reason = dataset_versions_compatible(
        {"dataset_id": "rag", "dataset_version": "v1", "corpus_version": "c1"},
        {"dataset_id": "rag", "dataset_version": "v2", "corpus_version": "c1"},
    )
    assert not compatible
    assert reason is not None


def test_regression_accepts_matching_versions():
    compatible, reason = dataset_versions_compatible(
        {"dataset_id": "rag", "dataset_version": "v1", "corpus_version": "c1"},
        {"dataset_id": "rag", "dataset_version": "v1", "corpus_version": "c1"},
    )
    assert compatible
    assert reason is None
