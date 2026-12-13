import random

from datasets import load_dataset


# Pinned to the parquet conversion revision so BEIR config/code and query data
# are reproducible instead of following a mutable default branch.
BEIR_DATASET_REVISION = "refs/convert/parquet"


def load_beir(name: str, split: str = "test", limit: int = 100) -> list[dict]:
    """Load a BEIR dataset and normalize it into evaluation samples."""
    dataset = load_dataset("BeIR/beir", name=name, split=split, revision=BEIR_DATASET_REVISION)
    if limit:
        dataset = dataset.select(range(min(limit, len(dataset))))

    records = []
    for row in dataset:
        records.append({
            "question": row.get("query") or row.get("text") or "",
            "answer": row.get("answer") or row.get("text") or "",
            "contexts": row.get("contexts") or [],
            "ground_truth": row.get("positive") or row.get("answer"),
        })
    random.shuffle(records)
    return records
