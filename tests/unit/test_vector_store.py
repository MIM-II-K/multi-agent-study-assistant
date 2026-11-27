"""Persistent FAISS store: add/search/remove, persistence across instances, corruption detection, filters."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from bson import ObjectId

from app.processing.vector_store import CorruptIndexError, FaissVectorStore

DIM = 8


def vecs(*rows: list[float]) -> np.ndarray:
    m = np.asarray(rows, dtype=np.float32)
    return m / np.linalg.norm(m, axis=1, keepdims=True)


@pytest.fixture
def keys() -> tuple[str, str]:
    return str(ObjectId()), str(ObjectId())


def store(root: Path, model: str = "m1") -> FaissVectorStore:
    return FaissVectorStore(root, dimension=DIM, model_name=model)


def test_add_search_remove(tmp_path: Path, keys: tuple[str, str]) -> None:
    s = store(tmp_path)
    data = vecs([1, 0, 0, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0, 0, 0])
    assert s.add(*keys, [10, 11, 12], data) == 3
    hits = s.search(*keys, vecs([1, 0, 0, 0, 0, 0, 0, 0])[0], k=2)
    assert [h[0] for h in hits] == [10, 12] and hits[0][1] == pytest.approx(1.0)
    assert s.remove(*keys, [10]) == 1
    assert [h[0] for h in s.search(*keys, data[0], k=5)] == [12, 11]
    assert np.allclose(s.reconstruct(*keys, 11), data[1])


def test_persists_across_instances_and_reports_status(tmp_path: Path, keys: tuple[str, str]) -> None:
    store(tmp_path).add(*keys, [1, 2], vecs([1, 0, 0, 0, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0, 0, 0]))
    fresh = store(tmp_path)  # simulates an application restart
    status = fresh.status(*keys)
    assert status.exists and status.healthy and status.count == 2 and status.model == "m1"
    assert fresh.search(*keys, vecs([0, 0, 1, 0, 0, 0, 0, 0])[0], k=1)[0][0] == 2


def test_missing_index_is_empty_not_an_error(tmp_path: Path, keys: tuple[str, str]) -> None:
    s = store(tmp_path)
    assert not s.status(*keys).exists
    assert s.count(*keys) == 0 and s.search(*keys, np.ones(DIM, dtype=np.float32), k=3) == []


def test_tampered_index_is_detected(tmp_path: Path, keys: tuple[str, str]) -> None:
    store(tmp_path).add(*keys, [1], vecs([1, 0, 0, 0, 0, 0, 0, 0]))
    index_file = tmp_path / keys[0] / keys[1] / "index.faiss"
    index_file.write_bytes(index_file.read_bytes()[:-7] + b"garbage")
    fresh = store(tmp_path)
    assert fresh.status(*keys).reason == "checksum mismatch"
    with pytest.raises(CorruptIndexError):
        fresh.count(*keys)


def test_dimension_mismatch_is_detected(tmp_path: Path, keys: tuple[str, str]) -> None:
    store(tmp_path).add(*keys, [1], vecs([1, 0, 0, 0, 0, 0, 0, 0]))
    other = FaissVectorStore(tmp_path, dimension=4, model_name="m2")
    assert other.status(*keys).reason == "dimension mismatch"


def test_reload_when_another_worker_writes(tmp_path: Path, keys: tuple[str, str]) -> None:
    a, b = store(tmp_path), store(tmp_path)
    a.add(*keys, [1], vecs([1, 0, 0, 0, 0, 0, 0, 0]))
    assert b.count(*keys) == 1
    a.add(*keys, [2], vecs([0, 1, 0, 0, 0, 0, 0, 0]))
    assert b.count(*keys) == 2  # b notices the newer manifest and reloads


def test_allowed_ids_filter(tmp_path: Path, keys: tuple[str, str]) -> None:
    s = store(tmp_path)
    s.add(*keys, [1, 2, 3], vecs([1, 0, 0, 0, 0, 0, 0, 0], [0.9, 0.1, 0, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0, 0, 0]))
    q = vecs([1, 0, 0, 0, 0, 0, 0, 0])[0]
    assert [h[0] for h in s.search(*keys, q, k=3, allowed_ids=[2, 3])] == [2, 3]
    assert s.search(*keys, q, k=3, allowed_ids=[]) == []


def test_replace_all_and_delete(tmp_path: Path, keys: tuple[str, str]) -> None:
    s = store(tmp_path)
    s.add(*keys, [1, 2], vecs([1, 0, 0, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0, 0, 0]))
    assert s.replace_all(*keys, [5], vecs([0, 0, 0, 1, 0, 0, 0, 0])) == 1
    manifest = json.loads((tmp_path / keys[0] / keys[1] / "manifest.json").read_text())
    assert manifest["count"] == 1 and manifest["model"] == "m1"
    s.delete_index(*keys)
    assert not s.status(*keys).exists


def test_rejects_unsafe_keys_and_bad_shapes(tmp_path: Path, keys: tuple[str, str]) -> None:
    s = store(tmp_path)
    with pytest.raises(ValueError):
        s.count("../etc", keys[1])
    with pytest.raises(ValueError):
        s.add(*keys, [1], np.ones((1, 3), dtype=np.float32))
    with pytest.raises(ValueError):
        s.add(*keys, [1, 2], np.ones((1, DIM), dtype=np.float32))


def test_add_is_idempotent_for_existing_ids(tmp_path: Path, keys: tuple[str, str]) -> None:
    s = store(tmp_path)
    s.add(*keys, [1, 2], vecs([1, 0, 0, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0, 0, 0]))
    assert s.add(*keys, [2], vecs([0, 0, 1, 0, 0, 0, 0, 0])) == 2  # replaced, not duplicated
    assert np.allclose(s.reconstruct(*keys, 2), vecs([0, 0, 1, 0, 0, 0, 0, 0])[0])


def test_status_fast_path_still_detects_external_tampering(tmp_path: Path, keys: tuple[str, str]) -> None:
    s = store(tmp_path)
    s.add(*keys, [1], vecs([1, 0, 0, 0, 0, 0, 0, 0]))
    assert s.status(*keys).healthy  # cached fast path
    manifest = tmp_path / keys[0] / keys[1] / "manifest.json"
    manifest.write_text(manifest.read_text().replace('"count": 1', '"count": 5'))  # new mtime -> full check
    index_file = tmp_path / keys[0] / keys[1] / "index.faiss"
    index_file.write_bytes(b"broken")
    assert s.status(*keys).reason == "checksum mismatch"