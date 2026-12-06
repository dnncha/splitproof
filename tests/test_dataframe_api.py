from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pytest

import splitproof
from splitproof.errors import DataError
from splitproof.policy import Policy

from conftest import make_rows


class _PandasLike:
    def __init__(self, records: list[dict[str, object]], columns: list[str] | None = None):
        self._records = records
        self.columns = list(columns) if columns is not None else list(records[0].keys())

    def to_dict(self, orient: str = "dict"):
        assert orient == "records"
        return list(self._records)


class _PolarsLike:
    def __init__(self, records: list[dict[str, object]]):
        self._records = records
        self.columns = list(records[0].keys())

    def to_dicts(self):
        return list(self._records)


def _columnar(rows: list[dict[str, str]]) -> dict[str, list[str]]:
    keys = list(rows[0].keys())
    return {key: [row[key] for row in rows] for key in keys}


def test_split_and_verify_in_memory_records_and_columnar_and_arrow(tmp_path: Path):
    rows = make_rows(families=12, members=4, seed=201)
    arrow_table = pa.Table.from_pylist(rows)
    pandas_like = _PandasLike(rows)
    polars_like = _PolarsLike(rows)
    anndata_like = SimpleNamespace(obs=pandas_like)
    columnar = _columnar(rows)

    kwargs = {
        "id": "accession",
        "similarity": {"sequence": {"column": "sequence", "kind": "protein"}},
        "groups": ["donor_id"],
        "label": "activity",
        "constraints": [
            {"kind": "similarity", "key": "sequence", "metric": "kmer_jaccard", "threshold": 0.3},
            {"kind": "disjoint", "key": "donor_id"},
        ],
        "fractions": {"train": 0.8, "test": 0.2},
        "seed": 7,
    }
    first = splitproof.split(rows, **kwargs)
    assert first.ok
    assert first.certificate["status"] == "satisfied"
    assert set(first.indices("train")).isdisjoint(set(first.indices("test")))
    assert len(first.ids("train")) + len(first.ids("test")) == len(rows)

    for variant in (arrow_table, pandas_like, polars_like, anndata_like, columnar):
        other = splitproof.split(variant, **kwargs)
        assert other.certificate["assignment"]["digest"] == first.certificate["assignment"]["digest"]

    verified = splitproof.verify(first.certificate, data=arrow_table, folds=first.fold_of_id)
    assert verified.ok
    assert verified.status == "satisfied"

    split_path = tmp_path / "split.csv"
    cert_path = tmp_path / "cert.json"
    report_path = tmp_path / "report.md"
    first.save(split_path, cert_path, report_path=report_path)
    assert split_path.exists() and cert_path.exists() and report_path.exists()
    assert "# splitproof report" in report_path.read_text(encoding="utf-8")
    assert "Constraint status: proven." in first.summary()


def test_audit_in_memory_with_folds_sequence_and_mapping():
    rows = make_rows(families=10, members=4, seed=202)
    policy = Policy.from_dict(
        {
            "splitproof": 1,
            "dataset": {
                "id": "accession",
                "similarity": {"sequence": {"column": "sequence", "kind": "protein"}},
                "groups": ["donor_id"],
                "label": "activity",
            },
            "constraints": [
                {"kind": "similarity", "key": "sequence", "metric": "kmer_jaccard", "threshold": 0.3},
                {"kind": "disjoint", "key": "donor_id"},
            ],
        }
    )
    folds_seq = ["train" if i % 2 == 0 else "test" for i in range(len(rows))]
    folds_map = {row["accession"]: fold for row, fold in zip(rows, folds_seq, strict=True)}

    from_seq = splitproof.audit(policy, data=rows, folds=folds_seq)
    from_map = splitproof.audit(policy, data=rows, folds=folds_map)
    assert not from_seq.ok
    assert from_seq.certificate["status"] == "violated"
    assert from_seq.certificate["assignment"]["digest"] == from_map.certificate["assignment"]["digest"]


def test_splitproof_cv_kfold_and_holdout():
    rows = make_rows(families=15, members=3, seed=203)
    kfold_policy = {
        "splitproof": 1,
        "dataset": {
            "id": "accession",
            "similarity": {"sequence": {"column": "sequence", "kind": "protein"}},
            "label": "activity",
        },
        "scheme": {"kind": "kfold", "folds": 5},
        "constraints": [
            {"kind": "similarity", "key": "sequence", "metric": "kmer_jaccard", "threshold": 0.3}
        ],
    }
    cv = splitproof.SplitproofCV(kfold_policy)
    assert cv.get_n_splits() == 5
    splits = list(cv.split(rows))
    assert len(splits) == 5
    seen_test: set[int] = set()
    for train_idx, test_idx in splits:
        assert set(train_idx).isdisjoint(set(test_idx))
        assert len(train_idx) + len(test_idx) == len(rows)
        seen_test.update(int(i) for i in test_idx)
    assert seen_test == set(range(len(rows)))
    assert cv.outcome_ is not None and cv.outcome_.ok

    holdout_policy = {**kfold_policy, "scheme": {"kind": "holdout", "fractions": {"train": 0.8, "test": 0.2}}}
    holdout_cv = splitproof.SplitproofCV(holdout_policy)
    assert holdout_cv.get_n_splits() == 1
    holdout_splits = list(holdout_cv.split(rows))
    assert len(holdout_splits) == 1
    train_idx, test_idx = holdout_splits[0]
    assert set(train_idx).isdisjoint(set(test_idx))
    assert len(train_idx) + len(test_idx) == len(rows)


def test_in_memory_rejects_ragged_columnar_and_duplicate_columns():
    with pytest.raises(DataError):
        splitproof.from_table({"id": ["a", "b"], "x": ["1"]}, "id")
    dup = _PandasLike([{"id": "a", "x": "1"}], columns=["id", "x", "x"])
    with pytest.raises(DataError):
        splitproof.from_table(dup, "id")
