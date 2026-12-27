from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from benchmarks.discovery import compare, evaluate_pairs, reference
from benchmarks.predict import accuracy
from splitproof import Policy, make_split, verify
from splitproof.errors import BackendUnavailable
from splitproof.sim import PairCollector, resolve

REPORTS = Path(__file__).resolve().parents[1] / "docs" / "benchmarks"


def test_oracle_scores_boundary_false_positives_and_crossings():
    truth = reference([{1}, {1, 2}, {3}, {4}, {5}, {6}])
    assert list(truth) == [(0, 1, 0.5)]
    collector = PairCollector("fixture", 0.5)
    collector.add(2, 3, 0.6)
    found = collector.finish()
    row = evaluate_pairs(truth, found, 0.5, [0, 1, 2, 2, 3, 4])
    assert row == {"reference": 1, "missed": 1, "extra": 1, "precision": 0, "recall": 0, "crossing": 1}
    with pytest.raises(ValueError, match="across folds"):
        evaluate_pairs(truth, found, 0.5, [0, 0, 1, 2, 3, 4])


def test_discovery_comparison_cannot_trade_off_a_missed_pair():
    old = json.loads((REPORTS / "esol.json").read_text())
    new = deepcopy(old)
    assert compare(new, old) == 3
    old["cases"]["0.5"]["sparse"]["extra"] += 1
    assert compare(new, old) == 0
    new["cases"]["0.8"]["sparse"]["missed"] += 1
    assert compare(new, old) == 1
    new["sha256"] = "changed"
    with pytest.raises(ValueError):
        compare(new, old)


def test_sparse_pairs_and_nearest_against_unfolded_feature_ids():
    pytest.importorskip("rdkit")
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator

    values = ["CCOC", "CCO", "CCN", "CCC", "CCCO", "CCO", None, "invalid"]
    backend = resolve("tanimoto", "molecule", len(values), requested="sparse_tanimoto")
    with pytest.raises(BackendUnavailable):
        resolve("tanimoto", "molecule", len(values), requested="sparse_tanimoto", settings={"bits": 512})
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2)
    features = [set(gen.GetSparseCountFingerprint(Chem.MolFromSmiles(v)).GetNonzeroElements()) for v in values[:6]]

    def similarity(i, j):
        return len(features[i] & features[j]) / len(features[i] | features[j])

    for t in (0.1, 0.5, 1.0):
        result = backend.pairs_above(values, "molecule", t)
        assert result.missing == [6, 7] and result.unparsable == [7]
        assert list(result.pairs) == [(i, j, similarity(i, j)) for i in range(6)
                                      for j in range(i + 1, 6) if similarity(i, j) >= t]
    neighbours = backend.nearest(values, "molecule", range(8), range(8))
    assert neighbours[6] is neighbours[7] is None
    for i in range(6):
        best = min((j for j in range(6) if j != i), key=lambda j, i=i: (-similarity(i, j), j))
        assert (neighbours[i].index, neighbours[i].similarity) == (best, similarity(i, best))


def test_sparse_split_certificate_replays_and_records_representation():
    pytest.importorskip("rdkit")
    policy = Policy.from_dict({
        "splitproof": 1,
        "dataset": {"id": "id", "similarity": {"mol": {"column": "structure", "kind": "molecule"}}},
        "scheme": {"kind": "kfold", "folds": 2},
        "constraints": [{"kind": "similarity", "key": "mol", "metric": "tanimoto", "threshold": 0.8,
                         "backend": "sparse_tanimoto", "params": {"radius": 3}}],
    })
    data = {"id": list("abcd"), "structure": ["CCO", "OCC", "CCN", "NCC"]}
    out = make_split(policy, data=data)
    item, = out.certificate["units"]["similarity"].values()
    assert item["params"] == {"radius": 3, "representation": "sparse Morgan bits"}
    assert out.fold_of_id["a"] == out.fold_of_id["b"] != out.fold_of_id["c"]
    assert verify(out.certificate, data=data, folds=out.fold_of_id).ok


def test_downstream_predictions_are_out_of_fold():
    pytest.importorskip("sklearn")
    from sklearn.neighbors import KNeighborsClassifier

    x = np.arange(10).reshape(-1, 1)
    y = np.arange(10)
    model = KNeighborsClassifier(n_neighbors=1)
    assert accuracy(model, x, y, list(range(5)) * 2) == 0
    assert not hasattr(model, "classes_")
    with pytest.raises(ValueError):
        accuracy(model, x, y, [0] * 10)


def test_prediction_comparison_uses_absolute_error_and_selection():
    from benchmarks.predict import compare as compare_activity

    old = {"schema": "v", "sha256": "x", "sklearn": "v", "train": 10, "test": 5, "subjects": 2,
           "test_correct": {"one": 3, "two": 4},
           "methods": {"splitproof": {"leaks": 0, "correct": {"one": 7, "two": 9}, "selected": "two"}}}
    trial = deepcopy(old)
    assert compare_activity(trial, old) == 3
    row = trial["methods"]["splitproof"]
    row["correct"]["two"] = 8
    assert compare_activity(trial, old) == 0
    row["selected"] = "one"
    assert compare_activity(trial, old) == 1
    row["leaks"] = 1
    with pytest.raises(ValueError):
        compare_activity(trial, old)


def test_readme_leads_with_the_current_benchmark():
    from benchmarks.headline import ROOT, headline, read
    from splitproof import __version__

    text = (ROOT / "README.md").read_text()
    assert text.split("\n## ", 1)[1].startswith(headline()[3:] + "\n## Quickstart")
    for name in ("fresh", "holdout", "dev", "har", "esol", "freesolv", "activity"):
        assert read(name)["version"] == __version__


def test_published_group_scores_match_the_allocator():
    from benchmarks.headline import read
    from benchmarks.run import cases, identity, score, splitproof

    for name in ("dev", "fresh", "holdout"):
        rows = read(name)["cases"]
        for case in cases(name):
            row = rows[case.name]
            assert identity(case) == row["id"]
            assert list(score(case, splitproof(case))) == row["scores"]["splitproof"]


def test_benchmark_tables_match_the_published_reports():
    from benchmarks.headline import ROOT, benchmark_tables

    methods = (ROOT / "benchmarks" / "README.md").read_text()
    assert methods == benchmark_tables(methods)
