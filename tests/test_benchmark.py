from __future__ import annotations

from copy import deepcopy

import pytest

from benchmarks.run import Case, cases, compare, identity, optimum, score, splitproof
from splitproof import verify


def test_independent_score_checks_all_rows_folds_and_groups():
    case = Case("contrast", 1, 2, (0, 0, 1, 1), (0, 0, 1, 1))
    assert score(case, [0, 0, 1, 1]) == (0, 0, 0.5)
    assert score(case, [0, 1, 0, 1]) == (2, 0, 0)
    assert score(case, [0, 0, 0, 1]) == (1, 0.25, 0.25)
    for invalid in ([0, 0, 1], [1, 1, 1, 1], [0, -1, 1, 1]):
        with pytest.raises(ValueError):
            score(case, invalid)
    skew = Case("uneven", 1, 2, (0, 0, 0, 1), case.labels)
    assert optimum(skew) == 0.25


def test_cases_are_reproducible_and_tracks_are_disjoint():
    dev = list(cases("dev"))
    assert dev == list(cases("dev"))
    assert {c.seed for c in dev}.isdisjoint(c.seed for c in cases("holdout"))
    har = next(cases("har"))
    assert (len(har.groups), len(set(har.groups)), len(set(har.labels))) == (10299, 30, 6)
    assert identity(har) != identity(dev[0])


def test_comparison_refuses_changed_inputs_and_any_regression():
    old = {"schema": "v", "suite": "dev", "cases": {"example": {"id": "hash", "scores": {"splitproof": [0, 0.1, 0.2]}}}}
    trial = deepcopy(old)
    assert compare(trial, old) == ([], [])
    for bad in ([1, 0, 0], [0, 0.2, 0], [0, 0, 0.3], {"error": "failed"}):
        trial["cases"]["example"]["scores"]["splitproof"] = bad
        assert compare(trial, old) == ([], ["example"])
    trial["cases"]["example"]["scores"]["splitproof"] = [0, 0.1, 0.1]
    assert compare(trial, old) == (["example"], [])
    trial["cases"]["example"]["id"] = "other"
    with pytest.raises(ValueError, match="changed"):
        compare(trial, old)


def test_allocator_matches_independent_group_contract():
    for case in list(cases("dev"))[::7]:
        result = splitproof(case)
        assert score(case, result)[0] == 0
        assert splitproof(case) == result


def test_published_example_replays():
    from pathlib import Path

    import scipy
    from splitproof import cert

    root = Path(__file__).resolve().parents[1] / "examples"
    source = cert.read(root / "proteins.cert.json")
    inputs = {"split_path": root / "proteins.split.csv", "data_path": root / "proteins.csv"}
    result = verify(source, **inputs)
    backend = source["units"]["similarity"]["sequence:kmer_jaccard@0.4"]
    installed = f"scipy-{scipy.__version__}"
    if backend["backend_version"] != installed:
        failures = [check for check in result.checks if not check["ok"]]
        assert len(failures) == 1 and not result.ok, failures
        assert failures[0]["difference"].startswith("units.similarity.sequence:kmer_jaccard@0.4.backend_version:")
        backend["backend_version"] = installed
        result = verify(source, **inputs)
    assert result.ok, [check for check in result.checks if not check["ok"]]


def test_mixed_size_exchange_preserves_sizes_and_pinned_rows():
    from splitproof.assign import _balance_bundles
    from splitproof.units import Unit

    units = []
    placement, fold_of = {}, {20: "a", 21: "b"}
    start = 0
    for pos, size in enumerate([5, 5, 3, 3, 2, 2]):
        name = "a" if pos < 2 else "b"
        members = list(range(start, start + size))
        units.append(Unit(pos, members, label_counts={name: size}))
        placement[pos] = name
        fold_of.update(dict.fromkeys(members, name))
        start += size
    labels = {"a": {"a": 10, "p": 1}, "b": {"b": 10, "p": 1}}
    counts = {"a": 11, "b": 11}
    _balance_bundles(["a", "b"], units, placement, fold_of, counts, {"a": 3, "b": 5}, labels)
    assert counts == {"a": 11, "b": 11}
    assert [fold_of[20], fold_of[21]] == ["a", "b"]
    assert labels["a"] == labels["b"] == {"a": 5, "b": 5, "p": 1}
    for unit in units:
        assert {fold_of[i] for i in unit.members} == {placement[unit.key]}
