from __future__ import annotations

import hashlib

import pytest

from splitproof import assign
from splitproof.dataset import Dataset
from splitproof.errors import DataError, GiantUnit, InfeasibleSplit
from splitproof.policy import MAX_FOLDS, Policy
from splitproof.units import Unit, UnitGraph


def _policy(scheme: dict[str, object], seed: int = 7) -> Policy:
    return Policy.from_dict({
        "dataset": {"id": "id", "groups": ["g"]},
        "scheme": scheme,
        "constraints": [{"kind": "disjoint", "key": "g"}],
        "seed": seed,
    })


def test_fold_stat_and_assignment_to_dict() -> None:
    stat = assign.FoldStat(name="train", target=3, count=4, units=2, label_counts={"b": 2, "a": 3})
    assert stat.to_dict() == {
        "name": "train",
        "target": 3,
        "count": 4,
        "units": 2,
        "drift": 0.333333,
        "labels": {"a": 3, "b": 2},
    }
    zero_target = assign.FoldStat(name="empty", target=0, count=0, units=0)
    assert zero_target.to_dict()["drift"] is None

    data = Dataset(ids=["e0", "e1", "e2"], columns={"id": ["e0", "e1", "e2"]})
    assignment = assign.Assignment(fold_of={0: "train", 2: "test"}, folds=["train", "test"], stats=[stat], dropped=[1])
    assert assignment.fold_members() == {"train": [0], "test": [2]}
    assert assignment.to_rows(data) == [("e0", "train"), ("e1", assign.DROPPED), ("e2", "test")]
    payload = assignment.to_dict()
    assert payload == {"folds": ["train", "test"], "stats": [stat.to_dict()], "dropped": 1}
    assignment.folds.append("mut")
    assert payload["folds"] == ["train", "test"]


def test_tiebreak_and_targets_all_schemes() -> None:
    u = Unit(0, [0, 1], signature="sig-a")
    expected = hashlib.sha256(b"7:sig-a").hexdigest()
    assert assign._tiebreak(7, u) == expected
    assert assign._tiebreak(8, u) != expected

    kf = _policy({"kind": "kfold", "folds": 3})
    assert assign._targets(kf, 10, ["fold0", "fold1", "fold2"]) == {"fold0": 4, "fold1": 3, "fold2": 3}

    ho = _policy({"kind": "holdout", "fractions": {"train": 0.7, "test": 0.3}})
    assert assign._targets(ho, 10, ["train", "test"]) == {"train": 7, "test": 3}

    bp = Policy.from_dict({
        "dataset": {"id": "id", "groups": ["a", "b"]},
        "scheme": {
            "kind": "bipartite",
            "axes": {
                "a": {"keys": ["a"], "test_fraction": 0.2},
                "b": {"keys": ["b"], "test_fraction": 0.5},
            },
        },
        "constraints": [{"kind": "disjoint", "key": "a"}, {"kind": "disjoint", "key": "b"}],
    })
    assert assign._targets(bp, 100, [*bp.scheme.fold_names, "extra"]) == {
        "train": 40,
        "cold_a": 10,
        "cold_b": 40,
        "double_cold": 10,
        "extra": 0,
    }


def test_check_bipartite_folds_generated_raises_infeasible() -> None:
    bp = Policy.from_dict({
        "dataset": {"id": "id", "groups": ["a", "b"]},
        "scheme": {"kind": "bipartite", "axes": {"a": {"keys": ["a"]}, "b": {"keys": ["b"]}}},
        "constraints": [{"kind": "disjoint", "key": "a"}, {"kind": "disjoint", "key": "b"}],
    })
    with pytest.raises(InfeasibleSplit) as exc:
        assign.check_bipartite_folds(bp, ["train", "cold_a"], generated=True)
    assert exc.value.details == {
        "folds": ["cold_a", "train"],
        "unknown": [],
        "axes_without_holdout": ["b"],
    }
    assert exc.value.remedy == f"Use only {bp.scheme.fold_names}. A double_cold row counts towards both axes."
    with pytest.raises(DataError) as dexc:
        assign.check_bipartite_folds(bp, ["train", "bad"], generated=False)
    assert dexc.value.details == {
        "folds": ["bad", "train"],
        "unknown": ["bad"],
        "axes_without_holdout": ["a", "b"],
    }


def test_assign_giant_unit_and_infeasible_pinned_details() -> None:
    policy = _policy({"kind": "holdout", "fractions": {"train": 0.5, "test": 0.5}})
    big = Unit(0, list(range(15)), signature="big")
    small = Unit(1, [15, 16, 17], signature="small")
    graph = UnitGraph(units=[big, small], dropped=[], merge_counts={}, similarity={}, stratify="none")
    with pytest.raises(GiantUnit) as exc:
        assign.assign(policy, graph, tolerance=0.1)
    assert exc.value.message == "the largest connected unit holds 15 of 18 entities (83.3%), which does not fit in any fold"
    assert exc.value.remedy == (
        "Your data is one homology blob at this threshold. Raise the similarity threshold, "
        "opt in to dropping bridge entities with --max-drop (e.g. --max-drop 0.05), "
        "use scheme.kind: leave-unit-out, or accept a larger tolerance with --tolerance. "
        "A balanced split at this threshold does not exist without dropping bridges."
    )
    assert exc.value.details["largest_unit"] == 15
    assert exc.value.details["largest_unit_fraction"] == 0.833333
    assert exc.value.details["entities"] == 18
    assert exc.value.details["tolerance"] == 0.1
    assert exc.value.details["fold_targets"] == {"test": 9, "train": 9}
    assert exc.value.details["example_members"] == list(range(10))

    with pytest.raises(GiantUnit):
        assign.assign(
            policy,
            UnitGraph(
                units=[Unit(0, list(range(12)), signature="big"), *[Unit(i, [11 + i], signature=f"s{i}") for i in range(1, 9)]],
                dropped=[],
                merge_counts={},
                similarity={},
                stratify="none",
            ),
        )

    fit_at_default = UnitGraph(
        units=[Unit(0, list(range(11)), signature="big"), *[Unit(i, [10 + i], signature=f"s{i}") for i in range(1, 10)]],
        dropped=[],
        merge_counts={},
        similarity={},
        stratify="none",
    )
    default_assignment = assign.assign(policy, fit_at_default)
    assert default_assignment.stats == []

    skew = _policy({"kind": "holdout", "fractions": {"train": 0.8, "test": 0.2}})
    two_labeled = UnitGraph(
        units=[
            Unit(0, [0, 1], label_counts={"a": 2}, signature="u0"),
            Unit(1, [2, 3], label_counts={"b": 2}, signature="u1"),
        ],
        dropped=[],
        merge_counts={},
        similarity={},
        stratify="categorical",
    )
    filled = assign.assign(skew, two_labeled, tolerance=1.0)
    assert sorted(filled.fold_members().values()) == [[0, 1], [2, 3]]

    three_fold = _policy({"kind": "kfold", "folds": 3})
    with pytest.raises(InfeasibleSplit) as exc_three:
        assign.assign(three_fold, two_labeled, tolerance=5.0)
    assert exc_three.value.details["empty_folds"] == ["fold2"]
    assert exc_three.value.details["units"] == 2
    assert exc_three.value.details["movable_units"] == 2

    pinned_only = UnitGraph(units=[Unit(0, [0, 1], pinned="test", signature="p")], dropped=[], merge_counts={}, similarity={}, stratify="none")
    with pytest.raises(InfeasibleSplit) as exc:
        assign.assign(policy, pinned_only)
    assert exc.value.message == "fold(s) ['train'] came out empty, and no unit could be moved to fill them"
    assert exc.value.remedy == (
        "There are 1 independent units for 2 folds, and "
        "the units that could move are pinned by a temporal constraint. Lower the "
        "similarity threshold, reduce the number of folds, or use "
        "scheme.kind: leave-unit-out."
    )
    assert exc.value.details == {
        "empty_folds": ["train"],
        "units": 1,
        "movable_units": 0,
        "folds": ["test", "train"],
    }


def test_fill_empty_folds_and_relocate() -> None:
    units = [
        Unit(0, [0, 1, 2], label_counts={"a": 3}, signature="u0"),
        Unit(1, [3], label_counts={"b": 1}, signature="u1"),
    ]
    placement = {0: "train", 1: "train"}
    fold_of = {0: "train", 1: "train", 2: "train", 3: "train"}
    counts = {"train": 4, "test": 0}
    unit_counts = {"train": 2, "test": 0}
    label_counts = {"train": {"a": 3, "b": 1}, "test": {}}
    assign._fill_empty_folds(["train", "test"], units, placement, fold_of, counts, unit_counts, label_counts)
    assert counts == {"train": 3, "test": 1}
    assert unit_counts == {"train": 1, "test": 1}
    assert placement == {0: "train", 1: "test"}
    assert fold_of[3] == "test"
    assert label_counts == {"train": {"a": 3, "b": 0}, "test": {"b": 1}}

    counts["valid"] = 0
    unit_counts["valid"] = 0
    label_counts["valid"] = {}
    assign._fill_empty_folds(["train", "test", "valid"], units, placement, fold_of, counts, unit_counts, label_counts)
    assert counts == {"train": 3, "test": 1, "valid": 0}
    assert fold_of[3] == "test"

    one_unit = [
        Unit(0, [0, 1], signature="u0"),
        Unit(1, [2], signature="u1"),
        Unit(2, [3], signature="u2"),
    ]
    p3 = {0: "train", 1: "train", 2: "test"}
    f3 = {0: "train", 1: "train", 2: "train", 3: "test"}
    c3 = {"train": 3, "test": 1, "valid": 0}
    uc3 = {"train": 2, "test": 1, "valid": 0}
    lc3: dict[str, dict[str, int]] = {"train": {}, "test": {}, "valid": {}}
    assign._fill_empty_folds(["test", "valid"], one_unit, p3, f3, c3, uc3, lc3)
    assert c3 == {"train": 2, "test": 1, "valid": 1}


def test_bundles_and_costs() -> None:
    assert assign._bundles({}) == [(0, ())]
    assert assign._bundles({2: [0], 5: [1, 2]}) == [
        (0, ()),
        (2, (2,)),
        (5, (5,)),
        (7, (2, 5)),
        (10, (5, 5)),
    ]
    assert assign._size_cost({"a": 1, "b": 4}, {"a": 0, "b": 3}) == 1.111111111
    assert assign._label_cost({"a": {"x": 1}, "b": {"x": 1}}, {"a": 0, "b": 3}, {"x": 0.1}) == 1.133333333


def test_leave_unit_out_cap_and_ordering() -> None:
    single = UnitGraph(units=[Unit(0, [0], signature="only")], dropped=[], merge_counts={}, similarity={}, stratify="none")
    with pytest.raises(InfeasibleSplit) as exc_one:
        assign._leave_unit_out(single)
    assert exc_one.value.message == "leave-unit-out needs at least two independent units"
    assert exc_one.value.details == {"units": 1}

    at_cap = UnitGraph(
        units=[Unit(i, [i], signature=f"s{i}") for i in range(MAX_FOLDS)],
        dropped=[],
        merge_counts={},
        similarity={},
        stratify="none",
    )
    assert len(assign._leave_unit_out(at_cap).folds) == MAX_FOLDS

    too_many = UnitGraph(
        units=[Unit(i, [i], signature=f"s{i}") for i in range(MAX_FOLDS + 1)],
        dropped=[],
        merge_counts={},
        similarity={},
        stratify="none",
    )
    with pytest.raises(InfeasibleSplit) as exc:
        assign._leave_unit_out(too_many)
    assert exc.value.message == f"leave-unit-out would make {MAX_FOLDS + 1} folds, above the {MAX_FOLDS} cap"
    assert exc.value.remedy == "Use scheme.kind: kfold with a modest fold count instead."
    assert exc.value.details == {"units": MAX_FOLDS + 1, "cap": MAX_FOLDS}

    graph = UnitGraph(
        units=[Unit(0, [0], signature="b", label_counts={"x": 1}), Unit(1, [1, 2], signature="a", label_counts={"y": 2})],
        dropped=[3],
        merge_counts={},
        similarity={},
        stratify="categorical",
    )
    res = assign._leave_unit_out(graph)
    assert res.folds == ["unit0", "unit1"]
    assert res.dropped == [3]
    assert res.stats[0].to_dict() == {
        "name": "unit0",
        "target": 2,
        "count": 2,
        "units": 1,
        "drift": 0.0,
        "labels": {"y": 2},
    }


def test_improve_sizes_and_labels_strictly_improve() -> None:
    units = [
        Unit(0, [0, 1, 2], label_counts={"a": 3}, signature="u0"),
        Unit(1, [3, 4], label_counts={"b": 2}, signature="u1"),
        Unit(2, [5], label_counts={"b": 1}, signature="u2"),
        Unit(3, [6], label_counts={"a": 1}, signature="u3"),
        Unit(4, [7], label_counts={"a": 1}, signature="u4"),
    ]
    placement = {0: "a", 1: "a", 2: "a", 3: "b", 4: "b"}
    fold_of = {m: placement[p] for p, u in enumerate(units) for m in u.members}
    counts = {"a": 6, "b": 2}
    unit_counts = {"a": 3, "b": 2}
    labels = {"a": {"a": 3, "b": 3}, "b": {"a": 2}}
    targets = {"a": 4, "b": 4}
    shares = assign._label_shares(units)
    before = assign._size_cost(counts, targets)
    assign._improve_sizes(["a", "b"], units, placement, fold_of, counts, unit_counts, labels, targets)
    assert assign._size_cost(counts, targets) < before
    assert counts == {"a": 4, "b": 4}

    before_label = assign._label_cost(labels, targets, shares)
    assign._improve_labels(["a", "b"], units, placement, fold_of, counts, unit_counts, labels, targets, shares)
    assert assign._label_cost(labels, targets, shares) <= before_label
    assert counts == {"a": 4, "b": 4}

    rep_units = [Unit(i, [i], signature=f"r{i}") for i in range(6)]
    rep_placement = {0: "a", 1: "a", 2: "a", 3: "a", 4: "a", 5: "b"}
    rep_fold_of = {i: rep_placement[i] for i in range(6)}
    rep_counts = {"a": 5, "b": 1}
    rep_unit_counts = {"a": 5, "b": 1}
    rep_labels: dict[str, dict[str, int]] = {"a": {}, "b": {}}
    assign._improve_sizes(["a", "b"], rep_units, rep_placement, rep_fold_of, rep_counts, rep_unit_counts, rep_labels, {"a": 3, "b": 3})
    assert rep_counts == {"a": 3, "b": 3}

    solo_units = [Unit(0, list(range(10)), signature="s0"), Unit(1, [10], signature="s1"), Unit(2, [11], signature="s2")]
    solo_placement = {0: "a", 1: "b", 2: "b"}
    solo_fold_of = {m: solo_placement[p] for p, u in enumerate(solo_units) for m in u.members}
    solo_counts = {"a": 10, "b": 2}
    solo_unit_counts = {"a": 1, "b": 2}
    solo_labels: dict[str, dict[str, int]] = {"a": {}, "b": {}}
    assign._improve_sizes(["a", "b"], solo_units, solo_placement, solo_fold_of, solo_counts, solo_unit_counts, solo_labels, {"a": 2, "b": 10})
    assert solo_counts == {"a": 2, "b": 10}
    assert solo_unit_counts == {"a": 2, "b": 1}


def test_assign_bipartite_with_max_drop_and_from_column_allow_dropped() -> None:
    import random
    from splitproof import api

    alpha_a = "ACDEFGHIKLMN"
    alpha_b = "PQRSTVWYACDE"
    rng = random.Random(101)
    cluster_a = "".join(rng.choice(alpha_a) for _ in range(60))
    cluster_b = "".join(rng.choice(alpha_b) for _ in range(60))
    rows: list[dict[str, str]] = []
    for i in range(6):
        seq = list(cluster_a)
        seq[i] = alpha_a[(i + 1) % len(alpha_a)]
        rows.append({"id": f"A{i}", "a": "".join(seq), "b": f"b{i}"})
    for i in range(6):
        seq = list(cluster_b)
        seq[i] = alpha_b[(i + 1) % len(alpha_b)]
        rows.append({"id": f"B{i}", "a": "".join(seq), "b": f"b{i + 6}"})
    rows.insert(0, {"id": "BRIDGE", "a": cluster_a[:30] + cluster_b[30:], "b": "b_bridge"})

    policy = Policy.from_dict({
        "dataset": {
            "id": "id",
            "groups": ["b"],
            "similarity": {"a": {"column": "a", "kind": "protein"}},
        },
        "scheme": {
            "kind": "bipartite",
            "axes": {
                "a": {"keys": ["a"], "test_fraction": 0.5},
                "b": {"keys": ["b"], "test_fraction": 0.5},
            },
        },
        "constraints": [
            {"kind": "similarity", "key": "a", "metric": "kmer_jaccard", "threshold": 0.25},
            {"kind": "disjoint", "key": "b"},
        ],
        "max_drop": 1,
        "seed": 7,
    })
    outcome = api.make_split(policy, data=rows)
    assert outcome.ok
    assert outcome.dropped_ids == ["BRIDGE"]
    assert outcome.assignment.fold_of[0] == assign.DROPPED
    assert outcome.assignment.stats[0].count >= 1
    assert set(outcome.assignment.folds) == {"train", "cold_a", "cold_b", "double_cold"}
    assert sum(s.count for s in outcome.assignment.stats) == len(rows) - 1

    b_rows = [dict(row) for row in rows]
    for i, row in enumerate(b_rows):
        if row["id"] == "BRIDGE":
            continue
        seq = list(cluster_a if i <= 6 else cluster_b)
        seq[i % 8] = (alpha_a if i <= 6 else alpha_b)[(i + 1) % 10]
        row["b"] = "".join(seq)
    b_rows.append({"id": "BRIDGE_B", "a": "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY", "b": cluster_a[:30] + cluster_b[30:]})
    dual_policy = Policy.from_dict({
        "dataset": {
            "id": "id",
            "similarity": {
                "a": {"column": "a", "kind": "protein"},
                "b": {"column": "b", "kind": "protein"},
            },
        },
        "scheme": {
            "kind": "bipartite",
            "axes": {
                "a": {"keys": ["a"], "test_fraction": 0.5},
                "b": {"keys": ["b"], "test_fraction": 0.5},
            },
        },
        "constraints": [
            {"kind": "similarity", "key": "a", "metric": "kmer_jaccard", "threshold": 0.25},
            {"kind": "similarity", "key": "b", "metric": "kmer_jaccard", "threshold": 0.25},
        ],
        "max_drop": 1,
        "seed": 7,
    })
    with pytest.raises(GiantUnit):
        api.make_split(dual_policy, data=b_rows)

    with pytest.raises(GiantUnit):
        api.make_split(Policy.from_dict({**policy.to_dict(), "max_drop": None}), data=rows)

    data = Dataset(ids=["x", "y", "z"], columns={"id": ["x", "y", "z"], "f": ["fold10", assign.DROPPED, "fold2"]})
    with pytest.raises(DataError) as dexc:
        assign.from_column(data, "f")
    assert "column 'f'" in dexc.value.message
    loaded = assign.from_column(data, "f", allow_dropped=True)
    assert loaded.folds == ["fold2", "fold10"]
    assert loaded.dropped == [1]
    assert [s.to_dict() for s in loaded.stats] == [
        {"name": "fold2", "target": 1, "count": 1, "units": 0, "drift": 0.0, "labels": {}},
        {"name": "fold10", "target": 1, "count": 1, "units": 0, "drift": 0.0, "labels": {}},
    ]
    assert assign.fold_order("fold2") < assign.fold_order("fold10")


def test_best_fold_tiebreak_rounding_and_zero_targets() -> None:
    unit = Unit(0, [0], label_counts={"a": 1}, signature="u")
    assert assign._best_fold(unit, ["b", "a"], {"a": 1, "b": 1}, {"a": 0, "b": 0}, {"a": {}, "b": {}}, {"a": 0.5}) == "a"
    assert assign._best_fold(unit, ["b", "a"], {"a": 0, "b": 0}, {"a": 0, "b": 0}, {"a": {}, "b": {}}, {}) == "a"
    assert assign._best_fold(unit, ["z", "a"], {"z": 1, "a": 1}, {"z": 0, "a": 0}, {"z": {}, "a": {}}, {}) == "a"
    assert assign._best_fold(unit, ["a", "b"], {"a": 0, "b": 3}, {"a": 0, "b": 0}, {"a": {}, "b": {}}, {}) == "b"
    assert assign._best_fold(unit, ["a", "b"], {"a": 3, "b": 3}, {"a": 0, "b": 0}, {"a": {"a": 2}, "b": {}}, {"a": 0.5}) == "b"
    assert assign._best_fold(
        Unit(0, [0], label_counts={"a": 1}, signature="u"),
        ["b", "a"],
        {"a": 10**5, "b": 10**5},
        {"a": 0, "b": 0},
        {"a": {}, "b": {}},
        {},
    ) == "a"
    assert assign._best_fold(
        Unit(0, [], label_counts={"a": 1}, signature="u"),
        ["b", "a"],
        {"a": 10**10, "b": 10**10},
        {"a": 0, "b": 0},
        {"a": {"a": 1}, "b": {}},
        {"a": 0.5},
    ) == "a"
    assert assign._best_fold(
        Unit(0, [0], label_counts={}, signature="u"),
        ["b", "a"],
        {"a": 0, "b": 10},
        {"a": 1, "b": 0},
        {"a": {}, "b": {}},
        {},
    ) == "b"


def test_check_audit_folds_reports_exact_messages_remedies_and_details() -> None:
    data = Dataset(ids=[f"e{i:02d}" for i in range(12)], columns={"id": [f"e{i:02d}" for i in range(12)]})

    with pytest.raises(DataError) as blank_exc:
        assign.check_audit_folds(data, {i: (assign.UNASSIGNED if i == 0 else "train") for i in range(12)}, "src")
    assert blank_exc.value.remedy == (
        "Every entity needs a fold, or the audit would grade only the rows that have "
        "one and report the rest as clean. Fill them in, or remove those rows."
    )

    with pytest.raises(DataError) as drop_exc:
        assign.check_audit_folds(data, dict.fromkeys(range(12), assign.DROPPED), "src")
    assert drop_exc.value.remedy == (
        "That name is internal to splitproof, which uses it for rows a policy drops. "
        "Rename the fold."
    )
    assert drop_exc.value.details == {"examples": [f"e{i:02d}" for i in range(10)]}

    with pytest.raises(DataError) as empty_exc:
        assign.check_audit_folds(data, {i: ("" if i == 0 else "train") for i in range(12)}, "src")
    assert empty_exc.value.message == "src contains an empty fold name"
    assert empty_exc.value.remedy == "Fold names must be non-empty."
    assert empty_exc.value.details == {"folds": ["", "train"]}

    with pytest.raises(DataError) as one_exc:
        assign.check_audit_folds(data, dict.fromkeys(range(12), "train"), "src")
    assert one_exc.value.remedy == (
        "A single fold has no pairs that cross it, so every constraint would pass "
        "without measuring anything. An audit needs at least two folds."
    )
    assert one_exc.value.details == {"folds": ["train"], "entities": 12}


def test_describe_handles_bipartite_matching_and_custom_folds() -> None:
    custom_data = Dataset(ids=["a", "b"], columns={"id": ["a", "b"]})
    custom_policy = _policy({"kind": "holdout", "fractions": {"train": 0.5, "test": 0.5}})
    custom_assign = assign.Assignment(fold_of={0: "x", 1: "y"}, folds=["x", "y"], stats=[])
    empty_graph = UnitGraph(units=[], dropped=[], merge_counts={}, similarity={}, stratify="none")
    stats = assign.describe(custom_policy, custom_data, custom_assign, empty_graph)
    assert [(s.name, s.target, s.count) for s in stats] == [("x", 1, 1), ("y", 1, 1)]

    bp = Policy.from_dict({
        "dataset": {"id": "id", "groups": ["a", "b"]},
        "scheme": {"kind": "bipartite", "axes": {"a": {"keys": ["a"], "test_fraction": 0.5}, "b": {"keys": ["b"], "test_fraction": 0.5}}},
        "constraints": [{"kind": "disjoint", "key": "a"}, {"kind": "disjoint", "key": "b"}],
    })
    bp_data = Dataset(ids=["0", "1", "2", "3"], columns={"id": ["0", "1", "2", "3"]})
    bp_assign = assign.Assignment(fold_of={0: "train", 1: "cold_a", 2: "cold_b", 3: "double_cold"}, folds=["train", "cold_a", "cold_b", "double_cold"], stats=[])
    bp_stats = assign.describe(bp, bp_data, bp_assign, empty_graph)
    assert [(s.name, s.target, s.count) for s in bp_stats] == [
        ("train", 1, 1),
        ("cold_a", 1, 1),
        ("cold_b", 1, 1),
        ("double_cold", 1, 1),
    ]
