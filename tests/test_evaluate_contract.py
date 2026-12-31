from __future__ import annotations

import datetime as dt
from types import SimpleNamespace

import pytest

from splitproof import evaluate
from splitproof.assign import DROPPED, Assignment
from splitproof.dataset import Dataset
from splitproof.errors import VacuousConstraint
from splitproof.policy import DisjointConstraint, Policy, TemporalConstraint
from splitproof.sim import EXACT, LOWER_BOUND, Neighbour, PairSet, SimilarityResult
from splitproof.units import UnitGraph, _constraint_id


def _similarity_policy(label: str | None = "label") -> Policy:
    dataset: dict[str, object] = {
        "id": "id",
        "similarity": {"seq": {"column": "seq", "kind": "protein"}},
    }
    if label is not None:
        dataset["label"] = label
    return Policy.from_dict({
        "dataset": dataset,
        "constraints": [{"kind": "similarity", "key": "seq", "metric": "kmer_jaccard", "threshold": 0.5}],
    })


def test_constraint_report_vacuous_and_to_dict() -> None:
    with pytest.raises(VacuousConstraint) as exc:
        evaluate.ConstraintReport(
            id="disjoint:g",
            kind="disjoint",
            description="desc",
            coverage=evaluate.Coverage(violations=0, exhaustive=True, bound=0, unbound=3),
        )
    assert exc.value.message == "constraint 'disjoint:g' bound no row in any fold, so a clean result would prove nothing"
    assert exc.value.remedy == (
        "Every row that carries a value for this key was dropped or left unassigned. "
        "Check the key's column, and whether on_span: drop removed the rows it guards."
    )
    assert exc.value.details == {"constraint": "disjoint:g", "unbound": 3}

    report = evaluate.ConstraintReport(
        id="disjoint:g",
        kind="disjoint",
        description="desc",
        coverage=evaluate.Coverage(violations=1, exhaustive=False, bound=0, unbound=0),
        measured={"b": 2, "a": 1},
        examples=[{"x": 1}],
        notes=["n"],
    )
    assert report.ok is False
    assert report.status == evaluate.VIOLATED
    payload = report.to_dict()
    assert list(payload["measured"]) == ["a", "b"]
    assert payload["notes"] == ["n"]
    payload["notes"].append("mutated")
    assert report.notes == ["n"]


def test_check_similarity_missing_unparsable_absent_and_lower_bound() -> None:
    policy = _similarity_policy()
    constraint = policy.similarity_constraints[0]
    cid = _constraint_id(constraint)
    data = Dataset(ids=["a", "b", "c"], columns={"seq": ["AAA", "BBB", "CCC"]})
    assignment = Assignment(fold_of={0: "train", 1: "test", 2: DROPPED}, folds=["train", "test"], stats=[])

    empty_graph = UnitGraph(units=[], dropped=[], merge_counts={}, similarity={}, stratify="none")
    with pytest.raises(VacuousConstraint) as empty_exc:
        evaluate._check_similarity(constraint, data, assignment, empty_graph)
    assert empty_exc.value.message == f"constraint '{cid}' bound no row in any fold because similarity was not computed"
    assert empty_exc.value.remedy == "Compute similarity before calling evaluate.check."
    assert empty_exc.value.details == {"constraint": cid, "unbound": 0}

    violated_none = UnitGraph(units=[], dropped=[], merge_counts={}, similarity={cid: SimilarityResult(
        pairs=PairSet.from_triples([(0, 1, 0.8333334)]),
        missing=[0, 1],
        unparsable=[0],
        backend="fake",
        backend_version="1",
        exactness=EXACT,
        metric="kmer_jaccard",
        threshold=0.5,
        params={},
        notes=["orig"],
    )}, stratify="none")
    rep_v = evaluate._check_similarity(constraint, data, assignment, violated_none)
    assert rep_v.status == evaluate.VIOLATED
    assert rep_v.measured["max_cross_fold_similarity"] == 0.833333
    assert rep_v.measured["values_unparsable"] == 1
    assert rep_v.measured["values_absent"] == 1
    assert rep_v.notes == ["orig"]

    unparsable_clean = UnitGraph(units=[], dropped=[], merge_counts={}, similarity={cid: SimilarityResult(
        pairs=PairSet.from_triples([]),
        missing=[0],
        unparsable=[0],
        backend="fake",
        backend_version="1",
        exactness=EXACT,
        metric="kmer_jaccard",
        threshold=0.5,
        params={},
        notes=[],
    )}, stratify="none")
    rep_u = evaluate._check_similarity(constraint, data, assignment, unparsable_clean)
    assert rep_u.status == evaluate.SATISFIED_UNPROVEN
    assert rep_u.coverage == evaluate.Coverage(violations=0, exhaustive=False, bound=1, unbound=0)
    assert rep_u.notes == [
        "1 values could not be parsed by this backend, so they were compared "
        "to nothing; the search was not exhaustive over the declared key and the result is "
        "evidence rather than proof"
    ]

    absent_clean = UnitGraph(units=[], dropped=[], merge_counts={}, similarity={cid: SimilarityResult(
        pairs=PairSet.from_triples([]),
        missing=[0],
        unparsable=[],
        backend="fake",
        backend_version="1",
        exactness=EXACT,
        metric="kmer_jaccard",
        threshold=0.5,
        params={},
        notes=[],
    )}, stratify="none")
    rep_a = evaluate._check_similarity(constraint, data, assignment, absent_clean)
    assert rep_a.notes == [
        "1 entities have no value for this key, so no pair involving them was "
        "compared; those rows sit in a fold unconstrained and the result is evidence "
        "rather than proof"
    ]

    lower_clean = UnitGraph(units=[], dropped=[], merge_counts={}, similarity={cid: SimilarityResult(
        pairs=PairSet.from_triples([]),
        missing=[],
        unparsable=[],
        backend="minhash",
        backend_version="1",
        exactness=LOWER_BOUND,
        metric="kmer_jaccard",
        threshold=0.5,
        params={},
        notes=[],
    )}, stratify="none")
    rep_l = evaluate._check_similarity(constraint, data, assignment, lower_clean)
    assert rep_l.status == evaluate.SATISFIED_UNPROVEN
    assert rep_l.measured["exactness"] == LOWER_BOUND
    assert rep_l.measured["backend"] == "minhash"
    assert rep_l.notes == [
        "no crossing pair was found, but this backend does not guarantee it found every pair, "
        "so the result is evidence rather than proof"
    ]

    exact_clean = UnitGraph(units=[], dropped=[], merge_counts={}, similarity={cid: SimilarityResult(
        pairs=PairSet.from_triples([]),
        missing=[],
        unparsable=[],
        backend="exact_jaccard",
        backend_version="1",
        exactness=EXACT,
        metric="kmer_jaccard",
        threshold=0.5,
        params={},
        notes=[],
    )}, stratify="none")
    rep_e = evaluate._check_similarity(constraint, data, assignment, exact_clean)
    assert rep_e.status == evaluate.SATISFIED
    assert rep_e.notes == []


def test_crossing_returns_empty_on_no_pairs_or_within_fold_only() -> None:
    data = Dataset(ids=["a", "b", "c"], columns={"id": ["a", "b", "c"]})
    assignment = Assignment(fold_of={0: "train", 1: "train", 2: DROPPED}, folds=["train", "test"], stats=[])
    assert evaluate._crossing(None, data, assignment) == (0, None, [], {})
    same_fold = SimpleNamespace(pairs=PairSet.from_triples([(0, 1, 0.9), (0, 2, 0.8)]))
    assert evaluate._crossing(same_fold, data, assignment) == (0, None, [], {})


def test_crossing_caps_examples_at_max_examples_picking_highest_similarities() -> None:
    n = 30
    ids = [f"e{i:02d}" for i in range(n)]
    data = Dataset(ids=ids, columns={"id": ids})
    assignment = Assignment(
        fold_of={i: ("train" if i % 2 == 0 else "test") for i in range(n)},
        folds=["train", "test"],
        stats=[],
    )
    triples = [(i, i + 1, 0.5 + 0.01 * i) for i in range(n - 1)]
    result = SimpleNamespace(pairs=PairSet.from_triples(triples))
    count, worst, examples, by_pair = evaluate._crossing(result, data, assignment)
    assert count == n - 1
    assert worst == pytest.approx(0.5 + 0.01 * (n - 2))
    assert len(examples) == evaluate.MAX_EXAMPLES
    assert examples[0][2] == worst
    assert examples == sorted(examples, key=lambda item: (-item[2], ids[item[0]], ids[item[1]]))
    assert by_pair == {"test|train": n - 1}

    exact_triples = [(i, i + 1, 0.5 + 0.01 * i) for i in range(evaluate.MAX_EXAMPLES)]
    exact_count, exact_worst, exact_examples, exact_by_pair = evaluate._crossing(
        SimpleNamespace(pairs=PairSet.from_triples(exact_triples)), data, assignment
    )
    assert exact_count == evaluate.MAX_EXAMPLES
    assert len(exact_examples) == evaluate.MAX_EXAMPLES
    assert exact_worst == pytest.approx(0.5 + 0.01 * (evaluate.MAX_EXAMPLES - 1))
    assert exact_by_pair == {"test|train": evaluate.MAX_EXAMPLES}


def test_project_bipartite_handles_passthrough_and_dropped() -> None:
    non_bp = _similarity_policy()
    assignment = Assignment(fold_of={0: "train", 1: "test"}, folds=["train", "test"], stats=[])
    assert evaluate._project_bipartite(non_bp, assignment, "seq") is assignment

    bp = Policy.from_dict({
        "dataset": {"id": "id", "groups": ["a", "b"]},
        "scheme": {"kind": "bipartite", "axes": {"a": {"keys": ["a"]}, "b": {"keys": ["b"]}}},
        "constraints": [{"kind": "disjoint", "key": "a"}, {"kind": "disjoint", "key": "b"}],
    })
    bp_assign = Assignment(
        fold_of={0: "train", 1: "cold_a", 2: "cold_b", 3: "double_cold", 4: DROPPED},
        folds=["train", "cold_a", "cold_b", "double_cold"],
        stats=[],
        dropped=[4],
    )
    assert evaluate._project_bipartite(bp, bp_assign, "unknown") is bp_assign
    proj_a = evaluate._project_bipartite(bp, bp_assign, "a")
    assert proj_a.fold_of == {0: "seen", 1: "cold", 2: "seen", 3: "cold", 4: DROPPED}
    assert proj_a.folds == ["cold", "seen"]
    assert proj_a.stats == []
    assert proj_a.dropped == [4]


def test_diagnostics_edge_cases_and_threshold_boundary() -> None:
    policy = _similarity_policy(label="label")
    cid = _constraint_id(policy.similarity_constraints[0])
    data = Dataset(
        ids=["t0", "q0", "q1"],
        columns={"seq": ["AAA", "BBB", "CCC"], "label": ["1", "1", "0"]},
    )
    assignment = Assignment(fold_of={0: "train", 1: "test", 2: "test"}, folds=["train", "test"], stats=[])

    assert evaluate.diagnostics(policy, data, assignment, skip_neighbours=True) == {
        "reference_fold": "train",
        "keys": {},
    }
    no_sim = Policy.from_dict({
        "dataset": {"id": "id", "groups": ["g"]},
        "constraints": [{"kind": "disjoint", "key": "g"}],
    })
    assert evaluate.diagnostics(no_sim, data, assignment) == {"reference_fold": "train", "keys": {}}
    one_fold = Assignment(fold_of={0: "train", 1: "train"}, folds=["train"], stats=[])
    assert evaluate.diagnostics(policy, data, one_fold)["keys"] == {}
    assert evaluate.diagnostics(policy, data, Assignment(fold_of={}, folds=[], stats=[]))["keys"] == {}

    class StubBackend:
        name = "stub"

        def nearest(self, values, kind, queries, targets, order):
            assert list(queries) == [1, 2]
            assert list(targets) == [0]
            return {
                1: Neighbour(index=0, similarity=0.5),
                2: Neighbour(index=0, similarity=0.49),
            }

    diag = evaluate.diagnostics(policy, data, assignment, backends={cid: StubBackend()})
    assert diag["reference_fold"] == "train"
    entry = diag["keys"][cid]
    assert entry["metric"] == "kmer_jaccard"
    assert entry["backend"] == "stub"
    assert entry["threshold"] == 0.5
    assert entry["queries"] == 2
    assert entry["with_a_neighbour"] == 2
    assert entry["at_or_above_threshold"] == 1
    assert entry["nearest_neighbour_baseline"]["compared"] == 2
    assert entry["nearest_neighbour_baseline"]["metric"] == "accuracy"

    no_label = _similarity_policy(label=None)
    diag_nl = evaluate.diagnostics(no_label, data, assignment, backends={cid: StubBackend()})
    assert "nearest_neighbour_baseline" not in diag_nl["keys"][cid]


def test_bipartite_diagnostics_edge_cases_and_baseline() -> None:
    bp = Policy.from_dict({
        "dataset": {
            "id": "id",
            "label": "y",
            "groups": ["lig"],
            "similarity": {"tgt": {"column": "tgt", "kind": "protein"}},
        },
        "scheme": {"kind": "bipartite", "axes": {"lig": {"keys": ["lig"]}, "tgt": {"keys": ["tgt"]}}},
        "constraints": [
            {"kind": "disjoint", "key": "lig"},
            {"kind": "similarity", "key": "tgt", "metric": "kmer_jaccard", "threshold": 0.4},
        ],
    })
    cid = _constraint_id(bp.similarity_constraints[0])
    data = Dataset(
        ids=["r0", "r1", "r2"],
        columns={"lig": ["l0", "l1", "l2"], "tgt": ["AAA", "BBB", "CCC"], "y": ["1", "0", "1"]},
    )
    only_train = Assignment(fold_of={0: "train", 1: "train"}, folds=["train"], stats=[])
    assert evaluate.diagnostics(bp, data, only_train) == {"reference_fold": "seen side per axis", "keys": {}}
    assert evaluate.diagnostics(bp, data, only_train, skip_neighbours=True) == {
        "reference_fold": "seen side per axis",
        "keys": {},
    }

    assignment = Assignment(
        fold_of={0: "train", 1: "cold_tgt", 2: "double_cold"},
        folds=["train", "cold_tgt", "double_cold"],
        stats=[],
    )

    class StubBackend:
        name = "stub"

        def nearest(self, values, kind, queries, targets, order):
            return {
                q: Neighbour(index=targets[0], similarity=(0.4 if i == 0 else 0.2))
                for i, q in enumerate(queries)
            }

    assert evaluate.diagnostics(bp, data, assignment, skip_neighbours=True, backends={cid: StubBackend()}) == {
        "reference_fold": "seen side per axis",
        "keys": {},
    }
    diag = evaluate.diagnostics(bp, data, assignment, backends={cid: StubBackend()})
    entry = diag["keys"][cid]
    assert entry["queries"] == 2
    assert entry["with_a_neighbour"] == 2
    assert entry["at_or_above_threshold"] == 1
    assert entry["nearest_neighbour_baseline"]["compared"] == 2

    two_axis = Policy.from_dict({
        "dataset": {
            "id": "id",
            "label": "y",
            "similarity": {
                "lig": {"column": "lig", "kind": "protein"},
                "tgt": {"column": "tgt", "kind": "protein"},
            },
        },
        "scheme": {"kind": "bipartite", "axes": {"lig": {"keys": ["lig"]}, "tgt": {"keys": ["tgt"]}}},
        "constraints": [
            {"kind": "similarity", "key": "lig", "metric": "kmer_jaccard", "threshold": 0.4},
            {"kind": "similarity", "key": "tgt", "metric": "kmer_jaccard", "threshold": 0.4},
        ],
    })
    cid_lig = _constraint_id(two_axis.similarity_constraints[0])
    cid_tgt = _constraint_id(two_axis.similarity_constraints[1])
    num_data = Dataset(
        ids=[f"r{i}" for i in range(25)],
        columns={
            "lig": ["AAA"] * 25,
            "tgt": ["AAA"] * 25,
            "y": [f"{i * 0.5:.1f}" for i in range(25)],
        },
    )
    lig_seen_only = Assignment(
        fold_of={i: ("train" if i < 20 else "cold_tgt") for i in range(25)},
        folds=["train", "cold_tgt"],
        stats=[],
    )
    two_diag = evaluate.diagnostics(
        two_axis,
        num_data,
        lig_seen_only,
        backends={cid_lig: StubBackend(), cid_tgt: StubBackend()},
    )
    assert list(two_diag["keys"]) == [cid_tgt]
    assert two_diag["keys"][cid_tgt]["nearest_neighbour_baseline"]["metric"] == "spearman"


def test_nn_baseline_empty_and_binary_roc_auc_edge_cases() -> None:
    empty = evaluate._nn_baseline({0: None}, ["1"], "categorical", [0])
    assert empty == {"compared": 0, "note": "no held-out item had a labelled nearest neighbour"}

    assert evaluate._balanced_accuracy([]) is None
    assert evaluate._balanced_accuracy([("a", "a", 0.5), ("b", "a", 0.5), ("b", "a", 0.5)]) == 0.333333
    assert evaluate._binary_roc_auc([("a", "a", 0.5)]) is None
    assert evaluate._binary_roc_auc([("a", "a", 0.5), ("b", "b", 0.5), ("c", "c", 0.5)]) is None
    assert evaluate._binary_roc_auc([("0", "0", 0.5), ("1", "1", None)]) is None
    assert evaluate._binary_roc_auc([("0", "0", 0.9), ("1", "1", 0.8), ("0", "1", 0.7), ("1", "0", 0.6)]) == 0.75
    assert evaluate._binary_roc_auc([
        ("0", "0", 0.9), ("0", "0", 0.8), ("0", "0", 0.7), ("1", "1", 0.5), ("1", "0", 0.6),
    ]) == 0.75
    assert evaluate._binary_roc_auc([
        ("1", "0", 0.9), ("1", "0", 0.8), ("0", "0", 0.1), ("1", "1", 0.3), ("1", "1", 0.2),
    ]) == 0.333333

    assert evaluate._distribution([float(i) for i in range(11)]) == {
        "min": 0.0,
        "p50": 5.0,
        "p90": 9.0,
        "p99": 10.0,
        "max": 10.0,
        "mean": 5.0,
    }
    assert evaluate._distribution([float(i) for i in range(201)])["p99"] == 198.0

    numeric_labels = ["nan", "bad", None, "1", "2", "3", "1", "2", "3"]
    numeric_neighbours = {
        0: SimpleNamespace(index=6),
        1: SimpleNamespace(index=6),
        2: SimpleNamespace(index=6),
        3: SimpleNamespace(index=6),
        4: SimpleNamespace(index=7),
        5: SimpleNamespace(index=8),
        6: None,
    }
    numeric_res = evaluate._nn_baseline(numeric_neighbours, numeric_labels, "numeric", [6, 0, 1, 2, 3, 4, 5])
    assert numeric_res["compared"] == 3
    assert numeric_res["value"] == 1.0
    assert numeric_res["note"] == (
        "what a nearest-neighbour copy of the reference fold scores. Similarity reasoning "
        "is a legitimate model, so this is neither a floor nor a ceiling: a model that "
        "does not clearly beat it has not shown it learned anything beyond similarity, "
        "and beating it is not on its own evidence that the split is sound"
    )

    cat_res = evaluate._nn_baseline(
        {0: SimpleNamespace(index=1, similarity=0.9)}, ["a", "a"], "categorical", [0]
    )
    assert cat_res["note"] == numeric_res["note"]

    assert evaluate._spearman([1.0, 2.0], [1.0, 2.0]) is None
    assert evaluate._spearman([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]) is None
    assert evaluate._spearman([1.0, 2.0, 3.0], [2.0, 2.0, 2.0]) is None


def test_check_temporal_and_disjoint_details() -> None:
    data = Dataset(
        ids=["a", "b", "c", "d"],
        columns={"g": ["x", "x", None, None], "d": ["2020-01-01", "2022-01-01", None, None]},
    )
    assignment = Assignment(fold_of={0: "train", 1: "test", 2: "train", 3: "test"}, folds=["train", "test"], stats=[])
    rep_d = evaluate._check_disjoint(DisjointConstraint(key="g"), data, assignment)
    assert rep_d.id == "disjoint:g"
    assert rep_d.kind == "disjoint"
    assert rep_d.status == evaluate.VIOLATED
    assert rep_d.coverage == evaluate.Coverage(violations=1, exhaustive=True, bound=2, unbound=2)

    clean_d = evaluate._check_disjoint(
        DisjointConstraint(key="g"),
        Dataset(ids=["a", "b", "c", "d"], columns={"g": ["x", "y", None, "x"]}),
        Assignment(fold_of={0: "train", 1: "test", 2: "test"}, folds=["train", "test"], stats=[]),
    )
    assert clean_d.notes == [
        "1 rows in a fold have no value for 'g', so nothing "
        "constrains where they sit and the result is evidence rather than proof"
    ]

    policy = SimpleNamespace(dataset=SimpleNamespace(dates={"d": "d"}))
    constraint = TemporalConstraint(key="d", cutoff=dt.date(2021, 1, 1))
    rep_t = evaluate._check_temporal(constraint, policy, data, assignment)
    assert rep_t.id == "temporal:d@2021-01-01"
    assert rep_t.kind == "temporal"
    assert rep_t.description == constraint.describe()
    assert rep_t.measured["cutoff"] == "2021-01-01"
    assert rep_t.measured["on_span"] == "test"

    with pytest.raises(VacuousConstraint) as texc:
        evaluate._check_temporal(TemporalConstraint(key="d", cutoff=dt.date(2021, 1, 1), before="missing"), policy, data, assignment)
    assert texc.value.message == (
        "the temporal constraint guards fold 'missing', which this split does "
        "not contain, so it could never bind"
    )
    assert texc.value.remedy == (
        "The split's folds are ['test', 'train']. Set the constraint's "
        "'before' to the fold that must stay clean of post-cutoff data."
    )
    assert texc.value.details == {"constraint": "temporal:d", "guards": "missing", "folds": ["test", "train"]}

    viol_t = evaluate._check_temporal(
        TemporalConstraint(key="d", cutoff=dt.date(2021, 1, 1)),
        policy,
        Dataset(ids=["late"], columns={"d": ["2022-01-01"]}),
        Assignment(fold_of={0: "train"}, folds=["train", "test"], stats=[]),
    )
    assert viol_t.examples[0]["date"] == "2022-01-01"

    clean_t = evaluate._check_temporal(
        TemporalConstraint(key="d", cutoff=dt.date(2021, 1, 1)),
        policy,
        Dataset(ids=["ok", "u"], columns={"d": ["2020-01-01", None]}),
        Assignment(fold_of={0: "train", 1: "test"}, folds=["train", "test"], stats=[]),
    )
    assert clean_t.notes == [
        "1 items have no date and were left where the scheme put them, so "
        "the result is evidence rather than proof"
    ]

    assert evaluate.reference_fold(assignment) == "train"
    assert evaluate.reference_fold(Assignment(fold_of={0: "f0", 1: "f1"}, folds=["f0", "f1"], stats=[])) is None


def test_diagnostics_and_bipartite_diagnostics_wire_resolver_and_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[tuple[object, ...], dict[str, object]]] = []
    nearest_calls: list[tuple[object, ...]] = []

    class SpyBackend:
        name = "spy"

        def nearest(self, values, kind, queries, targets, order):
            nearest_calls.append((kind, list(queries), list(targets), list(order)))
            return {q: Neighbour(index=targets[0], similarity=0.6) for q in queries}

    def spy_resolve(*args, **kwargs):
        calls.append((args, kwargs))
        return SpyBackend()

    monkeypatch.setattr(evaluate, "resolve", spy_resolve)

    policy = Policy.from_dict({
        "dataset": {"id": "id", "label": "y", "similarity": {"seq": {"column": "seq", "kind": "protein"}}},
        "constraints": [{
            "kind": "similarity",
            "key": "seq",
            "metric": "kmer_jaccard",
            "threshold": 0.5,
            "backend": "exact_jaccard",
            "params": {"k": 4},
        }],
    })
    data = Dataset(ids=["a", "b"], columns={"seq": ["AAAA", "BBBB"], "y": ["1", "0"]})
    assignment = Assignment(fold_of={0: "train", 1: "test"}, folds=["train", "test"], stats=[])
    diag = evaluate.diagnostics(policy, data, assignment, backend_overrides={"seq": "minhash"})
    assert calls[0][0] == ("kmer_jaccard", "protein", 2)
    assert calls[0][1] == {"requested": "minhash", "exact_max_n": 20000, "settings": {"k": 4}}
    assert nearest_calls[0] == ("protein", [1], [0], ["a", "b"])
    entry = next(iter(diag["keys"].values()))
    assert entry["nearest_reference_similarity"]["max"] == 0.6
    assert entry["nearest_neighbour_baseline"]["compared"] == 1

    calls.clear()
    nearest_calls.clear()
    cv_assign = Assignment(fold_of={0: "f0", 1: "f1"}, folds=["f0", "f1"], stats=[])
    cv_diag = evaluate.diagnostics(policy, data, cv_assign)
    assert cv_diag["reference_fold"] == "each fold against the rest"
    assert calls[0][1]["requested"] == "exact_jaccard"

    calls.clear()
    nearest_calls.clear()
    bp = Policy.from_dict({
        "dataset": {
            "id": "id",
            "label": "y",
            "groups": ["lig"],
            "similarity": {"tgt": {"column": "tgt", "kind": "protein"}},
        },
        "scheme": {"kind": "bipartite", "axes": {"lig": {"keys": ["lig"]}, "tgt": {"keys": ["tgt"]}}},
        "constraints": [
            {"kind": "disjoint", "key": "lig"},
            {"kind": "similarity", "key": "tgt", "metric": "kmer_jaccard", "threshold": 0.4, "params": {"k": 5}},
        ],
    })
    bp_data = Dataset(ids=["r0", "r1"], columns={"lig": ["l0", "l1"], "tgt": ["AAA", "BBB"], "y": ["1", "0"]})
    bp_assign = Assignment(fold_of={0: "train", 1: "cold_tgt"}, folds=["train", "cold_tgt"], stats=[])
    bp_diag = evaluate.diagnostics(bp, bp_data, bp_assign, exact_max_n=500, backend_overrides={"tgt": "minhash"})
    assert calls[0][0] == ("kmer_jaccard", "protein", 2)
    assert calls[0][1] == {"requested": "minhash", "exact_max_n": 500, "settings": {"k": 5}}
    assert nearest_calls[0] == ("protein", [1], [0], ["r0", "r1"])
    bp_entry = next(iter(bp_diag["keys"].values()))
    assert bp_entry["metric"] == "kmer_jaccard"
    assert bp_entry["backend"] == "spy"
    assert bp_entry["threshold"] == 0.4
    assert bp_entry["nearest_reference_similarity"]["max"] == 0.6
    assert bp_entry["nearest_neighbour_baseline"]["compared"] == 1

    calls.clear()
    evaluate._bipartite_diagnostics(bp, bp_data, bp_assign)
    assert calls[0][1]["exact_max_n"] == 20000


def test_crossing_classes_integer_counts() -> None:
    data = Dataset(ids=["z", "a", "m", "d"], columns={"id": ["z", "a", "m", "d"]})
    assignment = Assignment(fold_of={0: "train", 1: "train", 2: "test"}, folds=["train", "test"], stats=[])
    total, crossing, worst, examples, by_pair = evaluate._crossing_classes(["g", "g", "g", "g"], data, assignment)
    assert type(total) is int and total == 3
    assert type(crossing) is int and crossing == 2
    assert worst == 1.0
    assert by_pair == {"test|train": 2}
    assert examples == [(1, 2, 1.0)]


def test_check_dispatches_all_constraint_kinds() -> None:
    policy = Policy.from_dict({
        "dataset": {
            "id": "id",
            "groups": ["g"],
            "dates": {"d": "d"},
            "similarity": {"s": {"column": "s", "kind": "protein"}},
        },
        "constraints": [
            {"kind": "similarity", "key": "s", "metric": "exact_duplicate"},
            {"kind": "disjoint", "key": "g"},
            {"kind": "temporal", "key": "d", "cutoff": "2021-01-01"},
        ],
    })
    data = Dataset(
        ids=["a", "b"],
        columns={"s": ["AAA", "BBB"], "g": ["g1", "g2"], "d": ["2020-01-01", "2022-01-01"]},
    )
    cid = _constraint_id(policy.similarity_constraints[0])
    graph = UnitGraph(
        units=[],
        dropped=[],
        merge_counts={},
        similarity={cid: SimilarityResult(
            pairs=PairSet.from_triples([]),
            missing=[],
            unparsable=[],
            backend="exact_duplicate",
            backend_version="1",
            exactness=EXACT,
            metric="exact_duplicate",
            threshold=1.0,
            params={},
            notes=[],
            groups=["c0", "c1"],
        )},
        stratify="none",
    )
    assignment = Assignment(fold_of={0: "train", 1: "test"}, folds=["train", "test"], stats=[])
    reports = evaluate.check(policy, data, assignment, graph)
    assert [r.kind for r in reports] == ["similarity", "disjoint", "temporal"]
    assert all(r.status == evaluate.SATISFIED for r in reports)
