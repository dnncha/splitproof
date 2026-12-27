from __future__ import annotations

import json

import pytest

from splitproof import DataError, Policy, SplitproofCV, audit, cli, make_split, mcp, verify


def policy_for(scheme, **options):
    return Policy.from_dict({
        "splitproof": 1,
        "dataset": {"id": "id", "groups": ["account", "store"], "dates": {"day": "date"}},
        "scheme": scheme,
        "constraints": [{"kind": "disjoint", "key": "account"}, {"kind": "disjoint", "key": "store"}],
        **options,
    })


def bipartite():
    return policy_for({"kind": "bipartite", "axes": {
        "account": {"key": "account"}, "store": {"key": "store"},
    }})


def records(n=10):
    return [{"id": str(i), "account": f"a{i}", "store": f"s{i}"} for i in range(n)]


@pytest.mark.parametrize("names", [
    ["train", "test"], ["train", "cold_account"], ["train", "cold_store"],
    ["cold_account", "cold_store"], ["train", "double_cold", "cold_stores"],
])
def test_bipartite_requires_a_real_holdout_on_each_axis(names):
    policy = bipartite()
    rows = records(len(names))
    for run, target in ((audit, policy), (verify, {"policy": policy.to_dict()})):
        with pytest.raises(DataError, match="bipartite"):
            run(target, data=rows, folds=names)


@pytest.mark.parametrize("names", [["train", "double_cold"], ["train", "cold_account", "cold_store"]])
def test_sparse_quadrants_are_valid_when_both_axes_are_tested(names):
    rows = records(len(names))
    result = audit(bipartite(), data=rows, folds=names)
    assert result.ok
    assert verify(result.certificate, data=rows, folds=names).ok


def test_bipartite_cv_never_trains_on_cold_rows():
    rows = [{"id": f"{a}-{b}", "account": str(a), "store": str(b)} for a in range(5) for b in range(5)]
    cv = SplitproofCV(bipartite())
    assert cv.get_n_splits(rows) == 1
    (train, test), = cv.split(rows)
    assert list(train) == cv.outcome_.indices("train")
    assert set(test) == set(range(len(rows))) - set(train)
    assert cv.get_n_splits() == 1


@pytest.mark.parametrize("source", ["folds", "split_column", "split_path"])
def test_temporal_drops_round_trip_and_are_mandatory(tmp_path, source):
    rows = records()
    for i, row in enumerate(rows):
        row["date"] = "2021-01-01" if i in (0, 2, 3) else "2019-01-01"
    rows[1]["account"] = rows[0]["account"]
    policy = policy_for({"kind": "holdout"}, constraints=[
        {"kind": "disjoint", "key": "account"},
        {"kind": "temporal", "key": "day", "cutoff": "2020-01-01", "on_span": "drop"},
    ])
    outcome = make_split(policy, data=rows)
    assert set(outcome.dropped_ids) == {"0", "1"}
    path = tmp_path / "folds.csv"
    outcome.save(path, tmp_path / "cert.json")
    for row in rows:
        row["fold"] = outcome.fold_of_id[row["id"]]
    inputs = {source: {"folds": outcome.fold_of_id, "split_path": path, "split_column": "fold"}[source]}
    checked = audit(policy, data=rows, **inputs)
    assert checked.ok and checked.dropped_ids == outcome.dropped_ids
    assert verify(checked.certificate, data=rows, **inputs).ok
    assert "2 dropped" in checked.summary()
    with pytest.raises(DataError, match="dropped rows"):
        audit(policy, data=rows, folds={**outcome.fold_of_id, "0": "test", "1": "test"})


def test_discretionary_drops_require_an_explicit_budget():
    rows = records()
    folds = ["__dropped__", "train"] + ["test"] * 8
    with pytest.raises(DataError, match="reserved"):
        audit(policy_for({"kind": "holdout"}), data=rows, folds=folds)
    policy = policy_for({"kind": "holdout"}, max_drop=1)
    result = audit(policy, data=rows, folds=folds)
    assert result.ok and result.dropped_ids == ["0"]
    assert verify(result.certificate, data=rows, folds=folds).ok
    folds[2] = "__dropped__"
    with pytest.raises(DataError, match="budget"):
        audit(policy, data=rows, folds=folds)


def test_leave_unit_out_counts_the_current_table_before_split():
    cv = SplitproofCV(policy_for({"kind": "leave-unit-out"}))
    rows = records()
    rows[1]["store"] = rows[0]["store"]
    assert cv.get_n_splits(rows) == len(list(cv.split(rows))) == 9
    assert cv.get_n_splits() == 9
    assert cv.get_n_splits(records(4)) == 4


def test_holdout_cv_does_not_guess_a_training_fold():
    cv = SplitproofCV(policy_for({"kind": "holdout", "fractions": {"a": 0.5, "b": 0.5}}))
    with pytest.raises(DataError, match="train"):
        list(cv.split(records()))


def test_summary_quantifies_group_leakage_without_printing_identifiers():
    rows = records()
    for i in range(3):
        rows[i]["account"] = "private-value"
    result = audit(policy_for({"kind": "holdout"}), data=rows, folds=["train", "test"] * 5)
    assert not result.ok
    assert "1 shared value" in result.summary()
    assert "private-value" not in result.summary()


def test_cli_and_mcp_audit_enforce_the_same_explicit_budget(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    policy = policy_for({"kind": "holdout"}).to_dict()
    policy["dataset"]["path"] = "rows.csv"
    (tmp_path / "policy.json").write_text(json.dumps(policy))
    (tmp_path / "rows.csv").write_text(
        "id,account,store,fold\n1,a,x,train\n2,b,y,test\n3,a,y,__dropped__\n"
    )
    command = ["audit", "policy.json", "--split-column", "fold", "--json"]
    assert cli.main(command) == 2
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "DATA_INVALID"
    assert cli.main([*command, "--max-drop", "1", "--cert", "audit.json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["dropped"] == 1
    assert verify("audit.json", split_column="fold").ok
    args = {"policy": "policy.json", "split_column": "fold", "max_drop": 1}
    result = mcp.call_tool("splitproof_audit", args)
    assert not result["isError"]
    assert result["structuredContent"]["dropped"] == 1
    assert result["structuredContent"]["summary"] == payload["summary"]
