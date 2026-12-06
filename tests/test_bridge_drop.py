from __future__ import annotations

import random
from pathlib import Path

import pytest

from splitproof import api, cert as cert_module, cli
from splitproof.errors import DataError, GiantUnit, PolicyError
from splitproof.policy import Policy

from conftest import write_csv


def _dumbbell_rows(cluster_size: int = 8, bridges: int = 1) -> list[dict[str, str]]:
    alpha_a = "ACDEFGHIKLMN"
    alpha_b = "PQRSTVWYACDE"
    rng = random.Random(101)
    cluster_a = "".join(rng.choice(alpha_a) for _ in range(60))
    cluster_b = "".join(rng.choice(alpha_b) for _ in range(60))
    rows: list[dict[str, str]] = []
    for i in range(cluster_size):
        seq = list(cluster_a)
        seq[i % 10] = alpha_a[(i + 1) % len(alpha_a)]
        rows.append({"id": f"A{i:02d}", "sequence": "".join(seq), "label": "1"})
    for i in range(cluster_size):
        seq = list(cluster_b)
        seq[i % 10] = alpha_b[(i + 1) % len(alpha_b)]
        rows.append({"id": f"B{i:02d}", "sequence": "".join(seq), "label": "0"})
    for b in range(bridges):
        chimera = cluster_a[:30] + cluster_b[30:]
        if b > 0:
            chimera = cluster_a[:28] + alpha_a[b % len(alpha_a)] * 2 + cluster_b[30:]
        rows.append({"id": f"BRIDGE{b}", "sequence": chimera, "label": "1"})
    return rows


def _dumbbell_policy(path: Path, *, max_drop: int | float | None = None) -> Policy:
    raw: dict[str, object] = {
        "splitproof": 1,
        "dataset": {
            "path": str(path),
            "id": "id",
            "label": "label",
            "similarity": {"sequence": {"column": "sequence", "kind": "protein"}},
        },
        "scheme": {"kind": "holdout", "fractions": {"train": 0.5, "test": 0.5}},
        "constraints": [
            {"kind": "similarity", "key": "sequence", "metric": "kmer_jaccard", "threshold": 0.25}
        ],
        "seed": 7,
    }
    if max_drop is not None:
        raw["max_drop"] = max_drop
    return Policy.from_dict(raw)


def test_dumbbell_refuses_without_max_drop_and_splits_with_one_bridge_drop(tmp_path: Path):
    data_path = write_csv(tmp_path / "dumbbell.csv", _dumbbell_rows(cluster_size=8, bridges=1))
    with pytest.raises(GiantUnit):
        api.make_split(_dumbbell_policy(data_path))

    outcome = api.make_split(_dumbbell_policy(data_path, max_drop=1))
    assert outcome.ok
    assert outcome.certificate["status"] == "satisfied"
    dropped_ids = [outcome.data.ids[i] for i in outcome.assignment.dropped]
    assert dropped_ids == ["BRIDGE0"]
    measured = outcome.certificate["constraints"][0]["measured"]
    assert measured["cross_fold_pairs_at_or_above_threshold"] == 0

    split_path = tmp_path / "split.csv"
    cert_path = tmp_path / "cert.json"
    api.write_split(split_path, outcome.data, outcome.assignment, "id")
    cert_module.write(cert_path, outcome.certificate)
    verified = api.verify(cert_path, data_path=data_path, split_path=split_path)
    assert verified.ok
    assert verified.status == "satisfied"


def test_bridge_drop_is_row_order_invariant(tmp_path: Path):
    rows = _dumbbell_rows(cluster_size=8, bridges=1)
    first_path = write_csv(tmp_path / "first.csv", rows)
    shuffled = list(rows)
    random.Random(42).shuffle(shuffled)
    second_path = write_csv(tmp_path / "second.csv", shuffled)

    first = api.make_split(_dumbbell_policy(first_path, max_drop=0.1))
    second = api.make_split(_dumbbell_policy(second_path, max_drop=0.1))

    assert dict(first.assignment.to_rows(first.data)) == dict(second.assignment.to_rows(second.data))
    assert first.certificate["assignment"]["digest"] == second.certificate["assignment"]["digest"]


def test_two_bridges_require_budget_of_two(tmp_path: Path):
    data_path = write_csv(tmp_path / "two_bridges.csv", _dumbbell_rows(cluster_size=8, bridges=2))
    with pytest.raises(GiantUnit):
        api.make_split(_dumbbell_policy(data_path, max_drop=1))

    outcome = api.make_split(_dumbbell_policy(data_path, max_drop=2))
    assert outcome.ok
    dropped_ids = sorted(outcome.data.ids[i] for i in outcome.assignment.dropped)
    assert dropped_ids == ["BRIDGE0", "BRIDGE1"]


def test_verify_refuses_drops_exceeding_max_drop_budget(tmp_path: Path):
    data_path = write_csv(tmp_path / "dumbbell.csv", _dumbbell_rows(cluster_size=8, bridges=1))
    outcome = api.make_split(_dumbbell_policy(data_path, max_drop=1))
    cert_path = tmp_path / "cert.json"
    cert_module.write(cert_path, outcome.certificate)

    forged_split = tmp_path / "forged.csv"
    lines = ["id,fold"]
    for entity_id, fold in outcome.assignment.to_rows(outcome.data):
        if entity_id in {"BRIDGE0", "A00"}:
            lines.append(f"{entity_id},__dropped__")
        else:
            lines.append(f"{entity_id},{fold}")
    forged_split.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with pytest.raises(DataError) as exc:
        api.verify(cert_path, data_path=data_path, split_path=forged_split)
    assert "exceeding policy.max_drop budget" in exc.value.message


def test_cli_max_drop_end_to_end(tmp_path: Path, monkeypatch):
    import json

    monkeypatch.chdir(tmp_path)
    data_path = write_csv(tmp_path / "dumbbell.csv", _dumbbell_rows(cluster_size=8, bridges=1))
    policy_dict = _dumbbell_policy(data_path).to_dict()
    policy_dict["dataset"]["path"] = str(data_path)
    policy_path = tmp_path / "policy.json"
    policy_path.write_text(json.dumps(policy_dict), encoding="utf-8")

    code = cli.main(["split", str(policy_path), "--max-drop", "0.1", "--out", "s.csv", "--cert", "c.json"])
    assert code == cli.EXIT_OK

    vcode = cli.main(["verify", "c.json", "--split", "s.csv"])
    assert vcode == cli.EXIT_OK


@pytest.mark.parametrize("bad", [-1, True, False, 0.0, 1.0, 1.5, -0.2, "abc", ""])
def test_invalid_max_drop_is_refused(bad):
    raw = {
        "splitproof": 1,
        "dataset": {
            "id": "id",
            "similarity": {"sequence": {"column": "sequence", "kind": "protein"}},
        },
        "constraints": [{"kind": "similarity", "key": "sequence", "metric": "kmer_jaccard", "threshold": 0.3}],
        "max_drop": bad,
    }
    with pytest.raises(PolicyError):
        Policy.from_dict(raw)
