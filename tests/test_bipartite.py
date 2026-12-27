from __future__ import annotations

import random
from pathlib import Path

import pytest

import splitproof
from splitproof.errors import PolicyError
from splitproof.policy import Policy

from conftest import write_csv


def _dti_rows(n_ligands: int = 10, n_targets: int = 8) -> list[dict[str, str]]:
    amino = "ACDEFGHIKLMNPQRSTVWY"
    rng = random.Random(303)
    targets = ["".join(rng.choice(amino) for _ in range(50)) for _ in range(n_targets)]
    ligands = [f"LIG_{i:02d}_SCAFFOLD" for i in range(n_ligands)]
    rows: list[dict[str, str]] = []
    idx = 0
    for lig_i, lig in enumerate(ligands):
        for tgt_i, tgt in enumerate(targets):
            rows.append(
                {
                    "id": f"pair_{idx:03d}",
                    "ligand_id": lig,
                    "target_seq": tgt,
                    "affinity": f"{5.0 + 0.1 * lig_i + 0.2 * tgt_i:.2f}",
                }
            )
            idx += 1
    return rows


def _dti_policy(path: Path | None = None) -> dict[str, object]:
    dataset: dict[str, object] = {
        "id": "id",
        "label": "affinity",
        "similarity": {"target": {"column": "target_seq", "kind": "protein"}},
        "groups": ["ligand_id"],
    }
    if path is not None:
        dataset["path"] = str(path)
    return {
        "splitproof": 1,
        "dataset": dataset,
        "scheme": {
            "kind": "bipartite",
            "axes": {
                "ligand": {"keys": ["ligand_id"], "test_fraction": 0.25},
                "target": {"keys": ["target"], "test_fraction": 0.25},
            },
        },
        "constraints": [
            {"kind": "disjoint", "key": "ligand_id"},
            {"kind": "similarity", "key": "target", "metric": "kmer_jaccard", "threshold": 0.3},
        ],
        "seed": 7,
    }


def test_bipartite_split_produces_four_clean_quadrants_and_verifies(tmp_path: Path):
    rows = _dti_rows()
    data_path = write_csv(tmp_path / "dti.csv", rows)
    policy = Policy.from_dict(_dti_policy(data_path))

    outcome = splitproof.make_split(policy)
    assert outcome.ok
    assert outcome.certificate["status"] == "satisfied"
    folds = set(outcome.assignment.folds)
    assert folds == {"train", "cold_ligand", "cold_target", "double_cold"}

    seen_ligands = {
        rows[i]["ligand_id"]
        for i in outcome.indices("train") + outcome.indices("cold_target")
    }
    cold_ligands = {
        rows[i]["ligand_id"]
        for i in outcome.indices("cold_ligand") + outcome.indices("double_cold")
    }
    assert seen_ligands.isdisjoint(cold_ligands)

    seen_targets = {
        rows[i]["target_seq"]
        for i in outcome.indices("train") + outcome.indices("cold_ligand")
    }
    cold_targets = {
        rows[i]["target_seq"]
        for i in outcome.indices("cold_target") + outcome.indices("double_cold")
    }
    assert seen_targets.isdisjoint(cold_targets)

    split_path = tmp_path / "split.csv"
    cert_path = tmp_path / "cert.json"
    outcome.save(split_path, cert_path)
    verified = splitproof.verify(cert_path, data_path=data_path, split_path=split_path)
    assert verified.ok
    assert verified.status == "satisfied"


def test_bipartite_audit_catches_cold_axis_leakage():
    rows = _dti_rows()
    policy = Policy.from_dict(_dti_policy())
    leaking_folds = ["train" if i % 4 != 0 else "cold_ligand" for i in range(len(rows))]
    leaking_folds[-1] = "cold_target"
    audited = splitproof.audit(policy, data=rows, folds=leaking_folds)
    assert not audited.ok
    assert audited.certificate["status"] == "violated"
    by_id = {c["id"]: c for c in audited.certificate["constraints"]}
    assert by_id["disjoint:ligand_id"]["status"] == "violated"


def test_bipartite_is_row_order_invariant():
    rows = _dti_rows()
    shuffled = list(rows)
    random.Random(99).shuffle(shuffled)
    policy = Policy.from_dict(_dti_policy())
    first = splitproof.make_split(policy, data=rows)
    second = splitproof.make_split(policy, data=shuffled)
    assert first.fold_of_id == second.fold_of_id
    assert first.certificate["assignment"]["digest"] == second.certificate["assignment"]["digest"]


def test_bipartite_policy_validation_rejects_bad_axes():
    base = _dti_policy()
    one_axis = {
        **base,
        "scheme": {"kind": "bipartite", "axes": {"ligand": {"keys": ["ligand_id"]}}},
    }
    with pytest.raises(PolicyError):
        Policy.from_dict(one_axis)

    overlap = {
        **base,
        "scheme": {
            "kind": "bipartite",
            "axes": {
                "ligand": {"keys": ["ligand_id"]},
                "target": {"keys": ["ligand_id", "target"]},
            },
        },
    }
    with pytest.raises(PolicyError):
        Policy.from_dict(overlap)

    unconstrained = {
        **base,
        "constraints": [{"kind": "disjoint", "key": "ligand_id"}],
    }
    with pytest.raises(PolicyError):
        Policy.from_dict(unconstrained)
