from __future__ import annotations

import json
import platform
import re
from pathlib import Path

import pytest

from splitproof import cert
from splitproof.errors import CertificateMismatch


def _minimal_cert(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "splitproof": {"schema": cert.SCHEMA, "version": "0.4.0"},
        "policy": {},
        "policy_digest": "p",
        "dataset": {},
        "assignment": {},
        "units": {},
        "constraints": [],
        "diagnostics": {},
        "status": "satisfied",
        "seed": 1,
    }
    payload.update(overrides)
    return payload


def test_build_records_utc_timestamp_and_environment(tmp_path: Path) -> None:
    from splitproof import api
    from splitproof.policy import Policy

    examples = Path(__file__).resolve().parents[1] / "examples"
    policy = Policy.load(examples / "proteins.yaml")
    outcome = api.make_split(policy, skip_neighbours=True)
    built = outcome.certificate
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\+00:00", built["created"])
    assert built["environment"] == {
        "python": platform.python_version(),
        "platform": platform.system().lower(),
    }

    explicit = cert.build(
        policy,
        outcome.data,
        outcome.graph,
        outcome.assignment,
        outcome.reports,
        {"reference_fold": "train", "keys": {}},
        created="2026-01-02T03:04:05+00:00",
    )
    assert explicit["created"] == "2026-01-02T03:04:05+00:00"
    assert cert._relative_source(tmp_path / "outside.csv") == str((tmp_path / "outside.csv").resolve())
    assert cert._relative_source(None) is None


def test_write_produces_sorted_indented_json(tmp_path: Path) -> None:
    path = tmp_path / "out.json"
    payload = {"z": 1, "a": {"d": 2, "b": 3}}
    cert.write(path, payload)
    expected = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    assert path.read_text(encoding="utf-8") == expected


def test_read_reports_error_details_and_remedies(tmp_path: Path) -> None:
    missing = tmp_path / "missing.json"
    with pytest.raises(CertificateMismatch) as exc:
        cert.read(missing)
    assert exc.value.remedy == "Pass the splitproof.cert.json produced by 'splitproof split'."
    assert exc.value.details == {"path": str(missing)}

    not_dict = tmp_path / "list.json"
    not_dict.write_text("[]", encoding="utf-8")
    with pytest.raises(CertificateMismatch) as exc:
        cert.read(not_dict)
    assert exc.value.message == f"{not_dict} is not a splitproof certificate"
    assert exc.value.details == {"path": str(not_dict)}

    missing_header = tmp_path / "no_header.json"
    missing_header.write_text("{}", encoding="utf-8")
    with pytest.raises(CertificateMismatch) as exc:
        cert.read(missing_header)
    assert exc.value.message == f"{missing_header} is not a splitproof certificate"

    bad_header = tmp_path / "header.json"
    bad_header.write_text(json.dumps(_minimal_cert(splitproof="bad")), encoding="utf-8")
    with pytest.raises(CertificateMismatch) as exc:
        cert.read(bad_header)
    assert exc.value.remedy == "Pass the splitproof.cert.json produced by 'splitproof split'."
    assert exc.value.details == {"path": str(bad_header), "header": "bad"}

    wrong_schema = tmp_path / "schema.json"
    wrong_schema.write_text(json.dumps(_minimal_cert(splitproof={"schema": 99})), encoding="utf-8")
    with pytest.raises(CertificateMismatch) as exc:
        cert.read(wrong_schema)
    assert exc.value.remedy == f"This build reads schema {cert.SCHEMA}."
    assert exc.value.details == {"schema": 99, "supported": cert.SCHEMA}

    bad_section = tmp_path / "section.json"
    bad_section.write_text(json.dumps(_minimal_cert(constraints={})), encoding="utf-8")
    with pytest.raises(CertificateMismatch) as exc:
        cert.read(bad_section)
    assert exc.value.remedy == "Pass the splitproof.cert.json produced by 'splitproof split', unedited."
    assert exc.value.details == {"path": str(bad_section), "section": "constraints", "expected": "list"}


def test_policy_from_rejects_missing_or_non_dict_policy() -> None:
    for payload in ({}, {"policy": "invalid"}):
        with pytest.raises(CertificateMismatch) as exc:
            cert.policy_from(payload)
        assert exc.value.message == "the certificate carries no policy, so there is nothing to verify against"
        assert exc.value.remedy == "Pass a certificate produced by 'splitproof split' or 'splitproof audit'."


def test_first_difference_formats_paths_and_types() -> None:
    assert cert.first_difference({"a": 1}, {"a": 2}) == "a: certificate says 1, recomputed 2"
    assert cert.first_difference([1], [1, 2]) == "value has 1 entries in the certificate and 2 now"
    assert cert.first_difference([1, 2], [1, 3], "items") == "items[1]: certificate says 2, recomputed 3"
    assert cert.first_difference(True, 1) == "value: certificate says True (bool), recomputed 1 (int)"
    assert cert.first_difference(1, 2) == "value: certificate says 1, recomputed 2"


def test_verify_extra_fields_and_result_to_dict() -> None:
    stored = _minimal_cert(extra_only_stored=1, extra_both="old", extra_same=7)
    fresh = _minimal_cert(extra_only_fresh=2, extra_both="new", extra_same=7)
    result = cert.verify(stored, fresh)
    assert not result.ok
    assert result.status == "satisfied"
    payload = result.to_dict()
    assert set(payload) == {"ok", "status", "checks", "constraints"}
    assert payload["ok"] is False
    assert payload["status"] == "satisfied"
    by_name = {check["name"]: check for check in payload["checks"]}
    assert by_name["splitproof"]["ok"] is True
    assert by_name["splitproof"]["describes"] == cert.SECTIONS[0][1]
    assert "difference" not in by_name["splitproof"]
    assert by_name["extra_only_stored"]["difference"] == "extra_only_stored is in the certificate but splitproof does not produce it"
    assert by_name["extra_only_fresh"]["difference"] == "extra_only_fresh: certificate says None (NoneType), recomputed 2 (int)"
    assert by_name["extra_only_fresh"]["describes"] == "an unrecognised certificate field is unchanged"
    assert by_name["extra_both"]["difference"] == "extra_both: certificate says 'old', recomputed 'new'"
    assert by_name["extra_same"]["ok"] is True
    assert "difference" not in by_name["extra_same"]

    no_status = _minimal_cert()
    del no_status["status"]
    assert cert.verify(no_status, no_status).status == "unknown"
