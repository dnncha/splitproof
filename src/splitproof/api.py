from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from . import assign as assign_module
from . import cert as cert_module
from . import dataset as dataset_module
from . import evaluate as evaluate_module
from . import report as report_module
from . import units as units_module
from .assign import Assignment, DROPPED, FoldStat
from .dataset import Dataset
from .errors import DataError
from .policy import Policy
from .sim import DEFAULT_MAX_PAIRS, SimilarityBackend
from .units import UnitGraph

DEFAULT_TOLERANCE = 0.1
DEFAULT_EXACT_MAX_N = 20000


@dataclass
class Outcome:
    policy: Policy
    data: Dataset
    graph: UnitGraph
    assignment: Assignment
    reports: List[evaluate_module.ConstraintReport]
    certificate: Dict[str, Any]

    @property
    def ok(self) -> bool:
        return self.certificate.get("status") != evaluate_module.VIOLATED

    @property
    def fold_of_id(self) -> Dict[str, str]:
        return {self.data.ids[i]: self.assignment.fold_of.get(i, DROPPED) for i in range(len(self.data))}

    @property
    def dropped_ids(self) -> List[str]:
        return [self.data.ids[i] for i in self.assignment.dropped]

    def indices(self, fold: str) -> List[int]:
        return [i for i in range(len(self.data)) if self.assignment.fold_of.get(i) == fold]

    def ids(self, fold: str) -> List[str]:
        return [self.data.ids[i] for i in self.indices(fold)]

    def summary(self) -> str:
        return report_module.summary(self.certificate)

    def markdown(self) -> str:
        return report_module.markdown(self.certificate)

    def save(
        self,
        split_path: Union[Path, str],
        cert_path: Union[Path, str],
        *,
        report_path: Optional[Union[Path, str]] = None,
    ) -> None:
        write_split(Path(split_path), self.data, self.assignment, self.policy.dataset.id_column)
        cert_module.write(Path(cert_path), self.certificate)
        if report_path is not None:
            Path(report_path).write_text(self.markdown(), encoding="utf-8")


def _resolve_data(policy: Policy, *, data: Optional[Any] = None, data_path: Optional[Path] = None) -> Dataset:
    if data is not None and data_path is not None:
        raise DataError(
            "both in-memory data and data_path were given; choose one",
            remedy="Pass either data= or data_path=.",
        )
    if data is not None:
        return dataset_module.from_table(data, policy.dataset.id_column)
    return dataset_module.load_for(policy, data_path)


def make_split(
    policy: Policy,
    *,
    data: Optional[Any] = None,
    data_path: Optional[Path] = None,
    tolerance: float = DEFAULT_TOLERANCE,
    exact_max_n: int = DEFAULT_EXACT_MAX_N,
    max_pairs: int = DEFAULT_MAX_PAIRS,
    max_drop: Optional[int | float] = None,
    skip_neighbours: bool = False,
    backend_overrides: Optional[Dict[str, str]] = None,
) -> Outcome:
    if max_drop is not None:
        policy = policy.with_max_drop(max_drop)
    loaded = _resolve_data(policy, data=data, data_path=data_path)
    backends: Dict[str, SimilarityBackend] = {}
    graph = units_module.build(
        policy,
        loaded,
        exact_max_n=exact_max_n,
        max_pairs=max_pairs,
        backend_overrides=backend_overrides,
        backends=backends,
    )
    if policy.scheme.kind == "bipartite":
        assignment = assign_module.assign_bipartite(policy, loaded, graph, tolerance=tolerance)
        if assignment.dropped:
            graph = units_module.with_dropped(policy, loaded, graph, assignment.dropped)
    else:
        if policy.max_drop is not None:
            graph = units_module.drop_bridges(policy, loaded, graph, tolerance=tolerance)
        assignment = assign_module.assign(policy, graph, tolerance=tolerance)
    assignment.stats = assign_module.describe(policy, loaded, assignment, graph)
    reports = evaluate_module.check(policy, loaded, assignment, graph)
    diagnostics = evaluate_module.diagnostics(
        policy,
        loaded,
        assignment,
        exact_max_n=exact_max_n,
        skip_neighbours=skip_neighbours,
        backend_overrides=backend_overrides,
        backends=backends,
    )
    certificate = cert_module.build(policy, loaded, graph, assignment, reports, diagnostics)
    return Outcome(
        policy=policy,
        data=loaded,
        graph=graph,
        assignment=assignment,
        reports=reports,
        certificate=certificate,
    )


def audit(
    policy: Policy,
    *,
    data: Optional[Any] = None,
    data_path: Optional[Path] = None,
    split_column: Optional[str] = None,
    split_path: Optional[Path] = None,
    folds: Optional[Union[Mapping[str, str], Sequence[str]]] = None,
    exact_max_n: int = DEFAULT_EXACT_MAX_N,
    max_pairs: int = DEFAULT_MAX_PAIRS,
    skip_neighbours: bool = False,
    backend_overrides: Optional[Dict[str, str]] = None,
) -> Outcome:
    loaded = _resolve_data(policy, data=data, data_path=data_path)
    allow_dropped = (
        any(c.on_span == "drop" for c in policy.temporal_constraints)
        or policy.max_drop is not None
    )
    assignment = load_assignment(
        loaded,
        split_column=split_column,
        split_path=split_path,
        folds=folds,
        allow_dropped=allow_dropped,
    )
    assign_module.check_bipartite_folds(policy, assignment.folds)
    backends: Dict[str, SimilarityBackend] = {}
    graph = units_module.build(
        policy,
        loaded,
        exact_max_n=exact_max_n,
        max_pairs=max_pairs,
        backend_overrides=backend_overrides,
        backends=backends,
    )
    _require_policy_drops(policy, loaded, assignment, graph)
    if set(assignment.dropped) != set(graph.dropped):
        graph = units_module.with_dropped(policy, loaded, graph, assignment.dropped)
    assignment.stats = assign_module.describe(policy, loaded, assignment, graph)
    reports = evaluate_module.check(policy, loaded, assignment, graph)
    diagnostics = evaluate_module.diagnostics(
        policy,
        loaded,
        assignment,
        exact_max_n=exact_max_n,
        skip_neighbours=skip_neighbours,
        backend_overrides=backend_overrides,
        backends=backends,
    )
    certificate = cert_module.build(policy, loaded, graph, assignment, reports, diagnostics)
    certificate["audited"] = True
    return Outcome(
        policy=policy,
        data=loaded,
        graph=graph,
        assignment=assignment,
        reports=reports,
        certificate=certificate,
    )


def verify(
    certificate_path: Union[Path, str, Dict[str, Any]],
    *,
    data: Optional[Any] = None,
    data_path: Optional[Path] = None,
    split_path: Optional[Path] = None,
    split_column: Optional[str] = None,
    folds: Optional[Union[Mapping[str, str], Sequence[str]]] = None,
    exact_max_n: int = DEFAULT_EXACT_MAX_N,
    max_pairs: int = DEFAULT_MAX_PAIRS,
    skip_neighbours: bool = False,
    backend_overrides: Optional[Dict[str, str]] = None,
) -> cert_module.VerifyResult:
    certificate = (
        certificate_path
        if isinstance(certificate_path, dict)
        else cert_module.read(Path(certificate_path))
    )
    policy = cert_module.policy_from(certificate)
    if data is None and data_path is None:
        data_path = _recorded_source(certificate)
    outcome = audit(
        policy,
        data=data,
        data_path=data_path,
        split_path=split_path,
        split_column=split_column,
        folds=folds,
        exact_max_n=exact_max_n,
        max_pairs=max_pairs,
        skip_neighbours=skip_neighbours,
        backend_overrides=backend_overrides,
    )
    return cert_module.verify(certificate, outcome.certificate, outcome.reports)


def _require_policy_drops(
    policy: Policy, data: Dataset, assignment: Assignment, graph: units_module.UnitGraph
) -> None:
    claimed, owed = set(assignment.dropped), set(graph.dropped)
    kept = sorted(data.ids[i] for i in owed - claimed)
    extra = claimed - owed
    if not kept and not extra:
        return
    if not kept and policy.max_drop is not None:
        budget = policy.drop_budget(len(data))
        if len(extra) <= budget:
            return
        raise DataError(
            f"the split drops {len(extra)} bridge entities, exceeding policy.max_drop budget of {budget}",
            remedy="Rebuild the split within the declared max_drop budget.",
            details={
                "bridge_dropped": len(extra),
                "max_drop_budget": budget,
                "examples": sorted(data.ids[i] for i in extra)[:20],
            },
        )
    unexplained = sorted(data.ids[i] for i in extra)
    raise DataError(
        "the split's dropped rows are not the rows the policy drops, so it is not a split "
        "splitproof could have produced from this policy",
        remedy="Rebuild the split from the policy. A row may only be dropped by on_span: drop or max_drop.",
        details={
            "dropped_without_cause": unexplained[:20],
            "kept_but_owed_a_drop": kept[:20],
        },
    )


def load_assignment(
    data: Dataset,
    *,
    split_column: Optional[str] = None,
    split_path: Optional[Path] = None,
    folds: Optional[Union[Mapping[str, str], Sequence[str]]] = None,
    allow_dropped: bool = False,
) -> Assignment:
    provided = sum(x is not None for x in (split_column, split_path, folds))
    if provided > 1:
        raise DataError(
            "multiple split sources given; choose one",
            remedy="Pass only one of split_column, split_path, or folds.",
        )
    if split_column:
        return assign_module.from_column(data, split_column, allow_dropped=allow_dropped)
    if split_path:
        return _from_split_file(data, Path(split_path), allow_dropped=allow_dropped)
    if folds is not None:
        return _from_in_memory_folds(data, folds, allow_dropped=allow_dropped)
    raise DataError(
        "no existing split given",
        remedy="Pass --split-column for a column in the data file, --split for a two-column file, or folds= in Python.",
    )


def _from_in_memory_folds(
    data: Dataset,
    folds: Union[Mapping[str, str], Sequence[str]],
    *,
    allow_dropped: bool = False,
) -> Assignment:
    fold_of: Dict[int, str] = {}
    counts: Dict[str, int] = {}
    if isinstance(folds, Mapping):
        known = set(data.ids)
        unknown = sorted(set(folds) - known)
        if unknown:
            raise DataError(
                f"folds mapping names {len(unknown)} ids that are not in the data",
                remedy="Ensure every key in folds matches an id in the dataset.",
                details={"examples": unknown[:10]},
            )
        uncovered = sorted(known - set(folds))
        if uncovered:
            raise DataError(
                f"folds mapping covers {len(folds)} of {len(known)} entities, leaving {len(uncovered)} unassigned",
                remedy="Provide a fold for every entity id in the dataset.",
                details={"covered": len(folds), "entities": len(known), "examples": uncovered[:10]},
            )
        for i, entity_id in enumerate(data.ids):
            raw = folds[entity_id]
            fold = str(raw).strip() if raw is not None and str(raw).strip() else assign_module.UNASSIGNED
            fold_of[i] = fold
            counts[fold] = counts.get(fold, 0) + 1
    else:
        if len(folds) != len(data):
            raise DataError(
                f"folds sequence has {len(folds)} entries for {len(data)} rows",
                remedy="Pass one fold name per row in the dataset.",
                details={"folds": len(folds), "entities": len(data)},
            )
        for i, raw in enumerate(folds):
            fold = str(raw).strip() if raw is not None and str(raw).strip() else assign_module.UNASSIGNED
            fold_of[i] = fold
            counts[fold] = counts.get(fold, 0) + 1
    assign_module.check_audit_folds(data, fold_of, "in-memory folds", allow_dropped=allow_dropped)
    fold_names = sorted(
        (name for name in counts if name not in {DROPPED, assign_module.UNASSIGNED}),
        key=assign_module.fold_order,
    )
    stats = [FoldStat(name=name, target=counts[name], count=counts[name], units=0) for name in fold_names]
    dropped = sorted(i for i, fold in fold_of.items() if fold == DROPPED)
    return Assignment(fold_of=fold_of, folds=fold_names, stats=stats, dropped=dropped)


def split(
    data: Any,
    policy: Optional[Union[Policy, Path, str, Dict[str, Any]]] = None,
    *,
    id: Optional[str] = None,
    similarity: Optional[Dict[str, Any]] = None,
    groups: Optional[Sequence[str]] = None,
    dates: Optional[Dict[str, str]] = None,
    label: Optional[str] = None,
    label_kind: str = "auto",
    scheme: Optional[Dict[str, Any]] = None,
    fractions: Optional[Dict[str, float]] = None,
    folds: Optional[int] = None,
    constraints: Optional[Sequence[Dict[str, Any]]] = None,
    seed: int = 7,
    max_drop: Optional[int | float] = None,
    tolerance: float = DEFAULT_TOLERANCE,
    exact_max_n: int = DEFAULT_EXACT_MAX_N,
    max_pairs: int = DEFAULT_MAX_PAIRS,
    skip_neighbours: bool = False,
    backend_overrides: Optional[Dict[str, str]] = None,
) -> Outcome:
    """Ergonomic Python entrypoint for splitting a DataFrame, table, or file."""
    resolved_policy: Policy
    if isinstance(policy, Policy):
        resolved_policy = policy
    elif isinstance(policy, (Path, str)):
        resolved_policy = Policy.load(Path(policy))
    elif isinstance(policy, dict):
        resolved_policy = Policy.from_dict(policy)
    else:
        if id is None:
            raise DataError(
                "split() requires either a policy or id=<column_name>",
                remedy="Pass policy=... or specify id=, constraints=, and dataset columns.",
            )
        scheme_dict: Dict[str, Any]
        if scheme is not None:
            scheme_dict = dict(scheme)
        elif folds is not None:
            scheme_dict = {"kind": "kfold", "folds": folds}
        elif fractions is not None:
            scheme_dict = {"kind": "holdout", "fractions": dict(fractions)}
        else:
            scheme_dict = {"kind": "holdout", "fractions": {"train": 0.8, "test": 0.2}}
        raw_policy: Dict[str, Any] = {
            "splitproof": 1,
            "dataset": {
                "id": id,
                "label": label,
                "label_kind": label_kind,
                "similarity": dict(similarity or {}),
                "groups": list(groups or []),
                "dates": dict(dates or {}),
            },
            "scheme": scheme_dict,
            "constraints": list(constraints or []),
            "seed": seed,
        }
        if max_drop is not None:
            raw_policy["max_drop"] = max_drop
        resolved_policy = Policy.from_dict(raw_policy)
    if isinstance(data, (Path, str)):
        return make_split(
            resolved_policy,
            data_path=Path(data),
            tolerance=tolerance,
            exact_max_n=exact_max_n,
            max_pairs=max_pairs,
            max_drop=max_drop,
            skip_neighbours=skip_neighbours,
            backend_overrides=backend_overrides,
        )
    return make_split(
        resolved_policy,
        data=data,
        tolerance=tolerance,
        exact_max_n=exact_max_n,
        max_pairs=max_pairs,
        max_drop=max_drop,
        skip_neighbours=skip_neighbours,
        backend_overrides=backend_overrides,
    )


class SplitproofCV:
    """Scikit-learn compatible splitter yielding (train_indices, test_indices) numpy arrays.

    Stores the resulting Outcome on `.outcome_` after `.split(X)` so callers can inspect
    diagnostics, check `.outcome_.ok`, or save `.outcome_.certificate` for verification.
    """

    def __init__(
        self,
        policy: Union[Policy, Path, str, Dict[str, Any]],
        *,
        tolerance: float = DEFAULT_TOLERANCE,
        exact_max_n: int = DEFAULT_EXACT_MAX_N,
        max_pairs: int = DEFAULT_MAX_PAIRS,
        max_drop: Optional[int | float] = None,
        skip_neighbours: bool = False,
        backend_overrides: Optional[Dict[str, str]] = None,
    ) -> None:
        if isinstance(policy, Policy):
            self.policy = policy
        elif isinstance(policy, (Path, str)):
            self.policy = Policy.load(Path(policy))
        else:
            self.policy = Policy.from_dict(policy)
        self.tolerance = tolerance
        self.exact_max_n = exact_max_n
        self.max_pairs = max_pairs
        self.max_drop = max_drop
        self.skip_neighbours = skip_neighbours
        self.backend_overrides = backend_overrides
        self.outcome_: Optional[Outcome] = None

    def get_n_splits(self, X: Optional[Any] = None, y: Optional[Any] = None, groups: Optional[Any] = None) -> int:
        if self.policy.scheme.kind == "kfold":
            return self.policy.scheme.folds
        if self.policy.scheme.kind in {"holdout", "bipartite"}:
            return 1
        if X is not None:
            return len(self._build(X, count_only=True).assignment.folds)
        if self.outcome_ is not None:
            return len(self.outcome_.assignment.folds)
        raise DataError("Pass X to count the independent units before the first leave-unit-out split.")

    def _build(self, X: Any, *, count_only: bool = False) -> Outcome:
        return make_split(
            self.policy,
            data=X,
            tolerance=self.tolerance,
            exact_max_n=self.exact_max_n,
            max_pairs=self.max_pairs,
            max_drop=self.max_drop,
            skip_neighbours=count_only or self.skip_neighbours,
            backend_overrides=self.backend_overrides,
        )

    def split(
        self, X: Any, y: Optional[Any] = None, groups: Optional[Any] = None
    ) -> Iterator[Tuple[np.ndarray[Any, np.dtype[np.intp]], np.ndarray[Any, np.dtype[np.intp]]]]:
        self.outcome_ = None
        if self.policy.scheme.kind == "holdout" and "train" not in self.policy.scheme.fractions:
            raise DataError(
                "SplitproofCV needs a holdout fold named 'train'.",
                remedy="Rename the training fold or use make_split and select the indices explicitly.",
            )
        outcome = self._build(X)
        self.outcome_ = outcome
        members = outcome.assignment.fold_members()
        if self.policy.scheme.kind in {"holdout", "bipartite"}:
            train = np.asarray(members["train"], dtype=np.intp)
            test = np.asarray(
                sorted(i for fold, idx in members.items() if fold != "train" for i in idx),
                dtype=np.intp,
            )
            yield train, test
            return
        for fold in outcome.assignment.folds:
            test = np.asarray(members[fold], dtype=np.intp)
            train = np.asarray(
                sorted(i for name, idx in members.items() if name != fold for i in idx),
                dtype=np.intp,
            )
            yield train, test


def _from_split_file(data: Dataset, path: Path, *, allow_dropped: bool = False) -> Assignment:
    if not path.exists():
        raise DataError(f"split file not found: {path}", details={"path": str(path)})
    delimiter = "\t" if path.suffix.lower() in {".tsv", ".tab"} else ","
    mapping: Dict[str, str] = {}
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle, delimiter=delimiter, strict=True)
            rows = [row for row in reader if row and any(cell.strip() for cell in row)]
    except (csv.Error, UnicodeDecodeError) as exc:
        raise DataError(f"{path} is not readable as delimited text: {exc}") from exc
    if not rows:
        raise DataError(f"split file {path} is empty")
    known = set(data.ids)
    first_id = rows[0][0].strip()
    header = (
        len(rows[0]) == 2
        and (first_id == data.id_column or first_id.lower() == "id")
        and rows[0][1].strip().lower() in {"fold", "split", "set"}
        and (first_id not in known or any(row[0].strip() == first_id for row in rows[1:]))
    )
    duplicates: List[str] = []
    for row in rows[1 if header else 0 :]:
        if len(row) != 2:
            raise DataError(
                f"split file {path} needs two columns: id,fold",
                details={"path": str(path), "row": row},
            )
        entity, fold = row[0].strip(), row[1].strip()
        if entity in mapping and mapping[entity] != fold:
            duplicates.append(entity)
        mapping[entity] = fold
    if duplicates:
        raise DataError(
            f"split file {path} assigns {len(duplicates)} ids to more than one fold",
            remedy=(
                "An id in two folds is not a split. The later row silently won, and the audit "
                "graded only that one."
            ),
            details={"examples": sorted(set(duplicates))[:10]},
        )
    unknown = sorted(set(mapping) - known)
    if unknown:
        raise DataError(
            f"the split file names {len(unknown)} ids that are not in the data",
            remedy="Check that the split file's first column holds the same ids as the data file.",
            details={"examples": unknown[:10]},
        )
    uncovered = sorted(known - set(mapping))
    if uncovered:
        raise DataError(
            f"the split file covers {len(mapping)} of {len(known)} entities, leaving "
            f"{len(uncovered)} unassigned",
            remedy=(
                "Every entity must be in a fold, or the audit would silently grade only the part "
                "the file mentions. Add the missing ids, or drop them from the data file."
            ),
            details={"covered": len(mapping), "entities": len(known), "examples": uncovered[:10]},
        )
    fold_of: Dict[int, str] = {}
    counts: Dict[str, int] = {}
    for i, entity_id in enumerate(data.ids):
        fold = mapping.get(entity_id, assign_module.UNASSIGNED)
        fold_of[i] = fold
        counts[fold] = counts.get(fold, 0) + 1
    assign_module.check_audit_folds(
        data, fold_of, f"split file {path.name}", allow_dropped=allow_dropped
    )
    folds = sorted(
        (name for name in counts if name not in {DROPPED, assign_module.UNASSIGNED}),
        key=assign_module.fold_order,
    )
    stats = [FoldStat(name=name, target=counts[name], count=counts[name], units=0) for name in folds]
    dropped = sorted(i for i, fold in fold_of.items() if fold == DROPPED)
    return Assignment(fold_of=fold_of, folds=folds, stats=stats, dropped=dropped)


def _recorded_source(certificate: Dict[str, Any]) -> Path:
    """The data path a certificate recorded, accepted only if it stays inside the tree.

    A certificate is untrusted input, and verify reads whatever file this names. An
    absolute path, or one climbing out with '..', would let a certificate make verify
    read a file elsewhere on the machine, or verify cleanly against a decoy.
    """
    recorded = (certificate.get("source") or {}).get("path") if isinstance(
        certificate.get("source"), dict
    ) else None
    if not recorded:
        raise DataError(
            "the certificate records no data path, so there is nothing to verify against",
            remedy="Pass --data with the file the split was built from.",
        )
    candidate = Path(str(recorded))
    root = Path.cwd().resolve()
    resolved = candidate.resolve() if candidate.is_absolute() else (root / candidate).resolve()
    if root != resolved and root not in resolved.parents:
        raise DataError(
            f"the certificate points at {recorded!r}, which is outside this directory",
            remedy=(
                "Pass --data explicitly. splitproof will not follow a path chosen by the "
                "certificate out of the working tree, because a certificate is untrusted input."
            ),
            details={"recorded": str(recorded), "working_directory": str(root)},
        )
    return candidate


def write_split(path: Path, data: Dataset, assignment: Assignment, id_column: str) -> None:
    path = Path(path)
    delimiter = "\t" if path.suffix.lower() in {".tsv", ".tab"} else ","
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter=delimiter)
        writer.writerow([id_column, "fold"])
        for entity_id, fold in assignment.to_rows(data):
            writer.writerow([entity_id, fold])
