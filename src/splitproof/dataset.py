from __future__ import annotations

import csv
import datetime as _dt
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .digest import digest
from .errors import DataError
from .isodate import calendar_day
from .policy import Policy


@dataclass
class Dataset:
    ids: List[str]
    columns: Dict[str, List[Optional[str]]]
    path: Optional[Path] = None
    id_column: Optional[str] = None

    def __len__(self) -> int:
        return len(self.ids)

    @property
    def index(self) -> Dict[str, int]:
        return {entity_id: i for i, entity_id in enumerate(self.ids)}

    def column(self, name: str) -> List[Optional[str]]:
        if name not in self.columns:
            raise DataError(
                f"column '{name}' is not present in the data",
                remedy="Check the column names in your policy against the file header.",
                details={"column": name, "available": sorted(self.columns)},
            )
        return self.columns[name]

    def values(self, name: str) -> List[Optional[str]]:
        return self.column(name)

    def dates(self, name: str) -> List[Optional[_dt.date]]:
        out: List[Optional[_dt.date]] = []
        for raw in self.column(name):
            if raw is None or raw == "":
                out.append(None)
                continue
            text = str(raw)
            day = calendar_day(text)
            if day is None:
                raise DataError(
                    f"column '{name}' holds {raw!r}, which is not an ISO date",
                    remedy="Use YYYY-MM-DD, optionally followed by T or a space and a time.",
                    details={"column": name, "value": text},
                )
            out.append(day)
        return out

    def digest_for(self, policy: Policy) -> str:
        relevant: List[str] = [policy.dataset.id_column]
        relevant += [key.column for key in policy.dataset.similarity.values()]
        relevant += list(policy.dataset.groups)
        relevant += list(policy.dataset.dates.values())
        if policy.dataset.label_column:
            relevant.append(policy.dataset.label_column)
        ordered = sorted(dict.fromkeys(relevant))
        absent: List[Optional[str]] = [None] * len(self.ids)
        selected = [self.columns.get(c, absent) for c in ordered]
        rows: List[List[Optional[str]]] = []
        for i, entity_id in enumerate(self.ids):
            row: List[Optional[str]] = [entity_id]
            row.extend(values[i] for values in selected)
            rows.append(row)
        rows.sort(key=lambda row: str(row[0]))
        return digest({"columns": ordered, "rows": rows})


def _normalise(value: Any) -> Optional[str]:
    """Only an empty cell is missing.

    'NA' is North America, neuraminidase, sodium and the Asn-Ala dipeptide. 'None'
    is the unperturbed arm of a Perturb-seq screen. 'Null' is a knockout genotype.
    Treating those as missing silently unconstrains real groups, so splitproof does not.
    """
    if value is None:
        return None
    if type(value).__name__ in {"NAType", "NaTType"}:
        return None
    if isinstance(value, float) and value != value:
        return None
    text = str(value).strip()
    return text or None


def _from_records(records: Sequence[Dict[str, Any]], fieldnames: Sequence[str], id_column: str, path: Optional[Path]) -> Dataset:
    if id_column not in fieldnames:
        raise DataError(
            f"id column '{id_column}' is not in the file header",
            remedy="Set dataset.id to one of the columns listed below.",
            details={"id": id_column, "available": sorted(fieldnames)},
        )
    columns: Dict[str, List[Optional[str]]] = {name: [] for name in fieldnames}
    ids: List[str] = []
    seen: Dict[str, int] = {}
    for row_number, record in enumerate(records, start=2):
        raw_id = _normalise(record.get(id_column))
        if raw_id is None:
            raise DataError(
                f"row {row_number} has an empty id in column '{id_column}'",
                remedy="Every row needs a unique, non-empty id.",
                details={"row": row_number, "id_column": id_column},
            )
        if raw_id in seen:
            raise DataError(
                f"id {raw_id!r} appears on rows {seen[raw_id]} and {row_number}",
                remedy="Ids must be unique. Deduplicate the file, or pick a different id column.",
                details={"id": raw_id, "rows": [seen[raw_id], row_number]},
            )
        seen[raw_id] = row_number
        ids.append(raw_id)
        for name in fieldnames:
            columns[name].append(_normalise(record.get(name)))
    if not ids:
        raise DataError("the dataset has no rows", remedy="Point splitproof at a file with data in it.")
    return Dataset(ids=ids, columns=columns, path=path, id_column=id_column)


def load_delimited(path: Path, id_column: str, delimiter: str) -> Dataset:
    text = Path(path).read_text(encoding="utf-8-sig")
    if "\x00" in text:
        raise DataError(
            f"{path} contains NUL bytes, so it is not valid text data",
            remedy=(
                "The file is probably binary, or truncated mid-write. Check it is the delimited "
                "text file you meant to pass."
            ),
            details={"path": str(path)},
        )
    try:
        reader = csv.DictReader(io.StringIO(text), delimiter=delimiter, strict=True)
        if reader.fieldnames is None:
            raise DataError(f"{path} has no header row")
        fieldnames = [name.strip() for name in reader.fieldnames]
        _refuse_repeated_columns(fieldnames, path)
        records = [_aligned_record(fieldnames, row, path, reader.line_num) for row in reader]
    except csv.Error as exc:
        raise DataError(
            f"{path} is not readable as delimited text: {exc}",
            remedy="Check the delimiter and that the file is not binary.",
            details={"path": str(path), "reason": str(exc)},
        ) from exc
    return _from_records(records, fieldnames, id_column, Path(path))


def _refuse_repeated_columns(fieldnames: Sequence[str], path: Path) -> None:
    seen: Dict[str, int] = {}
    for position, name in enumerate(fieldnames, start=1):
        if name in seen:
            raise DataError(
                f"{path} names column {name!r} twice, at positions {seen[name]} and {position}",
                remedy="Rename one of them. splitproof cannot tell which one a policy means.",
                details={"path": str(path), "column": name, "positions": [seen[name], position]},
            )
        seen[name] = position


def _aligned_record(fieldnames: List[str], row: Dict[Any, Any], path: Path, line: int) -> Dict[str, Any]:
    cells = [value for key, value in row.items() if key is not None]
    extra = row.get(None) or []
    if extra or any(value is None for value in cells):
        found = sum(value is not None for value in cells) + len(extra)
        raise DataError(
            f"{path} line {line} has {found} fields where the header has {len(fieldnames)}, "
            "so its values would land in the wrong columns",
            remedy=(
                "Quote any field that contains the delimiter, or fix the row so it has one value "
                "per header column. An empty value still needs its delimiter."
            ),
            details={"path": str(path), "line": line, "expected": len(fieldnames), "found": found},
        )
    return dict(zip(fieldnames, cells, strict=True))


def load_parquet(path: Path, id_column: str) -> Dataset:
    try:
        import pyarrow.parquet as pq
    except ModuleNotFoundError as exc:
        raise DataError(
            "reading Parquet needs pyarrow",
            remedy="pip install 'splitproof[parquet]', or convert the file to CSV.",
            details={"path": str(path)},
        ) from exc
    table = pq.read_table(path)
    fieldnames = list(table.column_names)
    _refuse_repeated_columns(fieldnames, Path(path))
    records = table.to_pylist()
    return _from_records(records, fieldnames, id_column, Path(path))


def load_fasta(path: Path, id_column: str, sequence_column: str = "sequence") -> Dataset:
    _refuse_repeated_columns([id_column, sequence_column], path)
    records: List[Dict[str, Any]] = []
    current_id: Optional[str] = None
    chunks: List[str] = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8-sig").splitlines(), start=1):
        if line.startswith(";"):
            continue
        if line.strip() and current_id is None and not line.startswith(">"):
            raise DataError(
                f"{path} line {number} holds sequence before any '>' header",
                remedy="Every sequence needs a header line above it, starting with '>'.",
                details={"path": str(path), "line": number},
            )
        if line.startswith(">"):
            if current_id is not None:
                records.append({id_column: current_id, sequence_column: "".join(chunks)})
            current_id = line[1:].strip().split()[0] if line[1:].strip() else ""
            chunks = []
        elif line.strip():
            chunks.append(line.strip())
    if current_id is not None:
        records.append({id_column: current_id, sequence_column: "".join(chunks)})
    if not records:
        raise DataError(f"{path} contains no FASTA records")
    return _from_records(records, [id_column, sequence_column], id_column, Path(path))


def from_table(table: Any, id_column: str) -> Dataset:
    """Load an in-memory DataFrame, Arrow table, AnnData, columnar dict, or record list.

    Uses duck-typing so pandas, Polars, PyArrow, AnnData, and HuggingFace Datasets
    work without adding any required dependency to splitproof.
    """
    if isinstance(table, Dataset):
        if id_column not in table.columns:
            raise DataError(
                f"id column '{id_column}' is not in the dataset",
                remedy="Set dataset.id to one of the available columns.",
                details={"id": id_column, "available": sorted(table.columns)},
            )
        return table
    source = Path("<in-memory>")
    if hasattr(table, "obs") and hasattr(table.obs, "columns"):
        table = table.obs
    if hasattr(table, "to_pylist") and hasattr(table, "column_names"):
        fieldnames = [str(name).strip() for name in table.column_names]
        _refuse_repeated_columns(fieldnames, source)
        return _from_records(table.to_pylist(), fieldnames, id_column, None)
    if hasattr(table, "to_dicts") and hasattr(table, "columns"):
        fieldnames = [str(name).strip() for name in table.columns]
        _refuse_repeated_columns(fieldnames, source)
        return _from_records(table.to_dicts(), fieldnames, id_column, None)
    if hasattr(table, "to_dict") and hasattr(table, "columns"):
        raw_columns = list(table.columns)
        fieldnames = [str(name).strip() for name in raw_columns]
        _refuse_repeated_columns(fieldnames, source)
        raw_records = table.to_dict(orient="records")
        if raw_columns != fieldnames:
            records = [
                {field: row[orig] for orig, field in zip(raw_columns, fieldnames, strict=True)}
                for row in raw_records
            ]
        else:
            records = raw_records
        return _from_records(records, fieldnames, id_column, None)
    if hasattr(table, "column_names") and hasattr(table, "__iter__"):
        fieldnames = [str(name).strip() for name in table.column_names]
        _refuse_repeated_columns(fieldnames, source)
        records = [dict(row) for row in table]
        return _from_records(records, fieldnames, id_column, None)
    if isinstance(table, dict):
        fieldnames = [str(name).strip() for name in table]
        _refuse_repeated_columns(fieldnames, source)
        if not fieldnames:
            raise DataError("the dataset has no columns", remedy="Pass a non-empty table.")
        col_values = [list(values) for values in table.values()]
        lengths = {len(col) for col in col_values}
        if len(lengths) > 1:
            raise DataError(
                "columns in the mapping have different lengths",
                remedy="Every column in a columnar dict must have the same number of rows.",
                details={"lengths": {name: len(col) for name, col in zip(fieldnames, col_values, strict=True)}},
            )
        row_count = next(iter(lengths))
        records = [
            {name: col_values[col_idx][row_idx] for col_idx, name in enumerate(fieldnames)}
            for row_idx in range(row_count)
        ]
        return _from_records(records, fieldnames, id_column, None)
    if isinstance(table, Sequence) and not isinstance(table, (str, bytes)):
        records = []
        fieldnames = []
        seen_fields: set[str] = set()
        for item in table:
            if not isinstance(item, dict):
                raise DataError(
                    f"expected a sequence of row dicts, got {type(item).__name__}",
                    remedy="Pass a DataFrame, a dict of columns, or a list of dicts.",
                )
            records.append(item)
            for key in item:
                name = str(key).strip()
                if name not in seen_fields:
                    seen_fields.add(name)
                    fieldnames.append(name)
        return _from_records(records, fieldnames, id_column, None)
    raise DataError(
        f"unsupported in-memory data type: {type(table).__name__}",
        remedy=(
            "Pass a pandas/Polars DataFrame, PyArrow Table, AnnData, HuggingFace Dataset, "
            "dict of columns, list of dicts, or splitproof.Dataset."
        ),
    )


def load(path: Path, id_column: str) -> Dataset:
    path = Path(path)
    if not path.exists():
        raise DataError(
            f"data file not found: {path}",
            remedy="Check dataset.path in the policy, or pass --data.",
            details={"path": str(path)},
        )
    suffix = path.suffix.lower()
    if suffix in {".csv"}:
        return load_delimited(path, id_column, ",")
    if suffix in {".tsv", ".tab"}:
        return load_delimited(path, id_column, "\t")
    if suffix in {".parquet", ".pq"}:
        return load_parquet(path, id_column)
    if suffix in {".fasta", ".fa", ".faa", ".fna"}:
        return load_fasta(path, id_column)
    raise DataError(
        f"unrecognised data format: {path.suffix or path.name}",
        remedy="splitproof reads .csv, .tsv, .parquet and .fasta.",
        details={"path": str(path)},
    )


def load_for(policy: Policy, override: Optional[Path] = None) -> Dataset:
    target = override or (Path(policy.dataset.path) if policy.dataset.path else None)
    if target is None:
        raise DataError(
            "no data file given",
            remedy="Set dataset.path in the policy, or pass --data.",
        )
    if override is None and policy.source_path is not None and not Path(target).is_absolute():
        candidate = policy.source_path.parent / target
        if candidate.exists():
            target = candidate
    return load(Path(target), policy.dataset.id_column)
