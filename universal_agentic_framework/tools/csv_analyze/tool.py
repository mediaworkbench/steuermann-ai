"""CSV analysis tool — exact aggregates over workspace spreadsheet files (CSV, or JSON
lists of records) using the stdlib."""

import csv
import io
import json
import math
import operator
import os
import re
from collections import Counter
from datetime import datetime
from itertools import islice
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

import structlog
from langchain_core.tools import BaseTool
from pydantic import AliasChoices, BaseModel, ConfigDict, Field

from universal_agentic_framework.tools.vision_utils import _resolve_local_file

logger = structlog.get_logger()

_DEFAULT_WORKSPACE_ROOT = "/tmp/steuermann-ai/chat-workspaces"
_DELIMITERS = ",;\t|"
_NO_DELIMITER = "\x1f"  # for files with a single column
_EXAMPLE_ROWS = 20
_RESULT_CHARS = 6000
_CELL_CHARS = 200
_MAX_GROUPS = 40
_TOP_GROUPS = 25
_BOTTOM_GROUPS = 10


def _workspace_root() -> str:
    return (
        os.environ.get("CHAT_WORKSPACE_ROOT")
        or os.environ.get("CHAT_ATTACHMENTS_ROOT")
        or _DEFAULT_WORKSPACE_ROOT
    )


def _sniff_delimiter(sample: str) -> str:
    try:
        delimiter = csv.Sniffer().sniff(sample, delimiters=_DELIMITERS).delimiter
    except csv.Error:
        delimiter = ","
    # The delimiter has to separate the headers too: a single column of "1,50" has none.
    # Line breaks inside a quoted heading don't end the header.
    header = ""
    for line in sample.splitlines():
        header += line
        if header.strip() and header.count('"') % 2 == 0:
            break
    if delimiter in header:
        return delimiter
    return max(_DELIMITERS, key=header.count) if any(d in header for d in _DELIMITERS) else _NO_DELIMITER


# ── numbers and dates ─────────────────────────────────────────────────────────
# "1.234" is 1234 in a German file and 1.234 in an English one, so the decimal mark is
# decided per column: by the cells that can only be read one way, then by the file.

_CURRENCY = r"(?:[€$£¥]|EUR|USD|GBP|CHF)"
_AFFIXES = re.compile(rf"^{_CURRENCY}\s*|\s*(?:{_CURRENCY}|%)$", re.IGNORECASE)
_SPACED_THOUSANDS = re.compile(r"^[+-]?[1-9]\d{0,2}(?:[ '’]\d{3})+(?:[.,]\d+)?$")
_PLAIN = re.compile(r"^[+-]?(?:\d+(?:[.,]\d*)?|[.,]\d+)$")
_SCIENTIFIC = re.compile(r"^[+-]?\d+(?:\.\d+)?[eE][+-]?\d+$")
_AMBIGUOUS = re.compile(r"^[+-]?[1-9]\d{0,2}[.,]\d{3}$")


def _strip_number(value: str) -> str:
    """The bare number: no currency, percent sign, brackets for negatives or spaced thousands."""
    v = re.sub(r"\s", " ", value).strip().replace("−", "-")
    negative = v.startswith("(") and v.endswith(")")
    if negative:
        v = v[1:-1].strip()
    sign = "-" if v.startswith("-") else ""
    if sign:
        v = v[1:].strip()
    v = _AFFIXES.sub("", _AFFIXES.sub("", v)).strip()
    if v.startswith("-") and not sign:  # "€ -5"
        sign, v = "-", v[1:].strip()
    if _SPACED_THOUSANDS.match(v):
        v = re.sub(r"[ '’]", "", v)
    return ("-" if negative and not sign else sign) + v


def _decimal_mark(number: str) -> Optional[str]:
    """The decimal mark this (stripped) number must be using, or None when it can't tell."""
    for decimal, thousands in ((".", ","), (",", ".")):
        t = re.escape(thousands)
        if re.match(rf"^[+-]?\d{{1,3}}(?:{t}\d{{3}})+{re.escape(decimal)}\d+$", number):
            return decimal  # 1.234,56
        if re.match(rf"^[+-]?\d{{1,3}}(?:{t}\d{{3}}){{2,}}$", number):
            return decimal  # 1.234.567
    if _PLAIN.match(number) and not _AMBIGUOUS.match(number):
        return next((mark for mark in ".," if mark in number), None)  # 12,5
    return None


def _coerce_numeric(value: str, decimal: str = ".") -> Optional[float]:
    """The number in a cell, or None. ``decimal`` only settles cells like "1.234"."""
    v = _strip_number(value)
    if _SCIENTIFIC.match(v):
        return float(v)
    mark = _decimal_mark(v)
    if mark is None:
        if not _PLAIN.match(v):
            return None
        mark = decimal
    v = v.replace("," if mark == "." else ".", "").replace(mark, ".")
    return float(v)


def _dominant_mark(cells: Iterable[str]) -> Optional[str]:
    votes = Counter(filter(None, (_decimal_mark(_strip_number(c)) for c in cells)))
    return votes.most_common(1)[0][0] if votes else None


_DATE_FORMATS = ("%Y-%m-%d", "%d.%m.%Y", "%d.%m.%y", "%Y/%m/%d")


def _parse_date(value: str) -> Optional[datetime]:
    v = value.strip()
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(v, fmt)
        except ValueError:
            continue
    try:
        return datetime.fromisoformat(v).replace(tzinfo=None) if re.match(r"\d{4}-\d{2}-\d{2}[T ]", v) else None
    except ValueError:
        return None


def _read_rows(path: Path, delimiter: str) -> tuple[list[str], list[dict[str, str]]]:
    """Return (headers, rows) where each row is a dict keyed by header."""
    with path.open(newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh, delimiter=delimiter, restval="")
        headers = list(reader.fieldnames or [])
        rows = [{h: row[h] for h in headers} for row in reader]
    return headers, rows


def _json_records(data: object) -> tuple[Optional[list], Optional[str]]:
    """The list of records in a JSON document: a top-level array of objects, or the longest
    array-of-objects value of a top-level object (``{"data": [...], "meta": {...}}``)."""
    def is_records(value: object) -> bool:
        return isinstance(value, list) and any(isinstance(item, dict) for item in value)

    if is_records(data):
        return data, None  # type: ignore[return-value]
    if isinstance(data, dict):
        candidates = [(k, v) for k, v in data.items() if is_records(v)]
        if candidates:
            key, records = max(candidates, key=lambda kv: len(kv[1]))
            return records, str(key)
    return None, None


def _cell(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float, str)):
        return str(value)
    return json.dumps(value, ensure_ascii=False)


def _flatten_record(record: dict, prefix: str = "") -> dict[str, str]:
    """One row per record; nested objects become dotted columns (``address.city``)."""
    row: dict[str, str] = {}
    for key, value in record.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            row.update(_flatten_record(value, f"{name}."))
        else:
            row[name] = _cell(value)
    return row


def _read_json_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    return _json_rows(path.read_text(encoding="utf-8-sig"))


def _json_rows(text: str) -> tuple[list[str], list[dict[str, str]]]:
    """Return (headers, rows) for a JSON list of records, in the same shape as _read_rows."""
    data = json.loads(text)
    records, _key = _json_records(data)
    if records is None:
        raise ValueError("JSON file has no list of records (objects) to analyze.")
    rows = [_flatten_record(r) for r in records if isinstance(r, dict)]
    headers: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for h in row:
            if h not in seen:
                seen.add(h)
                headers.append(h)
    return headers, rows


def _one_line(text: str) -> str:
    return " ".join(text.split())


def _find_column(headers: list[str], column: str) -> Optional[str]:
    """Column lookup ignoring case and line breaks; returns canonical header name or None."""
    for h in headers:
        if _one_line(h).casefold() == _one_line(column).casefold():
            return h
    return None


def column_examples(text: str, *, is_json: bool = False) -> dict[str, str]:
    """The columns of a data file as this tool reads them, each with its first value found
    in the first rows ("" if none). Empty when the text is not a table."""
    text = text.lstrip("\ufeff")
    try:
        if is_json:
            headers, rows = _json_rows(text)
        else:
            reader = csv.DictReader(io.StringIO(text, newline=""), delimiter=_sniff_delimiter(text[:4096]), restval="")
            headers = list(reader.fieldnames or [])
            rows = list(islice(reader, _EXAMPLE_ROWS))
    except (csv.Error, ValueError, RecursionError):
        return {}
    return {
        _one_line(h): next((_one_line(row[h]) for row in rows[:_EXAMPLE_ROWS] if row.get(h, "").strip()), "")
        for h in headers
        if h.strip()
    }


_COMPARISONS = {">": operator.gt, ">=": operator.ge, "<": operator.lt, "<=": operator.le}


_MONTH = re.compile(r"^(?:(?P<year>\d{4})-|[.-])?(?P<month>0?[1-9]|1[0-2])(?:\.(?P<year2>\d{4})|[.-])?$")


def _month_wanted(rows: list[dict[str, str]], column: str, value: str) -> Optional[tuple[int, Optional[int]]]:
    """(month, year or None) when a "contains" filter names part of a date ("2026-02", "02.2026",
    "02.") and the column holds dates. As plain text "02." would also match 02.03.2026."""
    match = _MONTH.match(value.strip())
    if not match:
        return None
    cells = [cell for row in rows if (cell := row.get(column, "").strip())]
    if sum(_parse_date(cell) is not None for cell in cells) * 2 <= len(cells):
        return None
    year = match["year"] or match["year2"]
    return int(match["month"]), int(year) if year else None


def _filter_rows(rows: list[dict[str, str]], column: str, op: str, value: str, decimal: str) -> list[dict[str, str]]:
    """The rows whose cell matches; ValueError when the operator can't be applied."""
    op = op.strip().lower()
    wanted = value.strip()
    if op == "contains":
        if wanted_month := _month_wanted(rows, column, wanted):
            month, year = wanted_month
            dated = [(r, _parse_date(r.get(column, ""))) for r in rows]
            return [r for r, d in dated if d and d.month == month and year in (None, d.year)]
        return [r for r in rows if wanted.casefold() in r.get(column, "").casefold()]

    wanted_date = _parse_date(wanted)
    wanted_num = _coerce_numeric(wanted, decimal)

    if op in ("=", "==", "!="):
        def equal(cell: str) -> bool:
            if cell.strip().casefold() == wanted.casefold():
                return True
            if wanted_date is not None:
                return _parse_date(cell) == wanted_date
            return wanted_num is not None and _coerce_numeric(cell, decimal) == wanted_num

        return [r for r in rows if equal(r.get(column, "")) == (op != "!=")]

    compare = _COMPARISONS.get(op)
    if compare is None:
        raise ValueError(f"Unknown filter_op '{op}'. Valid: == != > >= < <= contains.")
    if wanted_date is None and wanted_num is None:
        raise ValueError(f"'{value}' is neither a number nor a date (YYYY-MM-DD or DD.MM.YYYY), so '{op}' can't be used.")
    read = _parse_date if wanted_date is not None else (lambda cell: _coerce_numeric(cell, decimal))
    target = wanted_date if wanted_date is not None else wanted_num
    parsed = [(r, read(r.get(column, ""))) for r in rows]
    if rows and all(cell is None for _, cell in parsed):
        kind = "dates (YYYY-MM-DD or DD.MM.YYYY)" if wanted_date is not None else "numbers"
        raise ValueError(f"Column '{column}' contains no {kind} to compare with '{value}'.")
    return [r for r, cell in parsed if cell is not None and compare(cell, target)]


def _format_rows(headers: list[str], rows: list[dict[str, str]]) -> str:
    if not rows:
        return "(no rows)"
    rows = [{h: _clip(str(r.get(h, "")), _CELL_CHARS) for h in headers} for r in rows]
    col_widths = {h: max(len(h), max((len(r[h]) for r in rows), default=0)) for h in headers}
    sep = " | "
    header_line = sep.join(h.ljust(col_widths[h]) for h in headers)
    divider = "-+-".join("-" * col_widths[h] for h in headers)
    data_lines = [sep.join(str(r.get(h, "")).ljust(col_widths[h]) for h in headers) for r in rows]
    return "\n".join([header_line, divider] + _fitting(data_lines, "rows"))


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _fitting(lines: list[str], what: str) -> list[str]:
    """The first lines that fit into one result, and a note how many are missing."""
    size = 0
    for i, line in enumerate(lines):
        size += len(line) + 1
        if size > _RESULT_CHARS and i > 0:
            return lines[:i] + [f"({len(lines) - i} more {what} not shown)"]
    return lines


def _group_lines(groups: dict[str, float], text: Callable[[float], str], *, by_name: bool) -> list[str]:
    """One line per group. With many groups those with the highest and lowest values, since a
    list cut off by name would hide them."""
    if by_name or len(groups) <= _MAX_GROUPS:
        return _fitting([f"  {key}: {text(groups[key])}" for key in sorted(groups)], "groups")
    ranked = [f"  {key}: {text(value)}" for key, value in sorted(groups.items(), key=lambda kv: -kv[1])]
    return [
        f"{len(ranked)} groups. The {_TOP_GROUPS} highest:", *ranked[:_TOP_GROUPS],
        f"The {_BOTTOM_GROUPS} lowest:", *ranked[-_BOTTOM_GROUPS:],
        f"({len(ranked) - _TOP_GROUPS - _BOTTOM_GROUPS} groups in between not shown)",
    ]


_PERIODS = {"month": "%Y-%m", "year": "%Y"}


def _mean(nums: list[float]) -> float:
    return math.fsum(nums) / len(nums)


_AGGREGATIONS: dict[str, Callable[[list[float]], float]] = {
    "sum": math.fsum, "mean": _mean, "average": _mean, "avg": _mean, "min": min, "max": max,
}


class CsvCondition(BaseModel):
    """One condition of 'filters'. Small models also write the names of the single filter fields."""

    model_config = ConfigDict(coerce_numbers_to_str=True)

    column: str = Field(description="Column to compare.", validation_alias=AliasChoices("column", "filter_column"))
    op: str = Field(description="== != > >= < <= contains", validation_alias=AliasChoices("op", "filter_op", "operator"))
    value: str = Field(description="Number, text or date, as in 'filter_value'.", validation_alias=AliasChoices("value", "filter_value"))


def _matching_rows(
    headers: list[str], rows: list[dict[str, str]], conditions: list[CsvCondition], decimal_of: Callable[[str], str]
) -> tuple[list[dict[str, str]], str]:
    """The rows that meet all conditions, and the conditions in words. ValueError when one can't
    be applied. Two values a cell can't have at once ("== Ost" and "== West") are alternatives."""
    alternatives: dict[Any, tuple[set[int], list[str]]] = {}
    for number, condition in enumerate(conditions):
        column = _find_column(headers, condition.column)
        if not column:
            raise ValueError(f"Column '{condition.column}' not found. Available: {', '.join(headers)}")
        op, value = condition.op.strip().lower(), condition.value
        matching = _filter_rows(rows, column, op, value, decimal_of(column))
        words, key = f"{column} {condition.op} '{value}'", number
        if op in ("=", "=="):
            key = (column, "==")
        elif op == "contains" and (wanted_month := _month_wanted(rows, column, value)):
            month, year = wanted_month
            words, key = f"{column} in month {month}" + (f" of {year}" if year else " of any year"), (column, "month")
        found, texts = alternatives.setdefault(key, (set(), []))
        found.update(id(row) for row in matching)
        if words not in texts:
            texts.append(words)
    described = " and ".join(
        f"({' or '.join(texts)})" if len(texts) > 1 < len(alternatives) else " or ".join(texts)
        for _, texts in alternatives.values()
    )
    return [row for row in rows if all(id(row) in found for found, _ in alternatives.values())], described


class CsvAnalyzeInput(BaseModel):
    model_config = ConfigDict(coerce_numbers_to_str=True)

    file_path: str = Field(description="Absolute path to the CSV or JSON workspace document.")
    operation: str = Field(
        description=(
            "Operation to perform: summary | aggregate | filter | sort | head | tail | unique | value_counts. "
            "Use 'summary' for an overview; 'aggregate' for sum/mean/min/max/count; "
            "'filter' to find rows matching a condition; 'sort' for the rows with the highest values in 'column' first; 'head'/'tail' for first/last rows; "
            "'unique'/'value_counts' for distinct values in a column."
        )
    )
    column: Optional[str] = Field(default=None, description="Column name (required for aggregate, filter, sort, unique, value_counts).")
    aggregation: Optional[str] = Field(default=None, description="Aggregation function: sum | mean | min | max | count (used with 'aggregate' operation). To compare groups ('who bought the most or least?', 'weakest region') use sum with 'group_by'; min and max look at single rows only.")
    group_by: Optional[str] = Field(default=None, description="Optional column to group by when using 'aggregate'.")
    period: Optional[str] = Field(default=None, description="month | year: when 'group_by' is a date column, combine its dates by month or year.")
    filter_column: Optional[str] = Field(default=None, description="Column the filter looks at (default: 'column').")
    filter_op: Optional[str] = Field(default=None, description="Filter operator: == != > >= < <= contains. Works with every operation, e.g. aggregate only the matching rows.")
    filter_value: Optional[str] = Field(default=None, description="Number, text or date (YYYY-MM-DD or DD.MM.YYYY) to compare 'filter_column' with. For a month use 'contains' with '2026-02', or '-02-' for any year.")
    filters: Optional[list[CsvCondition]] = Field(default=None, description="Instead of the three filter fields when rows must meet several conditions at once, e.g. [{\"column\": \"City\", \"op\": \"==\", \"value\": \"Bonn\"}, {\"column\": \"Price\", \"op\": \">\", \"value\": \"100\"}], or a range (>= and <= on the same column).")
    ascending: bool = Field(default=False, description="With 'sort': lowest or earliest first.")
    limit: int = Field(default=20, description="Maximum number of rows to return for filter/sort/head/tail/value_counts.")


class CsvAnalyzeTool(BaseTool):
    """Analyze a CSV (or JSON list-of-records) workspace document — exact aggregates over all rows."""

    name: str = "csv_analyze_tool"
    description: str = (
        "Analyze a CSV spreadsheet or a JSON data file (a list of records) from the workspace. "
        "JSON records become rows and their fields columns (nested fields as a.b). "
        "Supported operations: summary (row count, columns, types), "
        "aggregate (sum / total / average / mean / min / max / count) over a column, "
        "with optional group by; filter rows by one or several conditions on numbers, texts or dates (also combined with the "
        "other operations, e.g. the sum of all rows since a date); "
        "sort; head / tail (first / last rows); unique values; value_counts. "
        "Use this when the user asks to sum, total, average, count rows, "
        "how many rows, group by, filter a spreadsheet or CSV column. "
        "Trigger phrases: sum column, total amount, average price, count rows, "
        "how many entries, group by category, filter where, show first rows, "
        "Summe, Durchschnitt, Mittelwert, wie viele Zeilen, Spalte auswerten, "
        "CSV auswerten, Tabelle auswerten, gruppieren, filtern, nach Spalte."
    )
    args_schema: type[BaseModel] = CsvAnalyzeInput

    workspace_base_dir: str = Field(default_factory=_workspace_root)

    def _run(
        self,
        file_path: str,
        operation: str,
        column: Optional[str] = None,
        aggregation: Optional[str] = None,
        group_by: Optional[str] = None,
        period: Optional[str] = None,
        filter_column: Optional[str] = None,
        filter_op: Optional[str] = None,
        filter_value: Optional[str] = None,
        filters: Optional[list[Any]] = None,
        ascending: bool = False,
        limit: int = 20,
        **kwargs,
    ) -> str:
        try:
            path = _resolve_local_file(file_path, self.workspace_base_dir)
        except (ValueError, FileNotFoundError) as exc:
            return f"Error: {exc}"

        file_mark = "."  # how to read "1.234" when its column doesn't tell
        if path.suffix.lower() == ".json":
            try:
                headers, rows = _read_json_rows(path)
            except Exception as exc:
                return f"Error parsing JSON: {exc}"
            if not headers:
                return "Error: JSON records have no fields."
        else:
            try:
                sample = path.read_text(encoding="utf-8-sig", errors="replace")[:4096]
            except OSError as exc:
                return f"Error reading file: {exc}"

            delimiter = _sniff_delimiter(sample)

            try:
                headers, rows = _read_rows(path, delimiter)
            except Exception as exc:
                return f"Error parsing CSV: {exc}"

            if not headers:
                return "Error: CSV has no headers."
            # Semicolon files come from a locale where the comma is the decimal mark.
            file_mark = _dominant_mark(c for row in rows for c in row.values()) or (
                "," if delimiter == ";" else "."
            )

        def decimal_of(name: str) -> str:
            return _dominant_mark(row.get(name, "") for row in all_rows) or file_mark

        op = operation.strip().lower()
        if op in _AGGREGATIONS or op == "count":  # models also write operation="count"
            op, aggregation = "aggregate", op
        if op == "sort" and group_by:  # ranks the groups, not the rows
            op = "aggregate"
        all_rows = rows

        note = ""
        conditions = [CsvCondition.model_validate(condition) for condition in filters or []]
        if filter_op or filter_value is not None or (op == "filter" and not conditions):
            if not (filter_column or column):
                return "Error: 'column' is required for filter operation."
            if not filter_op:
                return "Error: 'filter_op' is required for filter operation (== != > >= < <= contains)."
            if filter_value is None:
                return "Error: 'filter_value' is required for filter operation."
            conditions.append(CsvCondition(column=filter_column or column, op=filter_op, value=filter_value))
        if conditions:
            try:
                rows, described = _matching_rows(headers, all_rows, conditions, decimal_of)
            except ValueError as exc:
                return f"Error: {exc}"
            note = f"Filter: {described} → {len(rows)} matching rows"

        if op == "filter":
            return f"{note} (showing up to {limit})\n" + _format_rows(headers, rows[:limit])
        result = self._apply(op, operation, headers, rows, column, aggregation, group_by, period, ascending, limit, decimal_of)
        return f"{note}\n{result}" if note else result

    def _apply(
        self,
        op: str,
        operation: str,
        headers: list[str],
        rows: list[dict[str, str]],
        column: Optional[str],
        aggregation: Optional[str],
        group_by: Optional[str],
        period: Optional[str],
        ascending: bool,
        limit: int,
        decimal_of: Callable[[str], str],
    ) -> str:
        if op == "summary":
            return self._op_summary(headers, rows, decimal_of)
        if op == "aggregate":
            return self._op_aggregate(headers, rows, column, aggregation, group_by, period, decimal_of)
        if op == "sort":
            return self._op_sort(headers, rows, column, ascending, limit, decimal_of)
        if op == "head":
            return _format_rows(headers, rows[:limit])
        if op == "tail":
            return _format_rows(headers, rows[-limit:])
        if op == "unique":
            return self._op_unique(headers, rows, column)
        if op == "value_counts":
            return self._op_value_counts(headers, rows, column, limit)
        return f"Error: Unknown operation '{operation}'. Valid: summary, aggregate, filter, sort, head, tail, unique, value_counts."

    async def _arun(
        self,
        file_path: str,
        operation: str,
        column: Optional[str] = None,
        aggregation: Optional[str] = None,
        group_by: Optional[str] = None,
        period: Optional[str] = None,
        filter_column: Optional[str] = None,
        filter_op: Optional[str] = None,
        filter_value: Optional[str] = None,
        filters: Optional[list[Any]] = None,
        ascending: bool = False,
        limit: int = 20,
        **kwargs,
    ) -> str:
        return self._run(
            file_path=file_path,
            operation=operation,
            column=column,
            aggregation=aggregation,
            group_by=group_by,
            period=period,
            filter_column=filter_column,
            filter_op=filter_op,
            filter_value=filter_value,
            filters=filters,
            ascending=ascending,
            limit=limit,
        )

    # ── operations ──────────────────────────────────────────────────────────

    def _op_summary(self, headers: list[str], rows: list[dict], decimal_of: Callable[[str], str]) -> str:
        lines = [
            f"Rows: {len(rows)}",
            f"Columns ({len(headers)}): {', '.join(headers)}",
            "",
            "Column types (inferred):",
        ]
        for h in headers:
            values = [row.get(h, "") for row in rows if row.get(h, "").strip()]
            decimal = decimal_of(h)
            numeric_count = sum(1 for v in values if _coerce_numeric(v, decimal) is not None)
            pct = (numeric_count / len(values) * 100) if values else 0
            col_type = "numeric" if pct >= 80 else "text"
            lines.append(f"  {h}: {col_type} ({numeric_count}/{len(values)} numeric values)")
        return "\n".join(_fitting(lines, "columns"))

    def _op_aggregate(
        self,
        headers: list[str],
        rows: list[dict],
        column: Optional[str],
        aggregation: Optional[str],
        group_by: Optional[str],
        period: Optional[str],
        decimal_of: Callable[[str], str],
    ) -> str:
        agg = (aggregation or "sum").strip().lower()
        if not column and agg == "count":
            if not group_by:
                return f"count: {len(rows)} rows"
            column = group_by
        if not column:
            return "Error: 'column' is required for aggregate operation."
        canonical = _find_column(headers, column)
        if not canonical:
            return f"Error: Column '{column}' not found. Available: {', '.join(headers)}"
        if agg not in _AGGREGATIONS and agg != "count":
            return f"Error: Unknown aggregation '{aggregation}'. Valid: sum, mean, min, max, count."

        decimal = decimal_of(canonical)
        cells = [row.get(canonical, "").strip() for row in rows]
        skipped = [c for c in cells if c and _coerce_numeric(c, decimal) is None]
        skipped_note = (
            f"\nNot included: {len(skipped)} of {sum(1 for c in cells if c)} values are not numbers "
            f"(e.g. {skipped[0]!r})."
            if skipped else ""
        )

        if group_by:
            gb_canonical = _find_column(headers, group_by)
            if not gb_canonical:
                return f"Error: group_by column '{group_by}' not found. Available: {', '.join(headers)}"
            date_format = _PERIODS.get((period or "").strip().lower())
            if period and not date_format:
                return f"Error: Unknown period '{period}'. Valid: month, year."
            undated = 0
            by = f"{gb_canonical} ({period.strip().lower()})" if period else gb_canonical
            # count tracks non-empty strings per group; numeric_groups tracks parseable floats.
            group_counts: dict[str, int] = {}
            numeric_groups: dict[str, list[float]] = {}
            for row in rows:
                key = row.get(gb_canonical, "").strip()
                if date_format:
                    date = _parse_date(key)
                    if date is None:
                        undated += 1
                        continue
                    key = date.strftime(date_format)
                cell = row.get(canonical, "")
                if cell.strip():
                    group_counts[key] = group_counts.get(key, 0) + 1
                num = _coerce_numeric(cell, decimal)
                if num is not None:
                    numeric_groups.setdefault(key, []).append(num)
            if date_format:
                if undated == len(rows):
                    return f"Error: Column '{gb_canonical}' contains no dates (YYYY-MM-DD or DD.MM.YYYY)."
                if undated:
                    skipped_note += f"\nNot included: {undated} rows without a date in '{gb_canonical}'."
            if agg == "count":
                if not group_counts:
                    return f"No non-empty values found in column '{canonical}'."
                lines = _group_lines(group_counts, str, by_name=bool(date_format))
                undated_note = f"\nNot included: {undated} rows without a date." if undated else ""
                return "\n".join([f"count({canonical}) group by {by}", *lines]) + undated_note
            if not numeric_groups:
                return self._no_numbers(headers, rows, canonical, decimal_of)
            values = {key: _AGGREGATIONS[agg](nums) for key, nums in numeric_groups.items()}
            lines = _group_lines(values, self._number, by_name=bool(date_format))
            if agg in ("min", "max"):  # "who spent the least?" is about totals, not single rows
                totals = sorted(((math.fsum(nums), key) for key, nums in numeric_groups.items()), reverse=True)
                (high, first), (low, last) = totals[0], totals[-1]
                lines.append(
                    f"These are single rows. By total: highest {first} ({self._number(high)}), "
                    f"lowest {last} ({self._number(low)})."
                )
            return "\n".join([f"Aggregation: {agg}({canonical}) group by {by}", *lines]) + skipped_note

        # No group_by
        if agg == "count":
            non_empty = sum(1 for row in rows if row.get(canonical, "").strip())
            return f"count({canonical}): {non_empty}"
        vals = [_coerce_numeric(c, decimal) for c in cells]
        nums = [v for v in vals if v is not None]
        if not nums:
            return self._no_numbers(headers, rows, canonical, decimal_of)
        value = _AGGREGATIONS[agg](nums)
        found_in = ""
        if agg in ("min", "max"):  # "which order was the largest?" asks for the row
            matches = [row for row, v in zip(rows, vals) if v == value]
            found_in = f"\nFound in {len(matches)} row(s):\n{_format_rows(headers, matches[:5])}"
        return f"{agg}({canonical}): {self._number(value)}{skipped_note}{found_in}"

    def _no_numbers(
        self, headers: list[str], rows: list[dict], column: str, decimal_of: Callable[[str], str]
    ) -> str:
        if not rows:
            return f"No values in column '{column}': no row matches."
        numeric = []
        for h in headers:
            decimal = decimal_of(h)  # reads the whole column
            if any(_coerce_numeric(r.get(h, ""), decimal) is not None for r in rows):
                numeric.append(h)
        return f"Error: Column '{column}' contains no numbers. Columns with numbers: {', '.join(numeric) or 'none'}."

    @staticmethod
    def _number(value: float) -> str:
        text = f"{value:.6f}".rstrip("0").rstrip(".")
        return "0" if text == "-0" else text

    def _op_sort(
        self,
        headers: list[str],
        rows: list[dict],
        column: Optional[str],
        ascending: bool,
        limit: int,
        decimal_of: Callable[[str], str],
    ) -> str:
        if not column:
            return "Error: 'column' is required for sort operation."
        canonical = _find_column(headers, column)
        if not canonical:
            return f"Error: Column '{column}' not found. Available: {', '.join(headers)}"
        decimal = decimal_of(canonical)
        filled = [r for r in rows if r.get(canonical, "").strip()]
        # Numbers or dates when most values are such, else text; other values are left out.
        for read in (lambda c: _coerce_numeric(c, decimal), _parse_date, str.casefold):
            keyed = [(value, r) for r in filled if (value := read(r[canonical].strip())) is not None]
            if len(keyed) * 2 > len(filled):
                break
        ordered = [r for _, r in sorted(keyed, key=lambda pair: pair[0], reverse=not ascending)]
        order = "lowest" if ascending else "highest"
        left_out = f", {len(rows) - len(ordered)} rows without a usable value left out" if len(ordered) < len(rows) else ""
        return (
            f"Sorted by {canonical}, {order} first ({min(limit, len(ordered))} of {len(ordered)} rows{left_out}):\n"
            + _format_rows(headers, ordered[:limit])
        )

    def _op_unique(self, headers: list[str], rows: list[dict], column: Optional[str]) -> str:
        if not column:
            return "Error: 'column' is required for unique operation."
        canonical = _find_column(headers, column)
        if not canonical:
            return f"Error: Column '{column}' not found. Available: {', '.join(headers)}"
        seen: dict[str, int] = {}
        for row in rows:
            v = row.get(canonical, "").strip()
            seen[v] = seen.get(v, 0) + 1
        values = sorted(seen)
        return f"Unique values in '{canonical}' ({len(values)} distinct):\n" + "\n".join(_fitting(values, "values"))

    def _op_value_counts(
        self, headers: list[str], rows: list[dict], column: Optional[str], limit: int
    ) -> str:
        if not column:
            return "Error: 'column' is required for value_counts operation."
        canonical = _find_column(headers, column)
        if not canonical:
            return f"Error: Column '{column}' not found. Available: {', '.join(headers)}"
        counts: dict[str, int] = {}
        for row in rows:
            v = row.get(canonical, "").strip()
            counts[v] = counts.get(v, 0) + 1
        sorted_counts = sorted(counts.items(), key=lambda x: -x[1])[:limit]
        lines = [f"Value counts for '{canonical}' (top {len(sorted_counts)} of {len(counts)}):"]
        for val, cnt in sorted_counts:
            lines.append(f"  {_clip(val, _CELL_CHARS)!r}: {cnt}")
        return "\n".join(lines)
