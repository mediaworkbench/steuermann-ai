"""Tests for csv_analyze_tool."""

import os
import time
from pathlib import Path

import pytest

from universal_agentic_framework.tools.csv_analyze.tool import (
    CsvAnalyzeInput,
    CsvAnalyzeTool,
    _coerce_numeric,
    _sniff_delimiter,
    _find_column,
)


# ── Helpers ────────────────────────────────────────────────────────────────────


class TestCoerceNumeric:
    def test_plain_integer(self):
        assert _coerce_numeric("42") == 42.0

    def test_plain_float(self):
        assert _coerce_numeric("3.14") == pytest.approx(3.14)

    def test_en_thousands(self):
        assert _coerce_numeric("1,234.56") == pytest.approx(1234.56)

    def test_de_thousands(self):
        assert _coerce_numeric("1.234,56") == pytest.approx(1234.56)

    def test_de_comma_decimal_no_thousands(self):
        assert _coerce_numeric("99,50") == pytest.approx(99.50)

    def test_euro_prefix(self):
        assert _coerce_numeric("€ 1.234,56") == pytest.approx(1234.56)

    def test_dollar_prefix(self):
        assert _coerce_numeric("$1,000.00") == pytest.approx(1000.0)

    def test_negative(self):
        assert _coerce_numeric("-42.5") == pytest.approx(-42.5)

    def test_non_numeric(self):
        assert _coerce_numeric("hello") is None

    def test_empty(self):
        assert _coerce_numeric("") is None


class TestSniffDelimiter:
    def test_comma(self):
        sample = "name,age,city\nAlice,30,Berlin"
        assert _sniff_delimiter(sample) == ","

    def test_semicolon_de(self):
        sample = "name;age;city\nAlice;30;Berlin"
        assert _sniff_delimiter(sample) == ";"

    def test_tab(self):
        sample = "name\tage\tcity\nAlice\t30\tBerlin"
        assert _sniff_delimiter(sample) == "\t"


class TestFindColumn:
    def test_exact_match(self):
        assert _find_column(["name", "age"], "age") == "age"

    def test_case_insensitive(self):
        assert _find_column(["Name", "Age"], "name") == "Name"

    def test_not_found(self):
        assert _find_column(["name", "age"], "city") is None

    def test_strip_whitespace(self):
        assert _find_column([" amount "], " amount ") == " amount "


# ── Tool integration ───────────────────────────────────────────────────────────


@pytest.fixture
def csv_dir(tmp_path):
    return tmp_path


@pytest.fixture
def tool(csv_dir):
    t = CsvAnalyzeTool()
    t.workspace_base_dir = str(csv_dir)
    return t


def _write_csv(directory: Path, name: str, content: str) -> str:
    p = directory / name
    p.write_text(content, encoding="utf-8")
    return str(p)


class TestSummaryOperation:
    def test_basic_summary(self, tool, csv_dir):
        path = _write_csv(csv_dir, "data.csv", "name,amount\nAlice,100\nBob,200\nCarol,300\n")
        result = tool._run(file_path=path, operation="summary")
        assert "Rows: 3" in result
        assert "Columns (2)" in result
        assert "name" in result
        assert "amount" in result

    def test_numeric_column_detected(self, tool, csv_dir):
        path = _write_csv(csv_dir, "nums.csv", "x,y\n1,a\n2,b\n3,c\n")
        result = tool._run(file_path=path, operation="summary")
        assert "numeric" in result.lower()

    def test_empty_csv_no_crash(self, tool, csv_dir):
        path = _write_csv(csv_dir, "empty.csv", "col1,col2\n")
        result = tool._run(file_path=path, operation="summary")
        assert "Rows: 0" in result


class TestAggregateOperation:
    def test_sum(self, tool, csv_dir):
        path = _write_csv(csv_dir, "agg.csv", "item,price\nA,10\nB,20\nC,30\n")
        result = tool._run(file_path=path, operation="aggregate", column="price", aggregation="sum")
        assert "60" in result

    def test_mean(self, tool, csv_dir):
        path = _write_csv(csv_dir, "mean.csv", "x\n10\n20\n30\n")
        result = tool._run(file_path=path, operation="aggregate", column="x", aggregation="mean")
        assert "20" in result

    def test_min_max(self, tool, csv_dir):
        path = _write_csv(csv_dir, "minmax.csv", "v\n5\n1\n9\n3\n")
        assert "1" in tool._run(file_path=path, operation="aggregate", column="v", aggregation="min")
        assert "9" in tool._run(file_path=path, operation="aggregate", column="v", aggregation="max")

    def test_count(self, tool, csv_dir):
        path = _write_csv(csv_dir, "cnt.csv", "v\n1\n2\n\n4\n")
        result = tool._run(file_path=path, operation="aggregate", column="v", aggregation="count")
        assert "3" in result

    def test_group_by(self, tool, csv_dir):
        path = _write_csv(csv_dir, "grp.csv", "cat,val\nA,10\nB,5\nA,20\nB,15\n")
        result = tool._run(file_path=path, operation="aggregate", column="val", aggregation="sum", group_by="cat")
        assert "30" in result  # A sum
        assert "20" in result  # B sum

    def test_missing_column_error(self, tool, csv_dir):
        path = _write_csv(csv_dir, "err.csv", "x\n1\n")
        result = tool._run(file_path=path, operation="aggregate", column="nonexistent", aggregation="sum")
        assert result.startswith("Error:")

    def test_no_numeric_values(self, tool, csv_dir):
        path = _write_csv(csv_dir, "text.csv", "name\nAlice\nBob\n")
        result = tool._run(file_path=path, operation="aggregate", column="name", aggregation="sum")
        assert "contains no numbers" in result

    def test_de_formatted_numbers(self, tool, csv_dir):
        path = _write_csv(csv_dir, "de.csv", "betrag\n1.234,56\n2.000,00\n")
        result = tool._run(file_path=path, operation="aggregate", column="betrag", aggregation="sum")
        assert "3234" in result.replace(",", "").replace(".", "")


class TestFilterOperation:
    def test_equals_string(self, tool, csv_dir):
        path = _write_csv(csv_dir, "fil.csv", "name,age\nAlice,30\nBob,25\nAlice,35\n")
        result = tool._run(file_path=path, operation="filter", column="name", filter_op="==", filter_value="Alice")
        assert "Alice" in result
        assert "2 matching rows" in result

    def test_greater_than(self, tool, csv_dir):
        path = _write_csv(csv_dir, "gt.csv", "score\n10\n80\n50\n90\n")
        result = tool._run(file_path=path, operation="filter", column="score", filter_op=">", filter_value="60")
        assert "2 matching rows" in result

    def test_contains(self, tool, csv_dir):
        path = _write_csv(csv_dir, "cont.csv", "desc\nfoo bar\nbaz\nfoo qux\n")
        result = tool._run(file_path=path, operation="filter", column="desc", filter_op="contains", filter_value="foo")
        assert "2 matching rows" in result

    def test_limit_respected(self, tool, csv_dir):
        rows = "\n".join(f"row{i},{i}" for i in range(100))
        path = _write_csv(csv_dir, "big.csv", f"name,val\n{rows}\n")
        result = tool._run(file_path=path, operation="filter", column="val", filter_op=">", filter_value="-1", limit=5)
        assert "showing up to 5" in result


class TestHeadTailOperation:
    def test_head(self, tool, csv_dir):
        path = _write_csv(csv_dir, "ht.csv", "x\n1\n2\n3\n4\n5\n")
        result = tool._run(file_path=path, operation="head", limit=3)
        assert "1" in result
        assert "4" not in result

    def test_tail(self, tool, csv_dir):
        path = _write_csv(csv_dir, "ht2.csv", "x\n1\n2\n3\n4\n5\n")
        result = tool._run(file_path=path, operation="tail", limit=2)
        assert "5" in result
        assert "1" not in result


class TestUniqueValueCounts:
    def test_unique(self, tool, csv_dir):
        path = _write_csv(csv_dir, "uniq.csv", "cat\nA\nB\nA\nC\nB\nA\n")
        result = tool._run(file_path=path, operation="unique", column="cat")
        assert "3 distinct" in result

    def test_value_counts(self, tool, csv_dir):
        path = _write_csv(csv_dir, "vc.csv", "cat\nA\nB\nA\nC\nB\nA\n")
        result = tool._run(file_path=path, operation="value_counts", column="cat")
        assert "'A': 3" in result


class TestDelimiterDetection:
    def test_semicolon_de_csv(self, tool, csv_dir):
        path = _write_csv(csv_dir, "de.csv", "Name;Betrag;Stadt\nAlice;1234;Berlin\nBob;5678;München\n")
        result = tool._run(file_path=path, operation="aggregate", column="Betrag", aggregation="sum")
        assert "6912" in result

    def test_quoted_field_with_embedded_comma(self, tool, csv_dir):
        content = 'name,description\nAlice,"hello, world"\nBob,plain\n'
        path = _write_csv(csv_dir, "quoted.csv", content)
        result = tool._run(file_path=path, operation="summary")
        assert "Rows: 2" in result


class TestPathConfinement:
    def test_path_outside_base_dir_rejected(self, tool, tmp_path):
        outside = tmp_path.parent / "evil.csv"
        outside.write_text("x\n1\n", encoding="utf-8")
        result = tool._run(file_path=str(outside), operation="summary")
        assert result.startswith("Error:")
        assert "outside" in result.lower()

    def test_traversal_rejected(self, tool, csv_dir):
        result = tool._run(file_path=str(csv_dir / ".." / "etc" / "passwd"), operation="summary")
        assert result.startswith("Error:")

    def test_missing_file_returns_error(self, tool, csv_dir):
        result = tool._run(file_path=str(csv_dir / "nonexistent.csv"), operation="summary")
        assert result.startswith("Error:")


class TestMalformedInput:
    def test_unknown_operation(self, tool, csv_dir):
        path = _write_csv(csv_dir, "x.csv", "a\n1\n")
        result = tool._run(file_path=path, operation="bogus")
        assert result.startswith("Error:")

    def test_aggregate_without_column(self, tool, csv_dir):
        path = _write_csv(csv_dir, "x.csv", "a\n1\n")
        result = tool._run(file_path=path, operation="aggregate")
        assert result.startswith("Error:")

    def test_filter_without_op(self, tool, csv_dir):
        path = _write_csv(csv_dir, "x.csv", "a\n1\n")
        result = tool._run(file_path=path, operation="filter", column="a")
        assert result.startswith("Error:")


# ── JSON list-of-records files ─────────────────────────────────────────────────


class TestJsonRecords:
    def _write_json(self, directory: Path, name: str, data) -> str:
        import json

        p = directory / name
        p.write_text(json.dumps(data), encoding="utf-8")
        return str(p)

    def test_records_under_a_key_with_sibling_meta(self, tool, csv_dir):
        data = {
            "data": [{"date": f"2026-10-{d:02d}", "grams": d * 10} for d in range(1, 18)],
            "meta": {"exported_at": "2026-10-18T15:03:39Z"},
        }
        path = self._write_json(csv_dir, "export.json", data)
        assert "Rows: 17" in tool._run(file_path=path, operation="summary")
        tail = tool._run(file_path=path, operation="tail", limit=1)
        assert "2026-10-17" in tail and "170" in tail
        assert tool._run(file_path=path, operation="aggregate", column="grams", aggregation="sum") == "sum(grams): 1530"

    def test_top_level_array_with_nested_fields(self, tool, csv_dir):
        data = [
            {"name": "a", "address": {"city": "Berlin"}, "amount": 1.5},
            {"name": "b", "address": {"city": "Hamburg"}, "amount": 2.5},
            {"name": "c", "address": {"city": "Berlin"}, "amount": 4},
        ]
        path = self._write_json(csv_dir, "people.json", data)
        out = tool._run(
            file_path=path, operation="aggregate", column="amount", aggregation="sum", group_by="address.city"
        )
        assert "Berlin: 5.5" in out
        assert "Hamburg: 2.5" in out

    def test_json_without_records_is_a_clear_error(self, tool, csv_dir):
        path = self._write_json(csv_dir, "config.json", {"debug": True, "level": 3})
        assert tool._run(file_path=path, operation="summary").startswith("Error parsing JSON")

    def test_malformed_json_is_a_clear_error(self, tool, csv_dir):
        p = csv_dir / "broken.json"
        p.write_text('{"data": [{"a": 1}', encoding="utf-8")
        assert tool._run(file_path=str(p), operation="summary").startswith("Error parsing JSON")


class TestRealWorldFiles:
    """Numbers as Excel and online banking write them, incomplete rows, dates."""

    @pytest.mark.parametrize(
        "content, column, expected",
        [
            ("Stadt;Einwohner\nBerlin;3.677.472\nBonn;331.885\nAltdorf;15.400\n", "Einwohner", "4024757"),
            ("Posten;Betrag\nMiete;1.200,00 €\nStrom;85,50 €\nLohn;3.500 €\n", "Betrag", "4785.5"),
            ("Stadt;Einwohner\nAltdorf;15.400\nFeucht;14.100\n", "Einwohner", "29500"),
            ('a,b\nx,"1,234"\ny,"12,500"\n', "b", "13734"),
            ("a,b\nx,0.123\ny,12.500\n", "b", "12.623"),
            ("Preis\n1,50\n2,75\n", "Preis", "4.25"),
            ("a;b\nx;(12,00)\ny;45%\nz;1 234,50\n", "b", "1267.5"),
            ("a,b\nx,1e20\n", "b", "100000000000000000000"),
        ],
    )
    def test_sum(self, tool, csv_dir, content, column, expected):
        path = _write_csv(csv_dir, "f.csv", content)
        result = tool._run(file_path=path, operation="aggregate", column=column, aggregation="sum")
        assert result == f"sum({column}): {expected}"

    def test_json_numbers_keep_their_decimal_point(self, tool, csv_dir):
        path = _write_csv(csv_dir, "f.json", '[{"p": 1.234}, {"p": 2.5}]')
        assert tool._run(file_path=path, operation="aggregate", column="p", aggregation="sum") == "sum(p): 3.734"

    def test_values_that_are_no_numbers_are_reported(self, tool, csv_dir):
        path = _write_csv(csv_dir, "f.csv", "a,b\nx,10\ny,n/a\nz,NaN\n")
        result = tool._run(file_path=path, operation="aggregate", column="b", aggregation="sum")
        assert result.startswith("sum(b): 10\n")
        assert "2 of 3 values are not numbers" in result

    def test_rows_with_missing_cells(self, tool, csv_dir):
        path = _write_csv(csv_dir, "f.csv", "a,b,c\n1,2,3\n4,5\n6,7,8,9\n")
        assert "Rows: 3" in tool._run(file_path=path, operation="summary")
        assert tool._run(file_path=path, operation="aggregate", column="c", aggregation="sum") == "sum(c): 11"

    @pytest.mark.parametrize("since", ["2026-01-05", "05.01.2026"])
    def test_sum_of_the_rows_since_a_date(self, tool, csv_dir, since):
        path = _write_csv(csv_dir, "f.csv", "Datum;Betrag\n05.01.2026;10\n20.02.2026;20,5\n03.01.2026;5\n")
        result = tool._run(
            file_path=path, operation="aggregate", column="Betrag", aggregation="sum",
            filter_column="Datum", filter_op=">=", filter_value=since,
        )
        assert "2 matching rows" in result
        assert result.endswith("sum(Betrag): 30.5")

    def test_not_equal_is_the_opposite_of_equal(self, tool, csv_dir):
        path = _write_csv(csv_dir, "f.csv", "a,b\nx,10\ny,10.0\nz,5\n")
        run = lambda op: tool._run(file_path=path, operation="filter", column="b", filter_op=op, filter_value="10")
        assert "2 matching rows" in run("==")
        assert "1 matching rows" in run("!=")

    @pytest.mark.parametrize("op, value", [(">", "5"), (">", "abc"), ("like", "x")])
    def test_a_filter_that_cannot_work_is_an_error(self, tool, csv_dir, op, value):
        """Answering "0 matching rows" would be taken for a fact."""
        path = _write_csv(csv_dir, "f.csv", "a,b\nx,1\n")
        assert tool._run(
            file_path=path, operation="filter", column="a", filter_op=op, filter_value=value
        ).startswith("Error:")


def test_column_with_a_line_break_is_found_by_its_one_line_name(tmp_path):
    """The tool prompt lists column names on one line."""
    path = tmp_path / "s.csv"
    path.write_text('"Betrag\nnetto",Ort\n5,Graz\n7,Wien\n', encoding="utf-8")
    tool = CsvAnalyzeTool(workspace_base_dir=str(tmp_path))
    result = tool._run(file_path=str(path), operation="aggregate", column="betrag netto", aggregation="sum")
    assert result.endswith(": 12")


@pytest.mark.parametrize(
    "args, expected",
    [
        ({"operation": "count", "filter_column": "Ort", "filter_op": "==", "filter_value": "Graz"}, "count: 2 rows"),
        ({"operation": "count", "column": "Ort"}, "count(Ort): 3"),
        ({"operation": "count", "group_by": "Ort"}, "  Graz: 2\n  Wien: 1"),
        ({"operation": "sum", "column": "Betrag"}, "sum(Betrag): 15"),
    ],
)
def test_aggregation_given_as_the_operation(tmp_path, args, expected):
    path = tmp_path / "s.csv"
    path.write_text("Betrag,Ort\n5,Graz\n7,Wien\n3,Graz\n", encoding="utf-8")
    result = CsvAnalyzeTool(workspace_base_dir=str(tmp_path))._run(file_path=str(path), **args)
    assert result.endswith(expected)


@pytest.mark.parametrize("dates", ["03.02.2026 02.03.2026 14.02.2025 02.12.2026", "2026-02-03 2026-03-02 2025-02-14 2026-12-02"])
@pytest.mark.parametrize(
    "value, count, label",
    [
        ("02.", 2, "in month 2 of any year"),  # as text it also matches the 2nd of March
        (".02.", 2, "in month 2 of any year"),
        ("-02-", 2, "in month 2 of any year"),
        ("2026-02", 1, "in month 2 of 2026"),
        ("02.2026", 1, "in month 2 of 2026"),
        ("2.2026", 1, "in month 2 of 2026"),
        ("2026", 3, "contains '2026'"),
    ],
)
def test_part_of_a_date_selects_the_month(tmp_path, dates, value, count, label):
    path = tmp_path / "s.csv"
    path.write_text("id;datum\n" + "".join(f"{i};{d}\n" for i, d in enumerate(dates.split())), encoding="utf-8")
    result = CsvAnalyzeTool(workspace_base_dir=str(tmp_path))._run(
        file_path=str(path), operation="count", filter_column="datum", filter_op="contains", filter_value=value
    )
    assert result == f"Filter: datum {label} → {count} matching rows\ncount: {count} rows"


def test_short_numbers_stay_text_outside_date_columns(tmp_path):
    path = tmp_path / "s.csv"
    path.write_text("room\nA-02\nB-12\n02.5\n", encoding="utf-8")
    result = CsvAnalyzeTool(workspace_base_dir=str(tmp_path))._run(
        file_path=str(path), operation="count", filter_column="room", filter_op="contains", filter_value="02"
    )
    assert result.endswith("count: 2 rows")


def _run_on(tmp_path, content, **args):
    path = tmp_path / "s.csv"
    path.write_text(content, encoding="utf-8")
    return CsvAnalyzeTool(workspace_base_dir=str(tmp_path))._run(file_path=str(path), **args)


def test_many_groups_show_the_highest_and_lowest(tmp_path):
    """Sorted by name and cut off, the answer to "who bought the most?" was missing."""
    content = "customer,amount\n" + "".join(f"C{i:04},{i}\n" for i in range(1000)) + "Zoe,50000\nZack,-5\n"
    result = _run_on(tmp_path, content, operation="sum", column="amount", group_by="customer")
    lines = result.splitlines()
    assert lines[1:3] == ["1002 groups. The 25 highest:", "  Zoe: 50000"]
    assert lines[-2] == "  Zack: -5"
    assert lines[-1] == "(967 groups in between not shown)"


def test_dates_combined_by_month(tmp_path):
    content = "amount;datum\n5;03.01.2026\n7;09.01.2026\n3;02.02.2026\n1;02.01.2025\n9;unknown\n"
    result = _run_on(tmp_path, content, operation="sum", column="amount", group_by="datum", period="month")
    assert result == (
        "Aggregation: sum(amount) group by datum (month)\n  2025-01: 1\n  2026-01: 12\n  2026-02: 3"
        "\nNot included: 1 rows without a date in 'datum'."
    )
    result = _run_on(tmp_path, content, operation="count", group_by="datum", period="year")
    assert "  2025: 1\n  2026: 3\nNot included: 1 rows" in result
    assert "contains no dates" in _run_on(tmp_path, content, operation="count", group_by="amount", period="month")
    assert "Unknown period" in _run_on(tmp_path, content, operation="count", group_by="datum", period="week")


def test_maximum_names_the_row(tmp_path):
    result = _run_on(tmp_path, "id,who,amount\n1,Ann,5\n2,Ben,9\n", operation="max", column="amount")
    assert result.startswith("max(amount): 9\nFound in 1 row(s):")
    assert "Ben" in result and "Ann" not in result


@pytest.mark.parametrize("args, note", [
    ({"operation": "head", "limit": 5000}, "more rows not shown)"),
    ({"operation": "unique", "column": "id"}, "more values not shown)"),
])
def test_long_lists_say_what_is_missing(tmp_path, args, note):
    content = "id,text\n" + "".join(f"{i},{'long text ' * 50}\n" for i in range(3000))
    result = _run_on(tmp_path, content, **args)
    assert result.endswith(note)
    assert len(result) < 8000


def test_sort_by_number_date_or_text(tmp_path):
    content = "who;amount;datum\nAnn;1.200,00;03.02.2026\nBen;90,00;01.12.2026\nCem;300,00;15.01.2025\nDee;;\n"

    def order(**args):
        result = _run_on(tmp_path, content, operation="sort", **args)
        return [line.split(" ")[0] for line in result.splitlines()[3:]], result.splitlines()[0]

    assert order(column="amount") == (
        ["Ann", "Cem", "Ben"], "Sorted by amount, highest first (3 of 3 rows, 1 rows without a usable value left out):"
    )
    assert order(column="amount", ascending=True, limit=1)[0] == ["Ben"]
    assert order(column="datum")[0] == ["Ben", "Ann", "Cem"]
    assert order(column="who", ascending=True)[0] == ["Ann", "Ben", "Cem", "Dee"]
    assert "(no rows)" in _run_on(tmp_path, content, operation="sort", column="who", filter_op="==", filter_value="Zoe")


def test_adding_up_text_names_the_columns_with_numbers(tmp_path):
    content = "who,amount\nAnn,5\nBen,9\n"
    error = "Error: Column 'who' contains no numbers. Columns with numbers: amount."
    assert _run_on(tmp_path, content, operation="sum", column="who", group_by="who") == error
    assert _run_on(tmp_path, content, operation="sum", column="who") == error


def test_ranking_groups_is_about_totals(tmp_path):
    content = "who,amount\nAnn,5\nAnn,90\nBen,20\nCem,30\n"
    result = _run_on(tmp_path, content, operation="min", column="amount", group_by="who")
    assert "By total: highest Ann (95), lowest Ben (20)." in result
    result = _run_on(tmp_path, content, operation="sort", column="amount", group_by="who", ascending=True)
    assert result == "Aggregation: sum(amount) group by who\n  Ann: 95\n  Ben: 20\n  Cem: 30"


def test_error_for_text_columns_is_quick_on_large_files(tmp_path):
    """It once worked out the number format of a column anew for every row."""
    content = "a,b,c,d\n" + "x,y,z,w\n" * 20_000
    started = time.monotonic()
    result = _run_on(tmp_path, content, operation="sum", column="a")
    assert result.endswith("Columns with numbers: none.")
    assert time.monotonic() - started < 5


class TestSeveralConditions:
    TABLE = (
        "Datum;Region;Betrag\n"
        "03.01.2026;Ost;900,00\n"
        "14.02.2026;Ost;800,00\n"
        "20.02.2026;West;1.200,00\n"
        "05.03.2026;Ost;1.100,50\n"
        "09.05.2026;Nord;50,00\n"
    )

    def _filter(self, csv_dir, filters, **more):
        path = _write_csv(csv_dir, "o.csv", self.TABLE)
        args = CsvAnalyzeInput(**{"file_path": path, "operation": "filter", "filters": filters, **more}).model_dump()
        return CsvAnalyzeTool(workspace_base_dir=str(csv_dir)).invoke(args)

    def test_all_must_match(self, csv_dir):
        result = self._filter(csv_dir, [
            {"column": "region", "op": "==", "value": "Ost"}, {"column": "Betrag", "op": ">", "value": 850},
        ])
        assert "2 matching rows" in result
        assert "Region == 'Ost' and Betrag > '850'" in result
        assert "800,00" not in result and "1.200,00" not in result

    def test_names_of_the_single_filter_and_both_ways_together(self, csv_dir):
        result = self._filter(
            csv_dir, [{"filter_column": "Region", "filter_op": "==", "filter_value": "Ost"}],
            filter_column="Betrag", filter_op=">", filter_value=850,
        )
        assert "2 matching rows" in result

    def test_date_range_with_an_aggregate(self, csv_dir):
        result = self._filter(
            csv_dir,
            [{"column": "Datum", "op": ">=", "value": "2026-02-01"}, {"column": "Datum", "op": "<=", "value": "2026-03-31"}],
            operation="aggregate", column="Betrag", aggregation="sum",
        )
        assert "3 matching rows" in result and result.endswith("3100.5")

    @pytest.mark.parametrize("filters,count", [
        ([("Region", "==", "Ost"), ("Region", "==", "Nord")], 4),
        ([("Datum", "contains", "2026-01"), ("Datum", "contains", "2026-05")], 2),
        ([("Region", "==", "Ost"), ("Region", "==", "West"), ("Betrag", ">", "1000")], 2),
        ([("Region", "!=", "Ost"), ("Region", "!=", "Nord")], 1),
    ])
    def test_two_values_of_one_column_are_alternatives(self, csv_dir, filters, count):
        result = self._filter(csv_dir, [dict(zip(("column", "op", "value"), f)) for f in filters])
        assert f"→ {count} matching rows" in result

    def test_unknown_column_is_an_error(self, csv_dir):
        result = self._filter(csv_dir, [{"column": "Region", "op": "==", "value": "Ost"}, {"column": "Preis", "op": ">", "value": "1"}])
        assert result.startswith("Error: Column 'Preis' not found.")
