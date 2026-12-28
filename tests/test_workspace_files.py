"""File names keep the user's spelling in every language; only unsafe characters go."""

import pytest

from backend.workspace_files import clean_filename, is_valid_filename, normalize_filename, unused_filename


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Übersicht Größe.md", "Übersicht Größe.md"),
        ("U\u0308bersicht.md", "Übersicht.md"),  # how macOS sends it
        ("Screenshot 3.04.05\u202fPM.png", "Screenshot 3.04.05 PM.png"),
        ("Notes (1).md", "Notes (1).md"),
        ("../../etc/passwd.txt", "passwd.txt"),
        ("C:\\temp\\a.txt", "a.txt"),
        ('a"b<c>.md', "a_b_c_.md"),
        ("a\x00b.md", "a_b.md"),
        ("", "document.txt"),
        ("x" * 300 + ".md", "x" * 120 + ".md"),
    ],
)
def test_clean_filename(raw: str, expected: str) -> None:
    assert clean_filename(raw) == expected
    assert is_valid_filename(expected)


@pytest.mark.parametrize("name", ["", "a/b.md", "a\\b.md", 'a".md', "a\x07.md", "a\u202eb.md", "x" * 256])
def test_unsafe_names_are_refused(name: str) -> None:
    assert not is_valid_filename(normalize_filename(name))


def test_unused_filename_counts_up() -> None:
    class Store:
        def filename_exists(self, *, user_id: str, filename: str) -> bool:
            return filename in {"Käse.md", "Käse-2.md"}

    assert unused_filename(Store(), user_id="u", filename="Käse.md") == "Käse-3.md"
    assert unused_filename(Store(), user_id="u", filename="Brot.md") == "Brot.md"
