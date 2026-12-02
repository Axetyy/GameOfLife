import gzip
from pathlib import Path

import pytest

from logic.hashlife import Universe, load_mc, load_pattern, load_rle
from patterns.patterns import BUILTIN_PATTERNS


def test_rle_reads_header_and_wrapped_body():
    universe = Universe()
    root = load_rle(universe, "x = 2, y = 2, rule = B3/S23\nbo$\n2o!")

    assert universe.POP[root] == 3


def test_rle_accepts_headerless_builtin_patterns():
    universe = Universe()
    root = load_rle(universe, "bo$2bo$3o!")

    assert universe.POP[root] == 5


def test_rle_accepts_patterns_without_live_cells():
    universe = Universe()
    root = load_rle(universe, "3b!")

    assert universe.POP[root] == 0


@pytest.mark.parametrize("pattern", BUILTIN_PATTERNS.values())
def test_all_builtin_patterns_are_valid_rle(pattern):
    universe = Universe()
    root = load_rle(universe, pattern)

    assert universe.POP[root] > 0


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("x = 1, y = 1\nx!", "invalid RLE token"),
        ("x = 1, y = 1\n2o!", "exceeds the dimensions"),
        ("x = 1, y = 1\n2b!", "exceeds the dimensions"),
        ("x = 1, y = 1, rule = B36/S23\no!", "unsupported RLE rule"),
        ("x = nope, y = 1\no!", "invalid RLE header"),
        ("0o!", "run length must be positive"),
        ("o", "missing its '!' terminator"),
        ("o!b", "unexpected data after"),
        ("2!","terminator cannot have"),
        ("x = 2049, y = 1\no!", "cannot exceed"),
        ("", "content is empty"),
    ],
)
def test_rle_rejects_invalid_content(text, message):
    with pytest.raises(ValueError, match=message):
        load_rle(Universe(), text)


def test_rle_requires_rows_to_stay_inside_header_height():
    with pytest.raises(ValueError, match="exceeds the dimensions"):
        load_rle(Universe(), "x = 1, y = 1\no$ b!")


def test_macrocell_loads_leaf_and_internal_node():
    universe = Universe()
    root = load_mc(universe, "[M2] (golly 5.0)\n#R B3/S23\n*\n4 0 0 0 1\n")

    assert universe.LVL[root] == 4
    assert universe.POP[root] == 1


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("*\n", "missing its \\[M2\\] header"),
        ("[M2]\n#R B36/S23\n*\n", "unsupported MacroCell rule"),
        ("[M2]\n.........\n", "exceeds 8x8"),
        ("[M2]\n4 0 0 0\n", "expected 5 integers"),
        ("[M2]\n4 0 0 0 9\n", "invalid child id"),
        ("[M2]\n63 0 0 0 0\n", "level must be between"),
        ("[M3]\n*\n", "invalid MacroCell header"),
        ("[M2]\n*\n5 0 0 0 1\n", "child level mismatch"),
        ("[M2]\n", "contains no nodes"),
    ],
)
def test_macrocell_rejects_invalid_content(text, message):
    with pytest.raises(ValueError, match=message):
        load_mc(Universe(), text)


def test_load_pattern_reads_rle_and_gzip_files(tmp_path):
    rle_path = tmp_path / "glider.rle"
    rle_path.write_text("x = 3, y = 3\nbo$2bo$3o!", encoding="ascii")
    gz_path = tmp_path / "glider.rle.gz"
    with gzip.open(gz_path, "wb") as stream:
        stream.write(rle_path.read_bytes())

    universe = Universe()
    root = load_pattern(universe, rle_path)
    assert universe.POP[root] == 5

    universe = Universe()
    root = load_pattern(universe, gz_path)
    assert universe.POP[root] == 5


def test_checked_in_computer_pattern_remains_valid():
    path = Path(__file__).parents[1] / "patterns" / "collatz67.mc"
    universe = Universe()

    root = load_pattern(universe, path)

    assert universe.LVL[root] > 3
    assert universe.POP[root] > 0
