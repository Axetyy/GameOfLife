import numpy as np
import pytest

import logic.hashlife as hashlife
from logic.hashlife import Aborted, Universe, from_array, load_rle
from patterns.patterns import BUILTIN_PATTERNS


def naive_step(board):
    neighbors = sum(
        np.roll(np.roll(board, dy, 0), dx, 1)
        for dy in (-1, 0, 1)
        for dx in (-1, 0, 1)
        if (dy, dx) != (0, 0)
    )
    return (neighbors == 3) | ((board == 1) & (neighbors == 2))


@pytest.mark.parametrize("exponent", [0, 1, 3, 5])
def test_hashlife_matches_naive_simulator(exponent):
    rng = np.random.default_rng(42)
    soup = rng.random((20, 20)) < 0.35
    universe = Universe()
    root = from_array(universe, soup)

    board = np.zeros((256, 256), dtype=bool)
    board[118:138, 118:138] = soup
    for _ in range(1 << exponent):
        board = naive_step(board)

    ys, xs = np.nonzero(board)
    expected = {(int(x) - 128, int(y) - 128) for x, y in zip(xs, ys)}
    assert universe.live_cells(universe.advance(root, exponent)) == expected


def test_larger_step_matches_repeated_single_steps():
    universe = Universe()
    root = load_rle(universe, BUILTIN_PATTERNS["Gosper gun"])

    repeated = root
    for _ in range(8):
        repeated = universe.advance(repeated, 0)
    direct = universe.advance(root, 3)

    assert universe.live_cells(direct) == universe.live_cells(repeated)


def test_compaction_preserves_multiple_roots():
    universe = Universe()
    initial = load_rle(universe, "bo$2bo$3o!")
    advanced = universe.advance(initial, 2)
    expected = [universe.live_cells(initial), universe.live_cells(advanced)]

    compacted = universe.compact([initial, advanced])

    assert [universe.live_cells(root) for root in compacted] == expected


def test_live_cells_enforces_its_limit():
    universe = Universe()
    root = load_rle(universe, "3o!")

    with pytest.raises(ValueError, match="population exceeds"):
        universe.live_cells(root, limit=2)


@pytest.mark.parametrize("exponent", [-1, True, 1.5])
def test_advance_rejects_invalid_exponents(exponent):
    universe = Universe()
    root = load_rle(universe, "bo!")

    with pytest.raises(ValueError, match="non-negative integer"):
        universe.advance(root, exponent)


@pytest.mark.parametrize(
    "array",
    [np.zeros((0, 1)), np.zeros((1, 0)), np.zeros((1, 1, 1))],
)
def test_from_array_rejects_empty_or_non_2d_arrays(array):
    with pytest.raises(ValueError, match="non-empty 2D"):
        from_array(Universe(), array)


def test_from_array_rejects_unreasonable_dimensions():
    with pytest.raises(ValueError, match="cannot exceed"):
        from_array(Universe(), np.zeros((2049, 1)))


def test_base_step_honors_abort_requests(monkeypatch):
    universe = Universe()
    leaf = universe.leaf(1)
    root = universe.mk(leaf, leaf, leaf, leaf)
    calls = 0

    def abort_after_one_generation(board):
        nonlocal calls
        calls += 1
        universe.abort = True
        return board

    monkeypatch.setattr(hashlife, "_life256", abort_after_one_generation)
    with pytest.raises(Aborted):
        universe.base(root, 2)
    assert calls == 1
