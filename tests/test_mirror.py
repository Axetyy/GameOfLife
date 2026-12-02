from logic.hashlife import Universe, load_rle
from logic.mirror import Mirror


def test_frontier_returns_live_nodes_intersecting_viewport():
    universe = Universe()
    root = load_rle(universe, "bo$2bo$3o!")
    mirror = Mirror(universe)
    mirror.sync()

    ids, xs, ys = mirror.frontier(root, 3, -100, -100, 100, 100)

    assert ids.size > 0
    assert xs.size == ys.size == ids.size
    assert mirror.POPa[ids].sum() == universe.POP[root]


def test_frontier_excludes_nodes_outside_viewport():
    universe = Universe()
    root = load_rle(universe, "bo$2bo$3o!")
    mirror = Mirror(universe)
    mirror.sync()

    ids, _, _ = mirror.frontier(root, 3, 10_000, 10_000, 11_000, 11_000)

    assert ids.size == 0


def test_sync_rebuilds_arrays_after_universe_compaction():
    universe = Universe()
    root = load_rle(universe, "bo!")
    mirror = Mirror(universe)
    mirror.sync()
    previous_epoch = mirror.epoch

    (compacted_root,) = universe.compact([root])
    mirror.sync()

    assert mirror.epoch != previous_epoch
    assert mirror.POPa[compacted_root] == 1
