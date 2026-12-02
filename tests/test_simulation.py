import threading
import time

import pytest

from logic.hashlife import Aborted, Universe, load_rle
from simulation.sim import Sim


def wait_for(predicate, timeout=1.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.001)
    return predicate()


def test_worker_advances_once_and_stops_cleanly():
    universe = Universe()
    root = load_rle(universe, "3o!")
    sim = Sim(universe, root, max_nodes=100_000)
    sim.once = True
    sim.start()
    try:
        assert wait_for(lambda: sim.gen == 1)
        assert sim.gen == 1
        assert universe.POP[sim.root] == 3
    finally:
        sim.stop()
        sim.join(timeout=1)
    assert not sim.is_alive()


class BlockingUniverse:
    def __init__(self):
        self.abort = False
        self.started = threading.Event()
        self.release = threading.Event()

    def advance(self, root, exponent):
        self.started.set()
        self.release.wait(timeout=2)
        if self.abort:
            raise Aborted()
        return root


def test_worker_timeout_prevents_root_replacement_until_idle():
    universe = BlockingUniverse()
    sim = Sim(universe, root=1, max_nodes=100)
    sim.once = True
    sim.start()
    try:
        assert universe.started.wait(timeout=1)
        sim.pause()
        sim.request_reset()

        assert not sim.wait_until_idle(timeout=0.01)
        with pytest.raises(RuntimeError, match="step is active"):
            sim.replace_root(2)

        universe.release.set()
        assert sim.wait_until_idle(timeout=1)
        sim.replace_root(2)
        assert sim.root == sim.init_root == 2
        assert sim.gen == 0
    finally:
        universe.release.set()
        sim.stop()
        sim.join(timeout=1)
    assert not sim.is_alive()


def test_unstarted_worker_can_replace_initial_root():
    universe = Universe()
    initial = load_rle(universe, "3o!")
    replacement = load_rle(universe, "bo!")
    sim = Sim(universe, initial, max_nodes=100)

    sim.replace_root(replacement)

    assert sim.root == sim.init_root == replacement
    assert sim.gen == 0
    assert not universe.abort
