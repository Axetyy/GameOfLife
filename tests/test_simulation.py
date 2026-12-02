import threading
import time

import pytest

from logic.hashlife import Aborted, Universe, load_rle
import simulation.sim as simulation_module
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

    def advance(self, _root, _exponent):
        self.started.set()
        self.release.wait(timeout=2)
        if self.abort:
            raise Aborted()
        return _root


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


def test_pattern_replacement_requires_a_paused_worker():
    universe = Universe()
    initial = load_rle(universe, "3o!")
    sim = Sim(universe, initial, max_nodes=100)
    sim.running = True

    with pytest.raises(RuntimeError, match="simulation step is active"):
        sim.replace_pattern("bo!")


def test_worker_compacts_when_node_limit_is_exceeded(capsys):
    universe = Universe()
    root = load_rle(universe, "bo$2bo$3o!")
    sim = Sim(universe, root, max_nodes=1)
    sim.once = True
    sim.start()
    try:
        assert wait_for(lambda: sim.gcs == 1)
        assert sim.gcs == 1
        assert sim.gen == 1
        assert universe.POP[sim.root] == universe.POP[sim.init_root] == 5
    finally:
        sim.stop()
        sim.join(timeout=1)

    assert "exceeding the limit" in capsys.readouterr().out


def test_worker_surfaces_advance_errors_and_stops_running(capsys):
    class FailingUniverse:
        def __init__(self):
            self.abort = False
            self.started = threading.Event()

        def advance(self, _root, _exponent):
            self.started.set()
            raise RuntimeError("test calculation failure")

    universe = FailingUniverse()
    sim = Sim(universe, root=1, max_nodes=100)
    sim.running = True
    sim.start()
    try:
        assert universe.started.wait(timeout=1)
        assert wait_for(lambda: not sim.busy)
        assert not sim.running
    finally:
        sim.stop()
        sim.join(timeout=1)

    assert "test calculation failure" in capsys.readouterr().err


def test_worker_throttles_running_steps(monkeypatch):
    universe = Universe()
    root = load_rle(universe, "3o!")
    sim = Sim(universe, root, max_nodes=100_000)
    sim.rate_idx = 0
    sim.running = True
    throttled = threading.Event()
    original_sleep = time.sleep

    def observe_throttle(seconds):
        if seconds == 0.005:
            throttled.set()
        original_sleep(seconds)

    monkeypatch.setattr(simulation_module, "RATES", [1])
    monkeypatch.setattr(simulation_module.time, "sleep", observe_throttle)
    sim.start()
    try:
        assert throttled.wait(timeout=1)
    finally:
        sim.pause()
        sim.stop()
        sim.join(timeout=1)
    assert not sim.is_alive()
