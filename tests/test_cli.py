import argparse

import pytest

import main as application
from main import create_parser, main, parse_size


def test_cli_defaults_and_valid_options():
    args = create_parser().parse_args(
        ["patterns/collatz67.mc", "--j", "4", "--size", "1600x900", "--rate", "0"]
    )

    assert args.pattern == "patterns/collatz67.mc"
    assert args.j == 4
    assert args.size == (1600, 900)
    assert args.rate == 0


@pytest.mark.parametrize(
    "value",
    ["", "800", "800x", "x600", "a x 2", "0x600", "-1x600", "16384x1", "8192x8192"],
)
def test_size_parser_rejects_invalid_dimensions(value):
    with pytest.raises(argparse.ArgumentTypeError):
        parse_size(value)


@pytest.mark.parametrize(
    "arguments",
    [
        ["--j", "-1"],
        ["--j", "61"],
        ["--size", "0x600"],
        ["--max-nodes", "0"],
        ["--rate", "-1"],
        ["--rate", "nan"],
        ["--rate", "inf"],
        ["--rate", "fast"],
        ["--j", "fast"],
    ],
)
def test_cli_rejects_invalid_options(arguments):
    with pytest.raises(SystemExit) as error:
        create_parser().parse_args(arguments)
    assert error.value.code == 2


def test_main_reports_missing_pattern_without_starting_gui(capsys):
    with pytest.raises(SystemExit) as error:
        main(["does-not-exist.rle"])

    assert error.value.code == 2
    assert "does-not-exist.rle" in capsys.readouterr().err


def test_main_starts_viewer_and_cleans_up(monkeypatch, capsys):
    class FakeUniverse:
        LVL = [5]
        POP = [3]

        def __len__(self):
            return 1

    class FakeSimulation:
        def __init__(self, _universe, _root, _max_nodes):
            self.j = 0
            self.rate_idx = 0
            self.running = False
            self.ident = None
            self.stopped = False
            self.joined = False

        def start(self):
            self.ident = 1

        def stop(self):
            self.stopped = True

        def join(self, timeout):
            self.joined = True
            self.join_timeout = timeout

    class FakeViewer:
        def __init__(self, _universe, _sim, size, selected_pattern):
            self.size = size
            self.selected_pattern = selected_pattern
            self.scale = 1

        def run(self):
            pass

    instances = {}

    def create_simulation(universe, root, max_nodes):
        instances["sim"] = FakeSimulation(universe, root, max_nodes)
        return instances["sim"]

    monkeypatch.setattr(application, "Universe", FakeUniverse)
    monkeypatch.setattr(application, "load_rle", lambda _universe, _pattern: 0)
    monkeypatch.setattr(application, "Sim", create_simulation)
    monkeypatch.setattr(application, "Viewer", FakeViewer)
    monkeypatch.setattr(application.pygame, "init", lambda: None)
    monkeypatch.setattr(application.pygame, "quit", lambda: None)

    main(["--size", "640x480", "--j", "2", "--rate", "0", "--run"])

    sim = instances["sim"]
    assert (sim.j, sim.rate_idx, sim.running) == (2, len(application.RATES) - 1, True)
    assert sim.stopped and sim.joined
    assert sim.join_timeout == 5.0
    assert "loaded in " in capsys.readouterr().out
