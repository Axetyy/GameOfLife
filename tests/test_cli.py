import argparse

import pytest

from main import create_parser, main, parse_size


def test_cli_defaults_and_valid_options():
    args = create_parser().parse_args(
        ["patterns/collatz67.mc", "--j", "4", "--size", "1600x900", "--rate", "0"]
    )

    assert args.pattern == "patterns/collatz67.mc"
    assert args.j == 4
    assert args.size == (1600, 900)
    assert args.rate == 0


@pytest.mark.parametrize("value", ["", "800", "800x", "x600", "a x 2", "0x600", "-1x600"])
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
