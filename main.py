"""
Pygame viewer for the HashLife engine.

    python3 viewer.py patterns/TetrisOTCAMP.mc.gz        # the Quest-for-Tetris computer
    python3 viewer.py my_pattern.rle                      # any RLE / MacroCell file (.gz ok)
    python3 viewer.py                                      # built-in Gosper glider gun

Keys / mouse
    mouse wheel      zoom (around the cursor)         left-drag   pan
    SPACE            run / pause                       N or RIGHT  one step (2^j generations)
    UP / DOWN        step size 2^j  (j+1 / j-1)        R           reset to generation 0
    F                fit whole pattern                 H           help on/off
    S                save screenshot (png)             ESC / Q     quit
    click pattern buttons / drag bottom slider to load patterns and change step size

Rendering is fully vectorised with numpy: the quadtree is mirrored into flat arrays and only the visible
nodes are expanded, level by level.  Zoomed in you see individual cells; zoomed far out each pixel shows
the population density of the square of cells it covers, so a 16-million-cell-wide computer stays crisp.
"""

import argparse
import math
import time

import pygame

from logic.hashlife import Universe, load_pattern, load_rle
from simulation.sim import DEFAULT_RATE_IDX, RATES, Sim
from patterns.patterns import BUILTIN_PATTERNS
from ui import Viewer


def parse_size(value):
    parts = value.lower().split("x")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("size must be WIDTHxHEIGHT")
    try:
        width, height = (int(part) for part in parts)
    except ValueError as error:
        raise argparse.ArgumentTypeError("size dimensions must be integers") from error
    if width < 1 or height < 1:
        raise argparse.ArgumentTypeError("size dimensions must be positive")
    return width, height


def non_negative_float(value):
    try:
        result = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("rate must be a number") from error
    if not math.isfinite(result) or result < 0:
        raise argparse.ArgumentTypeError("rate must be finite and non-negative")
    return result


def non_negative_int(value):
    try:
        result = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("value must be an integer") from error
    if result < 0:
        raise argparse.ArgumentTypeError("value must be non-negative")
    return result


def positive_int(value):
    result = non_negative_int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("value must be positive")
    return result


def step_exponent(value):
    result = non_negative_int(value)
    if result > 60:
        raise argparse.ArgumentTypeError("step exponent must be between 0 and 60")
    return result


def create_parser():
    parser = argparse.ArgumentParser(description="Fast HashLife Game of Life viewer")
    parser.add_argument("pattern", nargs="?", help=".mc / .rle (optionally .gz); default: Gosper glider gun")
    parser.add_argument("--j", type=step_exponent, default=0,
                        help="initial step exponent (2^j generations per step)")
    parser.add_argument("--size", type=parse_size, default=(1280, 800),
                        help="window size, e.g. 1600x900")
    parser.add_argument("--max-nodes", type=positive_int, default=100_000_000,
                        help="garbage-collect above this many nodes")
    parser.add_argument("--rate", type=non_negative_float, default=RATES[DEFAULT_RATE_IDX],
                        help="playback speed in updates/second while running (0 = unlimited)")
    parser.add_argument("--run", action="store_true", help="start running immediately")
    return parser


def main(argv=None):
    parser = create_parser()
    args = parser.parse_args(argv)

    universe = Universe()
    t = time.time()
    try:
        root = (load_pattern(universe, args.pattern) if args.pattern
                else load_rle(universe, BUILTIN_PATTERNS["Gosper gun"]))
    except (OSError, UnicodeError, ValueError) as error:
        parser.error(str(error))
    print(f"loaded in {time.time() - t:.2f}s: universe 2^{universe.LVL[root]} wide, {len(universe):,} nodes, "
          f"population {universe.POP[root]:,}")

    pygame.init()
    sim = Sim(universe, root, args.max_nodes)
    sim.j = args.j
    target = args.rate or 1e9
    sim.rate_idx = min(range(len(RATES)), key=lambda i: abs((RATES[i] or 1e9) - target))
    sim.running = args.run
    try:
        sim.start()
        v = Viewer(universe, sim, args.size, selected_pattern=None if args.pattern else "Gosper gun")
        if not args.pattern:
            v.scale = 12.0
        v.run()
    finally:
        sim.stop()
        if sim.ident is not None:
            sim.join(timeout=5.0)
        pygame.quit()


if __name__ == "__main__":
    main()