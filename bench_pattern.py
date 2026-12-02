import argparse
import time

from logic.hashlife import Universe, load_pattern


def main(argv=None):
    parser = argparse.ArgumentParser(description="Benchmark a MacroCell or RLE pattern")
    parser.add_argument("pattern", help="pattern path (.mc, .rle, optionally .gz)")
    args = parser.parse_args(argv)

    universe = Universe()
    started = time.perf_counter()
    root = load_pattern(universe, args.pattern)
    print(
        f"loaded {args.pattern}: level {universe.LVL[root]} "
        f"(side {2 ** universe.LVL[root]:,} cells), {len(universe):,} nodes, "
        f"population {universe.POP[root]:,} in {time.perf_counter() - started:.2f}s"
    )
    for exponent in (0, 4, 8, 12, 15):
        started = time.perf_counter()
        root = universe.advance(root, exponent)
        print(
            f"step 2^{exponent:<2} = {1 << exponent:>6} generations: "
            f"{time.perf_counter() - started:7.2f}s, nodes {len(universe):,}, "
            f"population {universe.POP[root]:,}"
        )


if __name__ == "__main__":
    main()
