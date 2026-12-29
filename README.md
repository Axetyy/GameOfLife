# Game of Life

An interactive Conway's Game of Life simulator powered by a from-scratch
HashLife engine. It uses a memoized quadtree to skip through large numbers of
generations efficiently, while a Pygame viewer renders the currently visible
part of the universe.

The project also includes a MacroCell pattern for a small programmable
computer, plus the program used to run that computer.

## Features

- Fast HashLife simulation for large and long-running patterns
- Interactive Pygame viewer with zooming and panning
- Vectorized NumPy rendering
- RLE and MacroCell (`.mc`) pattern loading
- Optional gzip-compressed pattern files (`.gz`)
- Built-in Gosper glider gun, glider, R-pentomino, acorn, pulsar, and
  lightweight spaceship patterns
- Generation, population, step size, universe size, and performance
  information displayed in the viewer
- Screenshot saving from inside the viewer

The engine currently runs the standard Conway rule **B3/S23**.

## Requirements

- Python 3.12
- NumPy
- Pygame

Install the runtime dependencies from the repository root:

```bash
python -m pip install -r requirements.txt
```

## Running the viewer

Start with the built-in Gosper glider gun:

```bash
python main.py
```

Load a pattern from a file:

```bash
python main.py patterns/collatz67.mc
```

The viewer also accepts RLE files and gzip-compressed files:

```bash
python main.py path/to/pattern.rle.gz
```

Useful command-line options:

```text
--j J              Start with steps of 2^J generations
--size WIDTHxHEIGHT
                   Set positive dimensions (default: 1280x800)
--max-nodes N      Compact the HashLife universe above N nodes (positive)
--rate RATE        Finite, non-negative updates/second; 0 means unlimited
--run              Start running immediately
```

The step exponent must be between 0 and 60. Window dimensions are limited to
8192 pixels per side and 33,554,432 pixels total. RLE and MacroCell inputs must
use Conway's B3/S23 rule; RLE dimensions are limited to 2048 cells per side,
and MacroCell node levels are limited to 62.

For example:

```bash
python main.py patterns/collatz67.mc --j 4 --size 1600x900 --run
```

[![Overview](./screenshots/overview.png)](./screenshots/overview.png)

## Viewer controls

The window has two parts: a status readout in the top-left corner and a control
panel pinned to the bottom edge. Everything else is the view of the universe.

**Status readout (top left).** `generation` is the current generation,
`population` is the number of live cells, `step` shows the current step size and
whether the simulation is `paused`, `RUNNING` or `COMPUTING...`, `universe` is
the size of the quadtree and the current zoom in pixels per cell, and `hashlife`
reports how many nodes are cached, how long the last step took, and how long the
frame took to draw. Live cells are coloured by age, so old stable structures and
newly born cells are easy to tell apart; the `colors` line says `zoom in to see
ages` when the view is too far out for that.

**Control panel (bottom).** From left to right:

- `PATTERNS` — click a button (Gosper gun, Glider, R-pentomino, Acorn, Pulsar,
  LW spaceship) to load that built-in pattern. Loading stops the simulation,
  rewinds to generation 0 and refits the view.
- `STEP SIZE  2^j` — drag the slider to set how many generations each update
  computes, from `2^0` (1 generation) up to `2^20` (1,048,576 generations). The
  label always shows the exact number.
- `SPEED` — drag the slider to set how many updates per second the viewer makes
  while running: 1, 2, 5, 10, 20, 30, 60, 120, or `unlimited` at the far right.
  It only throttles playback; it does not change how fast the engine computes.
- `COLOR: AGE / STATIC` and `PALETTE: Ocean / Ember / Neon` — buttons to the
  right of the sliders switch between age-based and flat colours, and cycle the
  colour palette.

A single step can be enormous, which is what makes long runs practical: at
`2^20` one update covers a million generations.

### Tutorial

1. Click **R-pentomino** and press `Space`. With `STEP SIZE 2^0` the population
   changes slowly, one generation at a time.
2. Drag the `STEP SIZE` slider to the right. The pattern starts switching
   between states without intermediate steps, and the `last step` time grows as
   `j` increases.
3. Drag `SPEED` to `1` update per second so a huge pattern stays readable, then
   press `F` to fit the whole pattern and scroll the mouse wheel out. Below about
   `0.5` px/cell the viewer draws a density map instead of individual cells, so
   glider streams and debris fields appear as glowing lines, as in the overview
   image above.
4. Drag with the left mouse button to pan and the wheel to zoom back in until
   individual cells are visible again.
5. Press `R` to rewind to generation 0, and `S` to save the current view as a
   PNG.

### Shortcuts

All of them are handled in `Viewer.run` in `ui.py`, and the same list is shown
inside the viewer when `H` is on.

Keyboard:

| Key | Action |
| --- | --- |
| `Space` | Run or pause |
| `N` or `Right Arrow` | Advance exactly one step |
| `Up`, `=`, `+` or numpad `+` | Increase the step size by one exponent (up to `2^60`) |
| `Down`, `-` or numpad `-` | Decrease the step size by one exponent (down to `2^0`) |
| `[` | One notch slower playback |
| `]` | One notch faster playback |
| `C` | Toggle age-based or static colours |
| `V` | Next colour palette (Ocean, Ember, Neon) |
| `F` | Fit the whole pattern in the window |
| `R` | Reset to generation 0 and stop |
| `S` | Save a screenshot named `life_YYYYMMDD_HHMMSS.png` in the current folder |
| `H` | Show or hide the help lines in the status readout |
| `Esc` or `Q` | Quit |

Mouse:

| Input | Action |
| --- | --- |
| Wheel | Zoom around the cursor, from `1e-10` to `64` px/cell |
| Left-drag on the view | Pan (dragging on the bottom panel never pans) |
| Left-click or drag on `STEP SIZE` | Set the step size, snapped to a whole `2^j` |
| Left-click or drag on `SPEED` | Set the playback speed, snapped to the values in `RATES` |
| Left-click a `PATTERNS` button | Load that built-in pattern |
| Left-click `COLOR` or `PALETTE` | Same as `C` and `V` |

`[` and `]` move through the same speed list as the `SPEED` slider: 1, 2, 5,
10, 20, 30, 60, 120, `unlimited`. The keyboard can also raise the step size past
the slider's maximum of `2^20`, all the way to `2^60`.

## Project layout

```text
main.py                     Command-line entry point
bench_pattern.py            Pattern performance benchmark
ui.py                       Pygame interface and renderer
logic/hashlife.py           HashLife engine and pattern loaders
logic/mirror.py             NumPy mirror used by the renderer
simulation/sim.py           Simulation worker and playback controls
patterns/                   Built-in patterns and MacroCell computer
screenshots/                Example screenshots
tests/                      Automated tests
```

## Running tests and coverage

Install the development dependencies and run the test suite:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest
```

The command prints a coverage summary and creates an HTML report at
`htmlcov/index.html`. GitHub Actions also runs the suite and uploads the HTML
and XML coverage reports with each workflow run.

To benchmark a pattern without opening the viewer, run:

```bash
python bench_pattern.py patterns/collatz67.mc
```

## The programmable computer
[![Programmable Computer](./explanations.png)](./explanations.png)
The computer architecture used by the pattern was designed by
[Nicolas Loizeau](https://github.com/NicolasLoizeau). The implementation,
simulation, viewer, and the program below were built by me.

This is the program used to program the computer:

```text

program = """
# Initialize variables
write a1 67
write a2 0
write a4 1
write a5 0
write a6 0

# Start the Collatz loop
goto 6

# Check if n is equal to 1
# a5 = a1 - a4
# For n=67: a5 = 67 - 1 = 66
- a5 a1 a4

# a5 = 1 if a5 == 0, otherwise a5 = 0
# This means a5 = 1 when n == 1
=0 a5 a5

# If a5 == 1, skip the next instruction
# If n == 1, go to the infinite loop at line 10
# Otherwise, continue to the parity check at line 11
jump a5

# n is not 1, so continue checking whether it is odd or even
goto 11

# n == 1: stop the program by looping forever
goto 10

# Check whether n is odd or even
# a6 = a1 AND 1
# If the result is 1, n is odd
# If the result is 0, n is even
and a6 a1 a4

# If a6 == 1, skip the next instruction
# Odd numbers go to line 14
# Even numbers execute the goto instruction below
jump a6

# Even number: go to the division-by-2 instructions
goto 19

# ODD CASE: calculate 3n + 1

# Shift n left by one bit
# This multiplies n by 2
# a2 = 2n
<< a2 a1

# Add the original n
# a2 = 2n + n = 3n
+ a2 a2 a1

# Add 1
# a1 = 3n + 1
++ a1 a2

# Display the new Collatz value
print a1

# Restart the Collatz loop
goto 6

# EVEN CASE: calculate n / 2

# Shift n right by one bit
# This divides an even number by 2
>> a1 a1

# Display the new Collatz value
print a1

# Restart the Collatz loop
goto 6
"""

```

The corresponding computer pattern is available at
[`patterns/collatz67.mc`](patterns/collatz67.mc).


The computer can be seen in these screenshots that is calculating the Collatz sequence for 67 correctly:

[![](./screenshots/first_calculation.png)](./screenshots/first_calculation.png)
[![](./screenshots/second_calculation.png)](./screenshots/second_calculation.png)
[![](./screenshots/third_calculation.png)](./screenshots/third_calculation.png)

## Credits

- **Computer architecture:** [Nicolas Loizeau](https://github.com/NicolasLoizeau)
- **Everything else in this repository:** built by me
