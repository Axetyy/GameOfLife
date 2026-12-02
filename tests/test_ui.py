import numpy as np
import pygame
import pytest

from logic.hashlife import Universe, load_rle
from simulation.sim import RATES, Sim
from ui import THEMES, Viewer, make_age_palette, make_palette


@pytest.fixture
def viewer():
    pygame.init()
    universe = Universe()
    root = load_rle(universe, "bo$2bo$3o!")
    sim = Sim(universe, root, max_nodes=100_000)
    instance = Viewer(universe, sim, (1280, 800), selected_pattern="Glider")
    try:
        yield instance
    finally:
        pygame.quit()


def test_palette_helpers_return_complete_color_tables():
    static = make_palette(THEMES[0])
    age = make_age_palette(THEMES[0])

    assert len(static) == len(age) == 256
    assert age[0] == tuple(THEMES[0]["bg"])


def test_draw_supports_cell_and_density_views(viewer):
    viewer.draw()
    viewer.scale = 0.25
    viewer.draw()

    assert viewer.last_draw_ms >= 0


def test_age_colors_advance_for_cells_that_survive(viewer):
    first = viewer.age_colorize(np.array([[255]], dtype=np.uint8), 0, 0, 0)
    later = viewer.age_colorize(np.array([[255]], dtype=np.uint8), 0, 0, 2)

    assert first[0, 0] == 1
    assert later[0, 0] > first[0, 0]


def test_viewport_zoom_preserves_cursor_world_position(viewer):
    cursor = (320, 240)
    before = (
        viewer.cx + (cursor[0] - 640) / viewer.scale,
        viewer.cy + (cursor[1] - 400) / viewer.scale,
    )

    viewer.zoom_at(*cursor, factor=2)

    after = (
        viewer.cx + (cursor[0] - 640) / viewer.scale,
        viewer.cy + (cursor[1] - 400) / viewer.scale,
    )
    assert after == pytest.approx(before)


def test_loading_builtin_replaces_root_and_resets_simulation(viewer):
    viewer.sim.gen = 128

    viewer.load_builtin_pattern("Glider")

    assert viewer.selected_pattern == "Glider"
    assert viewer.sim.gen == 0
    assert viewer.u.POP[viewer.sim.root] == 5
    assert viewer.status_message is None


def test_loading_unknown_builtin_surfaces_error(viewer):
    viewer.load_builtin_pattern("not a pattern")

    assert "Unknown built-in pattern" in viewer.status_message


def test_pattern_switch_timeout_does_not_mutate_universe(viewer):
    original_root = viewer.sim.root

    class BusySimulation:
        def pause(self):
            pass

        def request_reset(self):
            pass

        def wait_until_idle(self, _timeout):
            return False

    viewer.sim = BusySimulation()
    viewer.load_builtin_pattern("Glider")

    assert viewer.u.POP[original_root] == 5
    assert "still running" in viewer.status_message


def test_run_processes_keyboard_mouse_and_quit_events(viewer, monkeypatch):
    viewer.draw_controls()
    pattern_rect = viewer.pattern_buttons["Glider"]
    events = [
        pygame.event.Event(pygame.KEYDOWN, key=pygame.K_SPACE),
        pygame.event.Event(pygame.KEYDOWN, key=pygame.K_n),
        pygame.event.Event(pygame.KEYDOWN, key=pygame.K_UP),
        pygame.event.Event(pygame.KEYDOWN, key=pygame.K_DOWN),
        pygame.event.Event(pygame.KEYDOWN, key=pygame.K_LEFTBRACKET),
        pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RIGHTBRACKET),
        pygame.event.Event(pygame.KEYDOWN, key=pygame.K_r),
        pygame.event.Event(pygame.KEYDOWN, key=pygame.K_f),
        pygame.event.Event(pygame.KEYDOWN, key=pygame.K_h),
        pygame.event.Event(pygame.KEYDOWN, key=pygame.K_c),
        pygame.event.Event(pygame.KEYDOWN, key=pygame.K_v),
        pygame.event.Event(pygame.KEYDOWN, key=pygame.K_s),
        pygame.event.Event(pygame.MOUSEWHEEL, y=1),
        pygame.event.Event(
            pygame.MOUSEBUTTONDOWN,
            button=1,
            pos=pattern_rect.center,
        ),
        pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=pattern_rect.center),
        pygame.event.Event(pygame.QUIT),
    ]
    monkeypatch.setattr(pygame.event, "get", lambda: events)
    monkeypatch.setattr(viewer, "draw", lambda: None)
    monkeypatch.setattr(pygame.image, "save", lambda _surface, _name: None)

    viewer.run()

    assert viewer.selected_pattern == "Glider"
    assert viewer.sim.j == 0
    assert viewer.sim.rate_idx == 3
    assert viewer.color_mode == "static"


def test_run_processes_slider_buttons_and_pan_events(viewer, monkeypatch):
    viewer.draw_controls()
    initial_center = (viewer.cx, viewer.cy)
    events = [
        pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=viewer.color_btn.center),
        pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=viewer.theme_btn.center),
        pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=viewer.speed_slider_rect.center),
        pygame.event.Event(
            pygame.MOUSEMOTION,
            pos=(viewer.speed_slider_rect.right, viewer.speed_slider_rect.centery),
            rel=(100, 0),
            buttons=(1, 0, 0),
        ),
        pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=viewer.speed_slider_rect.center),
        pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=viewer.rate_slider_rect.center),
        pygame.event.Event(
            pygame.MOUSEMOTION,
            pos=(viewer.rate_slider_rect.right, viewer.rate_slider_rect.centery),
            rel=(100, 0),
            buttons=(1, 0, 0),
        ),
        pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=viewer.rate_slider_rect.center),
        pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(100, 100)),
        pygame.event.Event(
            pygame.MOUSEMOTION,
            pos=(120, 130),
            rel=(20, 30),
            buttons=(1, 0, 0),
        ),
        pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=(120, 130)),
        pygame.event.Event(pygame.QUIT),
    ]
    monkeypatch.setattr(pygame.event, "get", lambda: events)
    monkeypatch.setattr(viewer, "draw", lambda: None)

    viewer.run()

    assert viewer.color_mode == "static"
    assert viewer.theme_idx == 1
    assert viewer.sim.j == viewer.speed_max_j
    assert viewer.sim.rate_idx == len(RATES) - 1
    assert (viewer.cx, viewer.cy) != initial_center


def test_rate_label_handles_unlimited_rate(viewer):
    assert viewer.rate_label(len(RATES) - 1) == "unlimited"
