"""Rendering regressions for MO-Beach."""

import os
import pickle
import subprocess
import sys
from contextlib import closing

import numpy as np
import pygame
from pettingzoo import make
from PIL import Image

from momaland.utils.generate_gif_image import generate_gif


def test_rgb_renderers_are_independent():
    with (
        closing(make("parallel", "momaland/mobeach-v0", render_mode="rgb_array")) as a,
        closing(make("aec", "momaland/mobeach-v0", render_mode="rgb_array")) as b,
    ):
        a.reset(seed=0)
        b.reset(seed=0)
        frame = a.render()
        assert frame.dtype == np.uint8 and frame.shape[2] == 3
        np.testing.assert_array_equal(frame, b.render())
        a.close()
        np.testing.assert_array_equal(frame, b.render())
        with closing(pickle.loads(pickle.dumps(b))) as restored:
            restored.reset(seed=0)
            np.testing.assert_array_equal(frame, restored.render())


def test_independent_human_windows():
    # Select the dummy video driver before initializing SDL, in isolation from other tests.
    script = """
import momaland
from pettingzoo import make

a, b = [make("parallel", "momaland/mobeach-v0", render_mode="human") for _ in range(2)]
for env in (a, b):
    env.reset(seed=0)
    assert env.render() is None
a.close()
assert b.render() is None
b.close()
"""
    subprocess.run([sys.executable, "-c", script], env={**os.environ, "SDL_VIDEODRIVER": "dummy"}, check=True)


def test_terminal_frame_groups_types_and_uses_one_radius(monkeypatch):
    circles = []
    draw_circle = pygame.draw.circle

    def capture(surface, color, center, radius):
        circles.append((color, center, radius))
        return draw_circle(surface, color, center, radius)

    monkeypatch.setattr(pygame.draw, "circle", capture)
    with closing(
        make("parallel", "momaland/mobeach-v0", sections=2, type_distribution=(1,) * 5, render_mode="rgb_array")
    ) as env:
        env.reset(seed=7)
        env.step({agent: 1 for agent in env.agents})
        assert not env.agents
        height, width, _ = env.render().shape
        legend, dots = circles[:5], circles[5:]
        assert [color for color, _, _ in legend] == env.type_colors
        assert all(0 < x < width and 0 < y < height for _, (x, y), _ in circles)
        assert len({radius for _, _, radius in dots}) == 1
        expected = sorted(zip(env._state, env._types))
        assert [color for color, _, _ in dots] == [env.type_colors[kind] for _, kind in expected]


def test_many_sections_wrap():
    with closing(make("parallel", "momaland/mobeach-v0", sections=40, render_mode="rgb_array")) as env:
        env.reset(seed=13)
        assert env.render().shape[1] <= 1200


def test_beach_gif(tmp_path):
    path = tmp_path / "mobeach.gif"
    generate_gif("mobeach_v0", output=path)
    with Image.open(path) as gif:
        assert gif.n_frames == 40
        assert gif.info["duration"] == 200
