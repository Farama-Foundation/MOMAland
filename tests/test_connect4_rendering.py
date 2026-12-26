"""Rendering regressions for MO-Connect Four."""

from contextlib import closing

import numpy as np
import pytest
from pettingzoo import make

import momaland  # noqa: F401 - register environments


@pytest.mark.parametrize("width,height", [(7, 6), (4, 20), (20, 4), (20, 20)])
def test_chips_align_with_slots_and_clear_on_reset(width, height):
    with closing(
        make(
            "aec", "momaland/moconnect4-v0", board_width=width, board_height=height, screen_scaling=5, render_mode="rgb_array"
        )
    ) as env:
        env.reset()
        empty = env.render()
        assert empty.shape == (430, 495, 3)
        assert empty.dtype == np.uint8
        env.step(0)
        env.step(width - 1)
        frame = env.render()
        red_y, red_x = np.where(np.all(frame == (202, 102, 92), axis=2))
        yellow_y, yellow_x = np.where(np.all(frame == (232, 196, 88), axis=2))
        assert red_x.size and yellow_x.size
        assert red_x.max() < frame.shape[1] // 2 < yellow_x.min()
        np.testing.assert_array_equal(red_y, yellow_y)
        assert red_y.min() > frame.shape[0] // 2
        assert np.all(empty[red_y, red_x] == (250, 250, 246))
        assert np.all(empty[yellow_y, yellow_x] == (250, 250, 246))
        env.reset()
        np.testing.assert_array_equal(empty, env.render())
