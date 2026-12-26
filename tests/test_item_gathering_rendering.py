"""Rendering regressions for MO-Item Gathering."""

from contextlib import closing

import numpy as np
import pytest
from pettingzoo import make

import momaland  # noqa: F401 - register environments


@pytest.mark.parametrize("api", ["aec", "parallel"])
def test_distinct_sprites_on_rectangular_map(api):
    # Include nonconsecutive item values and more agents and types than the default map.
    layout = np.array([[1, 1, 1, 0, 0], [2, 4, 5, 8, 2]])
    with closing(make(api, "momaland/moitem_gathering-v0", initial_map=layout, render_mode="rgb_array")) as env:
        env.reset()
        frame = env.render()
        assert frame.shape == (128, 320, 3)
        assert frame.dtype == np.uint8
        agents, items = np.split(frame, 2)
        assert len({cell.tobytes() for cell in np.split(agents, 5, axis=1)}) == 4
        gifts = np.split(items, 5, axis=1)
        assert len({cell.tobytes() for cell in gifts}) == 4
        np.testing.assert_array_equal(gifts[0], gifts[-1])
        env.reset()
        np.testing.assert_array_equal(frame, env.render())


def test_first_render_after_pickup():
    layout = np.array([[1, 2, 0, 1]])
    with closing(make("parallel", "momaland/moitem_gathering-v0", initial_map=layout, render_mode="rgb_array")) as env:
        env.reset()
        env.step({"agent_0": 4, "agent_1": 0})
        assert not env.agents
        left, moved, empty, right = np.split(env.render(), 4, axis=1)
        np.testing.assert_array_equal(left, empty)
        assert not np.array_equal(moved, empty)
        assert not np.array_equal(moved, right)
        env.reset()
        start, gift, _, other = np.split(env.render(), 4, axis=1)
        np.testing.assert_array_equal(start, moved)
        np.testing.assert_array_equal(other, right)
        assert not np.array_equal(gift, moved)
