"""Checks for the route choice renderer on the bundled road networks."""

import math
import pickle
import random
from contextlib import closing
from itertools import combinations

import numpy as np
import pytest
from pettingzoo import make
from PIL import Image

from momaland.envs.route_choice.rendering import _DESTINATION, _ORIGIN, _flow_color
from momaland.utils.generate_gif_image import generate_gif


def _env(**kwargs):
    return make("parallel", "momaland/moroute_choice-v0", num_agents=30, render_mode="rgb_array", **kwargs)


def test_render_after_step_reset_and_close():
    with closing(_env()) as a, closing(_env()) as b:
        a.reset(seed=7)
        b.reset(seed=7)
        first = b.render()
        assert first.dtype == np.uint8 and first.shape[2] == 3
        np.testing.assert_array_equal(a.render(), first)
        a.close()
        b.step({agent: 0 for agent in b.agents})
        assert b.avg_tt > 0
        assert not np.array_equal(first, b.render())
        b.reset(seed=7)
        assert b.avg_tt == 0 and not any(b.flows.values())
        np.testing.assert_array_equal(first, b.render())
        with closing(pickle.loads(pickle.dumps(b))) as restored:
            np.testing.assert_array_equal(first, restored.render())


def test_aec_and_parallel_terminal_frames_agree():
    with (
        closing(make("aec", "momaland/moroute_choice-v0", num_agents=30, render_mode="rgb_array")) as aec,
        closing(_env()) as parallel,
    ):
        aec.reset(seed=7)
        parallel.reset(seed=7)
        for _ in aec.agent_iter(aec.num_agents):
            aec.step(0)
        parallel.step({agent: 0 for agent in parallel.agents})
        np.testing.assert_array_equal(aec.render(), parallel.render())


def test_reciprocal_roads_have_distinct_lanes_and_labels(monkeypatch):
    with closing(_env(problem_name="OW")) as env:
        env.render()
        renderer = env._renderer
        labels = {}
        text = renderer.text

        def capture(label, center, size, color):
            if isinstance(label, int):
                labels[label] = center
            text(label, center, size, color)

        monkeypatch.setattr(renderer, "text", capture)
        env.flows.update({"A-B": 5, "B-A": 1})
        frame = env.render()
        assert math.dist(labels[5], labels[1]) > 22
        # Project the two differently colored roads onto the normal of the A-B line.
        start = np.array(renderer.positions["A"])
        dx, dy = np.array(renderer.positions["B"]) - start
        for ratio, side in [(1.0, 1), (0.2, -1)]:
            rows, cols = np.where((frame[60:-60] == _flow_color(ratio)).all(axis=2))
            points = np.column_stack((cols, rows + 60))
            assert len(points)
            assert ((points - start) @ [-dy, dx]).mean() * side > 0


@pytest.mark.parametrize("problem", ["SF", "Eastern-Massachusetts"])
def test_dual_role_nodes_and_routable_trips(problem):
    # Force a same-zone draw from these networks' lists of OD pairs.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(random, "choice", lambda options: options[0])
        env = _env(problem_name=problem)
    with closing(env):
        assert all(env.routes[pair] for pair in env.drivers_od)
        frame = env.render()
        renderer = env._renderer
        assert renderer.origins == renderer.destinations
        x, y = renderer.positions["1"]
        r = renderer.radius
        marker = frame[y - r : y + r, x - r : x + r]
        for color in [_ORIGIN, _DESTINATION]:
            assert (marker == color).all(axis=2).any()


def test_anaheim_positions_are_separate_and_cached():
    with closing(_env(problem_name="Anaheim")) as env:
        env.render()
        renderer = env._renderer
        positions = renderer.positions
        assert len(positions) == 416
        assert min(math.dist(a, b) for a, b in combinations(positions.values(), 2)) > 2 * renderer.radius
        env.render()
        assert renderer.positions is positions


def test_route_choice_gif(tmp_path):
    path = tmp_path / "moroute_choice.gif"
    generate_gif("moroute_choice_v0", output=path)
    with Image.open(path) as gif:
        assert gif.n_frames > 1
        assert gif.info["duration"] == 500
