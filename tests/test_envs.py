import pickle
from functools import partial

import numpy as np
import pytest
from pettingzoo import aec_registry, make, parallel_registry
from pettingzoo.test import parallel_api_test, seed_test

from momaland.test.api_test import api_test
from momaland.utils.registration import env_id_to_name


@pytest.mark.parametrize("env_id", sorted(key for key in aec_registry if key.startswith("momaland/")))
def test_environment(env_id):
    _env = make("aec", env_id, render_mode=None)
    assert str(_env) == env_id_to_name(env_id)
    api_test(_env)
    if env_id in parallel_registry:
        parallel = make("parallel", env_id)
        try:
            parallel_api_test(parallel)
        finally:
            parallel.close()
    seed_test(partial(make, "aec", env_id), 50)

    recreated_env = pickle.loads(pickle.dumps(_env))
    # TODO recreated_env.seed(42)
    api_test(recreated_env)
    recreated_env.close()
    _env.close()


def test_samegame_reset_reproducible():
    env = make("aec", "momaland/mosame_game-v0", render_mode=None)
    env.reset()
    first_board, *_ = env.last()
    env.reset()
    second_board, *_ = env.last()

    assert np.array_equal(
        first_board["observation"], second_board["observation"]
    ), "no-seed reset() must reproduce the same board."


def test_breakthrough_action_mask_matches_rules():
    """Pieces move forward onto empty squares, or diagonally onto squares not held by their own side."""
    env = make("aec", "momaland/mobreakthrough-v0", render_mode=None)
    rng = np.random.default_rng(0)
    env.reset()
    width, height = env.unwrapped.board_width, env.unwrapped.board_height
    for agent in env.agent_iter():
        observation, _, termination, truncation, _ = env.last()
        if termination or truncation:
            env.step(None)
            continue
        board = env.unwrapped.board
        piece = env.possible_agents.index(agent) + 1
        forward = 1 if piece == 1 else -1
        legal_moves = []
        for x, y in np.argwhere(board == piece):
            for direction, dx in enumerate((-1, 0, 1)):
                if not (0 <= x + dx < width and 0 <= y + forward < height):
                    continue
                target = board[x + dx, y + forward]
                if target == 0 or (dx != 0 and target != piece):
                    legal_moves.append(x * 3 * height + y * 3 + direction)
        assert np.flatnonzero(observation["action_mask"]).tolist() == sorted(legal_moves)
        env.step(rng.choice(legal_moves))
    env.close()
