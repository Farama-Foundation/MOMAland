"""Checks the AEC reward wrappers against returns and lengths computed from the plain agent loop."""

import copy

import numpy as np
import pytest
from gymnasium.spaces import Box, Discrete
from pettingzoo import AECEnv, make

from momaland.utils.aec_wrappers import NormalizeReward, RecordEpisodeStatistics


class _StaggeredEnv(AECEnv):
    """Two agents that finish at different times.

    Each action pays the acting agent [1, 0] and the other live agent [0, 1]. agent_a terminates after
    its 2nd action, agent_b truncates after its 4th, so agent_a returns [2, 1] over 2 actions and
    agent_b returns [4, 2] over 4 actions.
    """

    metadata = {"name": "staggered_v0"}

    def __init__(self):
        self.possible_agents = ["agent_a", "agent_b"]

    def observation_space(self, agent):
        return Discrete(1)

    def action_space(self, agent):
        return Discrete(1)

    def observe(self, agent):
        return 0

    def reset(self, seed=None, options=None):
        self.agents = self.possible_agents[:]
        self.rewards = {agent: np.zeros(2, dtype=np.float32) for agent in self.agents}
        self._cumulative_rewards = {agent: np.zeros(2, dtype=np.float32) for agent in self.agents}
        self.terminations = {agent: False for agent in self.agents}
        self.truncations = {agent: False for agent in self.agents}
        self.infos = {agent: {} for agent in self.agents}
        self.moves = {agent: 0 for agent in self.agents}
        self.agent_selection = self.agents[0]

    def step(self, action):
        agent = self.agent_selection
        if self.terminations[agent] or self.truncations[agent]:
            self._was_dead_step(action)
            return
        self._cumulative_rewards[agent] = np.zeros(2, dtype=np.float32)
        self.moves[agent] += 1
        for other in self.agents:
            self.rewards[other] = np.array([1.0, 0.0] if other == agent else [0.0, 1.0], dtype=np.float32)
        self.terminations["agent_a"] = self.moves["agent_a"] == 2
        self.truncations["agent_b"] = self.moves["agent_b"] == 4
        self._accumulate_rewards()
        live = [a for a in self.agents if a != agent and not (self.terminations[a] or self.truncations[a])]
        self.agent_selection = live[0] if live else agent
        self._deads_step_first()


def _action(env, agent, obs, rng):
    space = env.action_space(agent)
    if isinstance(obs, dict) and "action_mask" in obs:
        return int(rng.choice(np.flatnonzero(obs["action_mask"])))
    if isinstance(space, Box):
        return rng.uniform(space.low, space.high).astype(space.dtype)
    return int(rng.integers(space.n))


def _play(env, seed=0, last_calls=2):
    """Plays one episode, calling last() several times per turn like a logger or a second wrapper would.

    Returns the rewards seen at every turn, each agent's return and action count from the plain
    agent loop, and the ``infos["episode"]`` dicts in the order agents finished.
    """
    rng = np.random.default_rng(seed)
    env.reset(seed=seed)
    seen, returns, lengths, episodes = [], {}, {}, []
    for agent in env.agent_iter():
        for _ in range(last_calls):
            obs, reward, termination, truncation, info = env.last()
        seen.append(np.array(reward, dtype=np.float64))
        returns[agent] = returns.get(agent, 0) + np.asarray(reward, dtype=np.float64)
        if termination or truncation:
            episodes.append((agent, info.get("episode")))
            env.step(None)
        else:
            lengths[agent] = lengths.get(agent, 0) + 1
            env.step(_action(env, agent, obs, rng))
    return seen, returns, lengths, episodes


def _assert_stats(stats, returns, lengths):
    assert stats["r"].keys() == returns.keys()
    for agent, value in returns.items():
        np.testing.assert_allclose(stats["r"][agent], value, atol=1e-6)
    assert stats["l"] == lengths


@pytest.mark.parametrize("env_id", ["momaland/moconnect4-v0", "momaland/momultiwalker_stability-v0"])
def test_record_episode_statistics_matches_agent_loop(env_id):
    # moconnect4 is zero-sum (each player's return is the other's negated), momultiwalker is cooperative.
    env = RecordEpisodeStatistics(make("aec", env_id))
    _, returns, lengths, episodes = _play(env)

    if env_id == "momaland/moconnect4-v0":
        first, second = env.possible_agents
        assert np.any(returns[first] != 0)
        np.testing.assert_allclose(returns[first], -returns[second])
    # All agents end on the same step, so every agent's final turn reports the full episode.
    assert len(episodes) == len(env.possible_agents)
    for _, stats in episodes:
        _assert_stats(stats, returns, lengths)


def test_record_episode_statistics_agents_finishing_at_different_times():
    env = RecordEpisodeStatistics(_StaggeredEnv())
    _, returns, lengths, episodes = _play(env)

    assert lengths == {"agent_a": 2, "agent_b": 4}
    np.testing.assert_allclose(returns["agent_a"], [2, 1])
    np.testing.assert_allclose(returns["agent_b"], [4, 2])
    (first, early), (last, final) = episodes
    assert (first, last) == ("agent_a", "agent_b")
    assert early["l"]["agent_a"] == 2
    np.testing.assert_allclose(early["r"]["agent_a"], [2, 1])
    _assert_stats(final, returns, lengths)


def test_record_episode_statistics_reset_keeps_previous_episode_info():
    env = RecordEpisodeStatistics(make("aec", "momaland/moconnect4-v0"))
    _, _, _, episodes = _play(env)
    stats = episodes[-1][1]
    before = copy.deepcopy(stats)

    env.reset(seed=1)

    assert stats["l"] == before["l"]
    for agent in env.possible_agents:
        np.testing.assert_array_equal(stats["r"][agent], before["r"][agent])


def _normalize_all(env):
    # Same stacking as the NormalizeReward docstring example.
    for agent in env.possible_agents:
        for idx in range(env.reward_space(agent).shape[0]):
            env = NormalizeReward(env, agent, idx)
    return env


@pytest.mark.parametrize("stack", [False, True])
def test_normalize_reward_leaves_env_reward_unchanged(stack):
    base = make("aec", "momaland/momultiwalker_stability-v0")
    agent, idx = base.possible_agents[0], 1
    env = _normalize_all(base) if stack else NormalizeReward(base, agent, idx)
    rng = np.random.default_rng(0)
    env.reset(seed=0)
    normalized = False
    for current in env.agent_iter():
        raw = np.array(base.last()[1], copy=True)
        obs, first, termination, truncation, _ = env.last()
        first = np.array(first, copy=True)
        second = np.array(env.last()[1], copy=True)

        np.testing.assert_array_equal(base.last()[1], raw)
        np.testing.assert_array_equal(first, second)
        if not stack and current == agent:
            # Only objective idx of the chosen agent is scaled.
            np.testing.assert_array_equal(np.delete(first, idx), np.delete(raw, idx))
            assert np.sign(first[idx]) == np.sign(raw[idx])
            normalized |= bool(first[idx] != raw[idx])
        env.step(None if termination or truncation else _action(env, current, obs, rng))
    assert stack or normalized


def test_normalize_reward_does_not_depend_on_how_often_last_is_called():
    def rewards(last_calls):
        env = _normalize_all(make("aec", "momaland/momultiwalker_stability-v0"))
        return _play(env, last_calls=last_calls)[0]

    once, three_times = rewards(1), rewards(3)
    assert len(once) == len(three_times)
    for a, b in zip(once, three_times):
        np.testing.assert_array_equal(a, b)


def test_normalize_reward_reset_starts_from_the_new_reward():
    base = make("aec", "momaland/momultiwalker_stability-v0")
    agent = base.possible_agents[0]
    env = NormalizeReward(base, agent, 0)
    rng = np.random.default_rng(0)
    env.reset(seed=0)
    for current in env.agent_iter():
        obs, reward, termination, truncation, _ = env.last()
        if current == agent and reward[0] != 0:
            break
        env.step(None if termination or truncation else _action(env, current, obs, rng))
    assert reward[0] != 0

    env.reset(seed=1)

    assert env.agent_selection == agent
    assert base.last()[1][0] == 0
    assert env.last()[1][0] == 0
