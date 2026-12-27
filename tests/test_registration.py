"""Exercise PettingZoo registration and MOMAland's vector reward factories."""

import subprocess
import sys
from importlib import import_module
from importlib.util import find_spec

import numpy as np
import pytest
from pettingzoo import AECEnv, ParallelEnv, aec_registry, make, parallel_registry
from pettingzoo.env_registry.exceptions import NameNotFound, PettingZooRegistryError

from momaland.learning.iql.tabular_bpd import TabularMOBeachDomainWrapper
from momaland.learning.morl.sa_env_factory import make_single_agent_bpd_env
from momaland.utils.registration import env_id_to_name, normalize_env_id


PARALLEL_IDS = {
    "momaland/mobeach-v0",
    "momaland/catch-v0",
    "momaland/escort-v0",
    "momaland/surround-v0",
    "momaland/mogem_mining-v0",
    "momaland/moitem_gathering-v0",
    "momaland/momultiwalker_stability-v0",
    "momaland/mopistonball-v0",
    "momaland/moroute_choice-v0",
}
AEC_ONLY_IDS = {
    "momaland/mobreakthrough-v0",
    "momaland/moconnect4-v0",
    "momaland/moingenious-v0",
    "momaland/mosame_game-v0",
}
AEC_IDS = PARALLEL_IDS | AEC_ONLY_IDS


def _momaland_ids(registry):
    return {key for key in registry if key.startswith("momaland/")}


def test_registry_coverage():
    assert _momaland_ids(aec_registry) == AEC_IDS
    assert _momaland_ids(parallel_registry) == PARALLEL_IDS


@pytest.mark.parametrize("env_id", sorted(AEC_IDS))
def test_private_entry_points(env_id):
    module_name, attr = aec_registry[env_id].entry_point.split(":")
    assert attr.startswith("_")
    if env_id in PARALLEL_IDS:
        assert parallel_registry[env_id].entry_point.startswith(f"{module_name}:_")
    package = module_name.rsplit(".", 1)[0]
    assert find_spec(f"{package}.{env_id_to_name(env_id)}") is None
    module = import_module(module_name)
    for name, value in vars(module).items():
        if isinstance(value, type) and value.__module__ == module_name and issubclass(value, (AECEnv, ParallelEnv)):
            assert name.startswith("_")
    for name in ("env", "raw_env", "parallel_env"):
        assert not hasattr(module, name)


def test_import_does_not_load_environment_implementations():
    script = """
import sys

import momaland
import pettingzoo

assert not hasattr(momaland, "make")
assert momaland.envs.beach
assert "momaland/mobeach-v0" in pettingzoo.aec_registry
assert "momaland/mobeach-v0" in pettingzoo.parallel_registry
assert not any(name.startswith("momaland.envs.") and name != "momaland.envs.beach" for name in sys.modules)
"""
    subprocess.run([sys.executable, "-c", script], check=True)


@pytest.mark.parametrize("size,agents", [("small", 10), ("large", 50)])
def test_centralised_beach_factory(size, agents):
    env = make_single_agent_bpd_env(size)
    try:
        assert env.unwrapped.metadata["name"] == "mobeach_v0"
        assert len(env.possible_agents) == agents
        env.reset(seed=42)
        _, reward, *_ = env.step(env.action_space.sample())
        assert reward.shape == (2,)
    finally:
        env.close()


@pytest.mark.parametrize("env_id", sorted(AEC_IDS))
def test_aec_factory(env_id):
    env = make("aec", env_id, render_mode=None)
    try:
        assert isinstance(env, AECEnv)
        env.reset(seed=42)
        for agent in env.agent_iter(env.num_agents):
            observation, reward, terminated, truncated, info = env.last()
            assert isinstance(reward, np.ndarray)
            assert reward.shape == env.unwrapped.reward_space(agent).shape
            mask = observation.get("action_mask") if isinstance(observation, dict) else None
            action = None if terminated or truncated else env.action_space(agent).sample(mask)
            env.step(action)
    finally:
        env.close()


@pytest.mark.parametrize("env_id", sorted(PARALLEL_IDS))
def test_parallel_factory(env_id):
    env = make("parallel", env_id, render_mode=None)
    try:
        assert isinstance(env, ParallelEnv)
        env.reset(seed=42)
        actions = {agent: env.action_space(agent).sample() for agent in env.agents}
        _, rewards, _, _, _ = env.step(actions)
        for agent, reward in rewards.items():
            assert isinstance(reward, np.ndarray)
            assert reward.shape == env.unwrapped.reward_space(agent).shape
    finally:
        env.close()


@pytest.mark.parametrize("api", ["aec", "parallel"])
def test_kwargs_reach_environment(api):
    env = make(api, "momaland/moitem_gathering-v0", num_timesteps=3, render_mode=None)
    try:
        assert env.unwrapped.num_timesteps == 3
    finally:
        env.close()


def test_tabular_beach_wraps_registered_environment():
    env = make("parallel", "momaland/mobeach-v0", num_timesteps=1)
    constants = (0, 1, 0, 1)
    wrapped = TabularMOBeachDomainWrapper(env, local_constants=constants, global_constants=constants)
    try:
        observations, _ = wrapped.reset(seed=42)
        for agent, obs in observations.items():
            assert wrapped.observation_space(agent).contains(obs)
        actions = {a: wrapped.action_space(a).sample() for a in wrapped.agents}
        _, rewards, _, _, infos = wrapped.step(actions)
        assert all(rewards[a].shape == (2,) and "g_mix" in infos[a] for a in actions)
    finally:
        wrapped.close()


@pytest.mark.parametrize("env_id", sorted(AEC_ONLY_IDS))
def test_unsupported_parallel_factory(env_id):
    with pytest.raises(NameNotFound):
        make("parallel", env_id)


@pytest.mark.parametrize(
    "env_id",
    [
        "moitem_gathering_v0",
        "moitem_gathering-v0",
        "momaland/moitem_gathering_v0",
        "momaland/moitem_gathering-v0",
        "momaland/moitem_gathering",
    ],
)
def test_legacy_cli_ids(env_id):
    assert normalize_env_id(env_id) == "momaland/moitem_gathering-v0"
    assert env_id_to_name(env_id) == "moitem_gathering_v0"
    env = make("parallel", normalize_env_id(env_id), num_timesteps=1)
    try:
        env.reset(seed=42)
        actions = {agent: env.action_space(agent).sample() for agent in env.agents}
        _, _, terminations, truncations, _ = env.step(actions)
        assert all(terminations[agent] or truncations[agent] for agent in actions)
    finally:
        env.close()


@pytest.mark.parametrize("env_id", ["../mobeach_v0", "momaland/../mobeach_v0", "other/mobeach-v0"])
def test_reject_non_momaland_paths(env_id):
    with pytest.raises(PettingZooRegistryError):
        env_id_to_name(env_id)
