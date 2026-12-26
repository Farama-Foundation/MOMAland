"""Generate GIFs for MOMAland environments that support RGB rendering."""

import argparse
from contextlib import closing

from pettingzoo import aec_registry, make
from PIL import Image

from momaland.utils.registration import env_id_to_name, normalize_env_id


def _route_choice_frames(env):
    """Show how travel time changes as drivers switch to the cross-link in the default Braess network."""
    # Each step ends an episode. Vary the share using route 0 from 0% to 100% and back,
    # splitting the remaining drivers evenly between the two direct routes.
    for share in [*range(10), *range(10, 0, -1)]:
        env.reset(seed=42)
        crossing = len(env.agents) * share // 10
        actions = {agent: 0 if i < crossing else 1 + i % 2 for i, agent in enumerate(env.agents)}
        env.step(actions)
        yield Image.fromarray(env.render())


def _aec_frames(env):
    """Sample one action per agent and record one frame per cycle."""
    env.reset(seed=42)
    for i, agent in enumerate(env.possible_agents):
        env.action_space(agent).seed(42 + i)
    for _ in range(100):
        for agent in env.agent_iter(env.num_agents):
            obs, _, terminated, truncated, info = env.last()
            mask = obs.get("action_mask") if isinstance(obs, dict) else info.get("action_mask")
            action = None if terminated or truncated else env.action_space(agent).sample(mask=mask)
            env.step(action)
        if not env.agents:
            break
        yield Image.fromarray(env.render())


def generate_gif(env_id, *, output=None):
    """Record up to 100 cycles. By default the filename uses the legacy environment name."""
    env_id = normalize_env_id(env_id)
    # Some environments reject an unsupported render mode during construction.
    with closing(make("aec", env_id)) as preview:
        if "rgb_array" not in preview.metadata["render_modes"]:
            print(f"Skipping {env_id} because it does not support rgb_array rendering.")
            return

    # Beach normally ends after one step. Give the demo time to show movement between sections.
    kwargs = {"num_timesteps": 40, "num_agents": 60, "capacity": 11} if env_id == "momaland/mobeach-v0" else {}
    # Route choice takes a single joint action from all 4,200 drivers.
    api, rollout = ("parallel", _route_choice_frames) if env_id == "momaland/moroute_choice-v0" else ("aec", _aec_frames)
    with closing(make(api, env_id, render_mode="rgb_array", **kwargs)) as env:
        duration = round(1000 / env.metadata.get("render_fps", 25))
        frames = list(rollout(env))

    if frames:
        frames[0].save(
            output or f"{env_id_to_name(env_id)}.gif", save_all=True, append_images=frames[1:], duration=duration, loop=0
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("env_id", help="Environment ID, legacy name, or all")
    parser.add_argument("--output", help="Output GIF path for one environment")
    args = parser.parse_args()
    if args.env_id == "all":
        if args.output:
            parser.error("--output requires a single environment")
        for env_id in sorted(aec_registry):
            if env_id.startswith("momaland/"):
                generate_gif(env_id)
    else:
        generate_gif(args.env_id, output=args.output)
