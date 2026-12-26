"""Generate GIFs for MOMAland environments that support RGB rendering."""

import sys
from contextlib import closing

from pettingzoo import aec_registry, make
from PIL import Image

from momaland.utils.registration import env_id_to_name, normalize_env_id


def generate_gif(env_id):
    """Record up to 100 cycles and save the GIF under the legacy environment name."""
    env_id = normalize_env_id(env_id)
    # Some environments reject an unsupported render mode during construction.
    with closing(make("aec", env_id)) as preview:
        if "rgb_array" not in preview.metadata["render_modes"]:
            print(f"Skipping {env_id} because it does not support rgb_array rendering.")
            return

    with closing(make("aec", env_id, render_mode="rgb_array")) as env:
        env.reset()
        frames = []
        for _ in range(100):
            for agent in env.agent_iter(env.num_agents):
                obs, _, terminated, truncated, info = env.last()
                mask = obs.get("action_mask") if isinstance(obs, dict) else info.get("action_mask")
                action = None if terminated or truncated else env.action_space(agent).sample(mask=mask)
                env.step(action)
            if not env.agents:
                break
            frames.append(Image.fromarray(env.render()))

    if frames:
        frames[0].save(f"{env_id_to_name(env_id)}.gif", save_all=True, append_images=frames[1:], duration=40, loop=0)


if __name__ == "__main__":
    name = sys.argv[1]
    if name == "all":
        for env_id in sorted(aec_registry):
            if env_id.startswith("momaland/"):
                generate_gif(env_id)
    else:
        generate_gif(name)
