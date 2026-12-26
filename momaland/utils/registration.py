"""Resolve environment IDs for MOMAland command-line tools."""

from pettingzoo import spec


def normalize_env_id(env_id: str) -> str:
    """Resolve a legacy name or registry ID to a versioned ID such as ``momaland/mobeach-v0``."""
    # All MOMAland environments support AEC. PettingZoo handles both _vN and -vN suffixes.
    name = env_id.removeprefix("momaland/")
    return spec("aec", f"momaland/{name}").id


def env_id_to_name(env_id: str) -> str:
    """Return the legacy name for checkpoint directories, run names and GIF files."""
    name, version = normalize_env_id(env_id).removeprefix("momaland/").rsplit("-v", 1)
    return f"{name}_v{version}"
