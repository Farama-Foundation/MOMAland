"""Register MOMAland environments without loading their implementations."""

from pettingzoo import register

from momaland.envs import beach as beach


# Versioned factory module relative to momaland.envs, and whether it exports parallel_env.
_ENVIRONMENTS = (
    ("beach.mobeach_v0", True),
    ("breakthrough.mobreakthrough_v0", False),
    ("connect4.moconnect4_v0", False),
    ("crazyrl.catch.catch_v0", True),
    ("crazyrl.escort.escort_v0", True),
    ("crazyrl.surround.surround_v0", True),
    ("gem_mining.mogem_mining_v0", True),
    ("ingenious.moingenious_v0", False),
    ("item_gathering.moitem_gathering_v0", True),
    ("multiwalker_stability.momultiwalker_stability_v0", True),
    ("pistonball.mopistonball_v0", True),
    ("route_choice.moroute_choice_v0", True),
    ("samegame.mosame_game_v0", False),
)

for _module, _parallel in _ENVIRONMENTS:
    _name, _version = _module.rsplit(".", 1)[1].rsplit("_v", 1)
    _id = f"momaland/{_name}-v{_version}"
    register("aec", _id, entry_point=f"momaland.envs.{_module}:env")
    if _parallel:
        register("parallel", _id, entry_point=f"momaland.envs.{_module}:parallel_env")
