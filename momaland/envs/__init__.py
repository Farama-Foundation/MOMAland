"""Register MOMAland environments without loading their implementations."""

from pettingzoo import register

from momaland.envs import beach as beach


# Environment ID, implementation module relative to momaland.envs, Parallel API support.
_ENVIRONMENTS = (
    ("momaland/mobeach-v0", "beach.beach", True),
    ("momaland/mobreakthrough-v0", "breakthrough.breakthrough", False),
    ("momaland/moconnect4-v0", "connect4.connect4", False),
    ("momaland/catch-v0", "crazyrl.catch.catch", True),
    ("momaland/escort-v0", "crazyrl.escort.escort", True),
    ("momaland/surround-v0", "crazyrl.surround.surround", True),
    ("momaland/mogem_mining-v0", "gem_mining.gem_mining", True),
    ("momaland/moingenious-v0", "ingenious.ingenious", False),
    ("momaland/moitem_gathering-v0", "item_gathering.item_gathering", True),
    ("momaland/momultiwalker_stability-v0", "multiwalker_stability.momultiwalker_stability", True),
    ("momaland/mopistonball-v0", "pistonball.pistonball", True),
    ("momaland/moroute_choice-v0", "route_choice.route_choice", True),
    ("momaland/mosame_game-v0", "samegame.same_game", False),
)

for _id, _module, _parallel in _ENVIRONMENTS:
    register("aec", _id, entry_point=f"momaland.envs.{_module}:_make_aec")
    if _parallel:
        register("parallel", _id, entry_point=f"momaland.envs.{_module}:_make_parallel")
