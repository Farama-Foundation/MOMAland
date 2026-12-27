---
title: Making a Custom Environment
firstpage:
---
## Making a Custom Environment
### Setup pre-commit hooks
`pre-commit install` to initialize pre-commit hooks. `pip install pre-commit` if you don't have the package.
1. Create a new environment package in `momaland/envs/`
2. Create a new environment class in `momaland/envs/<env_name>/<env_name>.py`, this class should extend `MOParallelEnv` or `MOAECEnv`. Override the PettingZoo methods (see their [documentation](https://pettingzoo.farama.org/api/aec/)). Additionally, you should define a member `self.reward_spaces` that is a dictionary of space specifying the shape of the reward vector of each agent, as well as a method `reward_space(self, agent) -> Space` that returns the reward space of a given agent.
3. Keep the implementation class private. Define `_make_aec(**kwargs)` and, for environments with simultaneous actions, `_make_parallel(**kwargs)`. Use MOMAland's conversions such as `mo_parallel_to_aec` to preserve vector rewards.
4. Add the environment ID, implementation module relative to `momaland.envs`, and Parallel API support flag to `_ENVIRONMENTS` in `momaland/envs/__init__.py`.

   ```python
   ("momaland/my_env-v0", "my_env.my_env", True),
   ```

   Use `False` for AEC-only environments. PettingZoo loads the implementation on the first call to `make`.
5. Add the ID to the expected set in `tests/test_registration.py` and run `pytest tests` to check construction, API behavior, and vector rewards.

Users can then create the environment with `make`.

```python
from pettingzoo import make
import momaland

env = make("aec", "momaland/my_env-v0")
```
