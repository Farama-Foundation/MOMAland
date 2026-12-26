![Multiple agents collaborating for various trade-offs](_static/walkers_pf.gif)

MOMAland provides multi-agent environments where each agent can pursue several objectives. The environments follow the [PettingZoo APIs](https://pettingzoo.farama.org/) and return a NumPy array of rewards for each agent.

# API

Import `momaland` to register its environments, then use PettingZoo’s `make` function. The first argument selects `"aec"` or `"parallel"` and the second is a namespaced environment ID. You can also use `from momaland import make` to register the environments and import the same function in one step.

```python
import numpy as np
from pettingzoo import make

import momaland

# Select the AEC API explicitly.
env = make("aec", "momaland/momultiwalker_stability-v0", render_mode="human")

env.reset(seed=42)
for agent in env.agent_iter():
    # vec_reward is a numpy array
    observation, vec_reward, termination, truncation, info = env.last()

    if termination or truncation:
        action = None
    else:
        action = env.action_space(agent).sample() # this is where you would insert your policy

    env.step(action)
env.close()

# Optionally, convert the reward vector to a scalar using different weights for each agent.
from momaland.utils.aec_wrappers import LinearizeReward

weights = {
    "walker_0": np.array([0.7, 0.3]),
    "walker_1": np.array([0.5, 0.5]),
    "walker_2": np.array([0.2, 0.8]),
}
env = make("aec", "momaland/momultiwalker_stability-v0")
env = LinearizeReward(env, weights)
env.close()
```

For details on multi-objective multi-agent RL definitions, see [Multi-Objective Multi-Agent Decision Making: A Utility-based Analysis and Survey](https://arxiv.org/abs/1909.02964).

You can also check more examples in this Colab notebook! [![MOMAland Demo in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Farama-Foundation/momaland/blob/main/momaland_demo.ipynb)

# Install

To install MOMAland, use:

```bash
pip install momaland
```

This does not include dependencies for all components of MOMAland (not everything is required for the basic usage, and some can be problematic to install on certain systems).

- `pip install "momaland[testing]"` to install dependencies for API testing.
- `pip install "momaland[learning]"` for learning dependencies. The `all` extra also includes these dependencies.

MOMAland uses **pygame-ce**. It provides the `pygame` import. Installing classic pygame in the same environment can overwrite its files.

MOMAPPO and the MORL examples also need MORL-Baselines. Until [its pygame-ce fix](https://github.com/LucasAlegre/morl-baselines/pull/198) is released, install the full learning setup from the root of this repository in a fresh virtual environment.

```bash
pip install -e ".[all]" -r requirements-learning.txt
```

# Citing

If you use this repository in your research, please cite:

```bibtex
@article{felten2026momaland,
  title   = {{MOMAland}: A Set of Benchmarks for Multi-Objective Multi-Agent Reinforcement Learning},
  author  = {Florian Felten and Umut Ucak and Hicham Azmani and Gao Peng and Willem Röpke and Hendrik Baier and Patrick Mannion and Diederik M. Roijers and Jordan K. Terry and El-Ghazali Talbi and Grégoire Danoy and Ann Nowé and Roxana R\u{a}dulescu},
  journal = {Journal of Data-centric Machine Learning Research},
  year    = {2026},
  volume  = {3},
  number  = {15},
  pages   = {1--49},
  url     = {https://openreview.net/forum?id=vzHLRK0sSp}
}
```
