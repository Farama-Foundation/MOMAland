[![Python](https://img.shields.io/pypi/pyversions/momaland.svg)](https://pypi.org/project/momaland/)
[![PyPI version](https://img.shields.io/pypi/v/momaland.svg)](https://pypi.org/project/momaland/)
[![Tests](https://img.shields.io/github/actions/workflow/status/Farama-Foundation/MOMAland/test.yml?branch=main&label=tests)](https://github.com/Farama-Foundation/MOMAland/actions/workflows/test.yml)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit&logoColor=white)](https://pre-commit.com/)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

<p align="center">
  <a href="https://momaland.farama.org/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="docs/_static/img/momaland-text-transparent-white.png">
      <source media="(prefers-color-scheme: light)" srcset="docs/_static/img/momaland-text-transparent.png">
      <img alt="MOMAland" src="https://raw.githubusercontent.com/Farama-Foundation/MOMAland/main/docs/_static/img/momaland-text-transparent.png" width="500px">
    </picture>
  </a>
</p>

<!-- start elevator-pitch -->
MOMAland provides multi-agent environments where each agent can pursue several objectives. The environments follow the [PettingZoo APIs](https://pettingzoo.farama.org/) and return a NumPy array of rewards for each agent.

<!-- end elevator-pitch -->

[Documentation](https://momaland.farama.org/) · [PyPI](https://pypi.org/project/momaland/) · [Contribute to docs](docs/README.md) · [Issues](https://github.com/Farama-Foundation/MOMAland/issues) · [Farama Discord](https://discord.gg/PfR7a79FpQ)

## Environments
MOMAland includes environments taken from the MOMARL literature, as well as multi-objective versions of classical environments, such as SISL or Butterfly.
The full list of environments is available at https://momaland.farama.org/environments/all-envs/.

## Installation
<!-- start install -->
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
<!-- end install -->

## API
<!-- start snippet-usage -->
Import `momaland` to register its environments, then use PettingZoo's `make` function. The first argument selects `"aec"` or `"parallel"` and the second is a namespaced environment ID.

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
<!-- end snippet-usage -->

MOMAland requires PettingZoo 1.27.0 or newer. Replace versioned module imports,
direct constructors and the `momaland.make` alias with `import momaland` and
`pettingzoo.make`. Pass environment options by keyword. Use `env.unwrapped`
to inspect the underlying environment.
Training scripts also accept legacy IDs such as `moitem_gathering_v0`.

All 13 environments support AEC. The parallel API supports `mobeach`,
`momultiwalker_stability`, `catch`, `surround`, `escort`, `moitem_gathering`,
`mopistonball`, `moroute_choice`, and `mogem_mining`. Use the `momaland/` prefix
and `-v0` suffix, for example `momaland/mobeach-v0`. `moingenious`, `moconnect4`,
`mobreakthrough`, and `mosame_game` support AEC only.

## Learning Algorithms
<!-- start learning-algorithms -->
We provide a set of learning algorithms that are compatible with the MOMAland environments. The learning algorithms are implemented in the [learning/](https://github.com/Farama-Foundation/momaland/tree/main/momaland/learning) directory. To keep everything as self-contained as possible, each algorithm is implemented as a single-file (close to [cleanRL's philosophy](https://github.com/vwxyzjn/cleanrl/tree/master)).

Nevertheless, we reuse tools provided by other libraries, like multi-objective evaluations and performance indicators from [MORL-Baselines](https://github.com/LucasAlegre/morl-baselines).

Here is a list of algorithms that are currently implemented:

| **Name**                                                                                                                                                                                                                                                            | Single/Multi-policy | Reward     | Utility             | Observation space | Action space | Paper |
|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|---------------------|------------|---------------------|-------------------|--------------|-------|
| MOMAPPO (OLS) [continuous](https://github.com/Farama-Foundation/momaland/blob/main/momaland/learning/cooperative_momappo/continuous_momappo.py),<br/> [discrete](https://github.com/Farama-Foundation/momaland/blob/main/momaland/learning/cooperative_momappo/discrete_momappo.py) | Multi               | Team       | Team / Linear       | Any               | Any          |       |
| [Scalarized IQL](https://github.com/Farama-Foundation/momaland/tree/main/momaland/learning/iql)                                                                                                                                                                     | Single              | Individual | Individual / Linear | Discrete          | Discrete     |       |
| [Centralization wrapper](https://github.com/Farama-Foundation/momaland/blob/main/momaland/utils/parallel_wrappers.py#L149)                                                                                                                                          | Any                 | Team       | Team / Any          | Discrete          | Discrete     |       |
| [Linearization wrapper](https://github.com/Farama-Foundation/momaland/blob/main/momaland/utils/parallel_wrappers.py#L49)                                                                                                                                            | Single              | Any        | Individual / Linear | Any               | Any          |       |


<!-- end learning-algorithms -->

## Environment Versioning
MOMAland keeps strict versioning for reproducibility reasons. Registry IDs end in a version suffix such as `-v0` and legacy training IDs use `_v0`.  When changes are made to environments that might impact learning results, the number is increased by one to prevent potential confusion.

## Development Roadmap
We have a roadmap for future development available [here](https://github.com/Farama-Foundation/momaland/issues/56).

## Project Maintainers
Project Managers:  Roxana Radulescu (@rradules)

Maintenance for this project is also contributed by the broader Farama team: [farama.org/team](https://farama.org/team).

## Citation
<!-- start citation -->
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
<!-- end citation -->
