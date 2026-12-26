# Parallel

## Usage

Parallel environments can be interacted with as follows:

```python
from pettingzoo import make

import momaland

# Select the parallel API explicitly.
parallel_env = make("parallel", "momaland/momultiwalker_stability-v0", render_mode="human")

observations, infos = parallel_env.reset(seed=42)
while parallel_env.agents:
    # this is where you would insert your policy
    actions = {agent: parallel_env.action_space(agent).sample() for agent in parallel_env.agents}

    # vec_reward is a dict[str, numpy array]
    observations, vec_rewards, terminations, truncations, infos = parallel_env.step(actions)
parallel_env.close()
```

In `Parallel`, the returned values of `observations`, `vec_rewards`, etc. are `dict` type, where the keys are agent names, and the values are the respective data. So for `vec_rewards`, the values are `numpy` arrays.

To convert each reward vector to a scalar, apply `LinearizeReward` before calling `reset`.

```python
import numpy as np
from momaland.utils.parallel_wrappers import LinearizeReward

parallel_env = make("parallel", "momaland/momultiwalker_stability-v0")
weights = {agent: np.array([0.7, 0.3]) for agent in parallel_env.possible_agents}
parallel_env = LinearizeReward(parallel_env, weights)
```

MOMAland environments extend the base `MOParallel` class, as opposed to PettingZoo’s base `Parallel` class. `MOParallel` extends `Parallel` and has a `reward_space` member.

For more detailed documentation on the Parallel API, [see the PettingZoo documentation](https://pettingzoo.farama.org/api/parallel/).

## MOParallelEnv

### *class* momaland.utils.env.MOParallelEnv

Overrides PZ types to enforce multi objective rewards.

## Attributes

#### MOParallelEnv.agents *: list[AgentID]*

A list of the names of all current agents, typically integers. These may be changed as an environment progresses (i.e. agents can be added or removed).

* **Type:**
  list[AgentID]

#### MOParallelEnv.num_agents

The length of the agents list.

* **Type:**
  int

#### MOParallelEnv.possible_agents *: list[AgentID]*

A list of all possible_agents the environment could generate. Equivalent to the list of agents in the observation and action spaces. This cannot be changed through play or resetting.

* **Type:**
  list[AgentID]

#### MOParallelEnv.max_num_agents

The length of the possible_agents list.

* **Type:**
  int

#### MOParallelEnv.observation_spaces *: dict[AgentID, Space[ObsType]]*

A dict of the observation spaces of every agent, keyed by name. This cannot be changed through play or resetting.

* **Type:**
  Dict[AgentID, gym.spaces.Space]

#### MOParallelEnv.action_spaces *: dict[AgentID, Space[ActionType]]*

A dict of the action spaces of every agent, keyed by name. This cannot be changed through play or resetting.

* **Type:**
  Dict[AgentID, gym.spaces.Space]

#### MOParallelEnv.reward_spaces *: Dict[AgentID, Space]*

A dict of the reward spaces of every agent, keyed by name. This cannot be changed through play or resetting.

* **Type:**
  Dict[AgentID, gym.spaces.Space]

## Methods

#### MOParallelEnv.step(actions: dict[AgentID, ActionType]) → tuple[dict[AgentID, ObsType], dict[AgentID, float], dict[AgentID, bool], dict[AgentID, bool], dict[AgentID, dict[str, Any]]]

Receives a dictionary of actions keyed by the agent name.

Returns the observation dictionary, reward dictionary, terminated dictionary, truncated dictionary
and info dictionary, where each dictionary is keyed by the agent.

#### MOParallelEnv.reset(seed: int | None = None, options: dict[str, Any] | None = None) → tuple[dict[AgentID, ObsType], dict[AgentID, dict[str, Any]]]

Resets the environment.

And returns a dictionary of observations (keyed by the agent name)

#### MOParallelEnv.render() → None | ndarray | str | list[Any]

Displays a rendered frame from the environment, if supported.

Alternate render modes in the default environments are ‘rgb_array’
which returns a numpy array and is supported by all environments outside
of classic, and ‘ansi’ which returns the strings printed
(specific to classic environments).

#### MOParallelEnv.close()

Closes any resources that should be released.

Closes the rendering window, subprocesses, network connections,
or any other resources that should be released.

#### MOParallelEnv.state() → ndarray

Returns the state.

State returns a global view of the environment appropriate for
centralized training decentralized execution methods like QMIX

#### MOParallelEnv.observation_space(agent: AgentID) → Space[ObsType]

Takes in agent and returns the observation space for that agent.

MUST return the same value for the same agent name

Default implementation is to return the observation_spaces dict

#### MOParallelEnv.action_space(agent: AgentID) → Space[ActionType]

Takes in agent and returns the action space for that agent.

MUST return the same value for the same agent name

Default implementation is to return the action_spaces dict

#### MOParallelEnv.reward_space(agent: AgentID) → Space

Takes in agent and returns the reward space for that agent.

MUST return the same value for the same agent name

Default implementation is to return the reward_spaces dict
