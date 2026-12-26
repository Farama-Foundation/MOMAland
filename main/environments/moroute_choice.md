# MO-RouteChoice

![image](_static/gifs/moroute_choice.gif)

|                   |                                             |
|-------------------|---------------------------------------------|
| Agents names      | `agent_i for i in [0, 4199]`                |
| Action Space      | Discrete(3)                                 |
| Observation Space | Discrete(1)                                 |
| Reward Space      | Box(-3.0, 0.0, (2,), float32)               |
| Create            | `make("aec", "momaland/moroute_choice-v0")` |

A `Parallel` environment where drivers choose routes to minimize travel time and monetary cost.

The default network illustrates Braess’ paradox. As more drivers take the cross-link,
congestion can increase the mean travel time even though each driver has more routes to choose from.

## Observation Space

The observation is always zero, represented by `Discrete(1)`.

## Action Space

Each action selects a route between the driver’s origin and destination.
The number of available routes depends on that pair.

## Reward Space

Each driver receives a vector containing negative normalized travel time and negative normalized toll cost.

## Starting State

Drivers are assigned to origin and destination pairs with at least one route.
Reset clears all link flows and the mean travel time.

## Episode Termination

Each episode ends after all drivers select a route and receive their rewards.

## Episode Truncation

Episodes are never truncated.

## Rendering

In `"human"` mode the window shows a directed road network. Use `"rgb_array"` for a NumPy frame.
Green and red rings identify origins and destinations. Split rings mark nodes that serve both roles.
Unused roads are gray. Colored arrows grow wider from low to peak flow relative to the busiest
road in the frame. Small graphs show driver counts where space permits. Dense graphs omit labels.

## Arguments

- `render_mode (str, optional)`: The mode to display the rendering of the environment. Can be `"human"`, `"rgb_array"` or `None`.
- `problem_name (str, optional)`: The name of the road network that will be used.
- `num_agents (int, optional)`: The number of drivers in the network.
- `toll_mode (str, optional)`: The tolling mode that is used, tolls are either placed randomly “random” or using marginal cost tolling “mct”.
- `random_toll_percentage (float, optional)`: In the case of random tolling the percentage of roads that will be taxed.
- `num_timesteps (int, optional)`: The number of timesteps (stateless, therefore always 1 timestep).

## Credits

The code was adapted from [codebase of “Toll-Based Learning for Minimising Congestion under Heterogeneous Preferences”](https://github.com/goramos/marl-route-choice).
