# MO-Ingenious

|                   |                                                                                                                                                                                       |
|-------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Agents names      | `agent_i for i in [0, 1]`                                                                                                                                                             |
| Action Space      | Discrete(2880)                                                                                                                                                                        |
| Observation Space | Dict(‘action_mask’: Box(0, 1, (2880,), int8), ‘observation’: Dict(‘board’: Box(0.0, 6.0, (11, 11), float32), ‘racks’: Box(0, 6, (6, 2), int32), ‘scores’: Box(0, 18, (2, 6), int32))) |
| Reward Space      | Box(0.0, 18.0, (6,), float32)                                                                                                                                                         |
| Import            | `momaland.envs.moingenious_v0`                                                                                                                                                        |

Environment for the Ingenious board game.
