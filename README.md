<p align="center">
 <img width="350px" src="docs/img/rware.png" align="center" alt="Multi-Robot Warehouse (RWARE)" />
 <p align="center">A multi-agent reinforcement learning environment</p>
</p>

[![Maintenance](https://img.shields.io/badge/Maintained%3F-yes-green.svg)](https://GitHub.com/Naereen/StrapDown.js/graphs/commit-activity)
[![GitHub license](https://img.shields.io/github/license/Naereen/StrapDown.js.svg)](https://github.com/Naereen/StrapDown.js/blob/master/LICENSE)

> [!CAUTION]
> The RWARE environment was updated to support the new [Gymnasium](https://gymnasium.farama.org/) interface in replacement of the deprecated `gym=0.21` dependency (many thanks @LukasSchaefer). For backwards compatibility, please see [Gymnasium compatibility documentation](https://gymnasium.farama.org/content/gym_compatibility/) or use version v1.0.3 of the repository. The main changes to the interface are as follows:
> - `obss = env.reset()` --> `obss, info = env.reset()`
> - `obss, rewards, dones, info = env.step(actions)` --> `obss, rewards, done, truncated, info = env.step(actions)`
> - `done` is given as single boolean value instead of one `bool` value per agent
> - You can give the reset function a particular seed with `obss, info = env.reset(seed=42)` to initialise a particular episode.


<h1>Table of Contents</h1>

- [Environment Description](#environment-description)
  - [What does it look like?](#what-does-it-look-like)
  - [Action Space](#action-space)
  - [Observation Space](#observation-space)
  - [Dynamics: Collisions](#dynamics-collisions)
  - [Rewards](#rewards)
- [Environment Parameters](#environment-parameters)
  - [Naming Scheme](#naming-scheme)
  - [Custom layout](#custom-layout)
- [Installation](#installation)
- [Getting Started](#getting-started)
- [Human Play](#human-play)
- [Please Cite](#please-cite)


# Environment Description

The multi-robot warehouse (RWARE) environment simulates a warehouse with robots moving and delivering requested goods. The simulator is inspired by real-world applications, in which robots pick-up shelves and deliver them to a workstation. Humans access the content of a shelf, and then robots can return them to empty shelf locations.

The environment is configurable: it allows for different sizes (difficulty), number of agents, communication capabilities, and reward settings (cooperative/individual). Of course, the parameters used in each experiment must be clearly reported to allow for fair comparisons between algorithms.

## What does it look like?

Below is an illustration of a small (10x20) warehouse with four trained agents. Agents have been trained with the SEAC algorithm [[2](#please-cite)]. This visualisation can be achieved using the `env.render()` function as described later.

<p align="center">
 <img width="450px" src="docs/img/rware.gif" align="center" alt="Multi-Robot Warehouse (RWARE) illustration" />
</p>


## Action Space
In this simulation, robots have the following discrete action space:

A={ No-op, Forward, Turn Left, Turn Right, Load/Unload Shelf }

The actions are indexed from 0 to 4 in this order (see `rware.warehouse.Action`). Forward moves the robot one cell in the direction it is facing, and the turns rotate it in place. Loading/Unloading only works when an agent is beneath a shelf on one of the predesignated locations.

With `msg_bits > 0`, the action of each agent is a `MultiDiscrete([5, 2, ..., 2])`: the movement action followed by the bits of the message it shares with nearby agents.

## Observation Space
The observation of an agent is partially observable and consists of a 3x3 (configurable) square centred on the agent. Inside this limited grid, all entities are observable:
- The location, the rotation and whether the agent is carrying a shelf.
- The location and rotation of other robots.
- Shelves and whether they are currently in the request queue.

The square has a side of `2 * sensor_range + 1` cells (`sensor_range=1` by default). By default (`ObservationType.FLATTENED`), each agent observes a vector of length `8 + (2 * sensor_range + 1) ** 2 * (7 + msg_bits)`, i.e. 71 for the registered environments. It starts with the agent's own state:

| Size | Content |
|------|---------|
| 2 | Location `x, y`: column from the left and row from the top (scaled to `[0, 1]` with `normalised_coordinates=True`) |
| 1 | Whether the agent carries a shelf |
| 4 | Direction, one-hot in the order up, down, left, right |
| 1 | Whether the agent is on a corridor (highway) cell |

It continues with the following for each cell of the square, read row by row from the top-left corner (the agent's own cell is the middle one):

| Size | Content |
|------|---------|
| 1 | Whether an agent is in the cell |
| 4 | Direction of that agent, one-hot (up if the cell is empty) |
| `msg_bits` | Message of that agent (zeros if the cell is empty) |
| 1 | Whether a shelf is in the cell |
| 1 | Whether that shelf is requested |

Cells outside the warehouse are observed as empty. Absolute positions of other agents and shelves are not part of the observation.

`ObservationType.DICT` gives the same information as a dictionary with a `"self"` entry (`location`, `carrying_shelf`, `direction`, `on_highway`) and a `"sensors"` tuple with one dictionary per cell (`has_agent`, `direction`, `local_message` if `msg_bits > 0`, `has_shelf`, `shelf_requested`). Flattening it with `gymnasium.spaces.flatten` gives the vector above.

`ObservationType.IMAGE` gives each agent an array of shape `(len(image_observation_layers), 2 * sensor_range + 1, 2 * sensor_range + 1)`, with one channel per layer in `image_observation_layers` (by default shelves, requested shelves, agents, goals and accessible cells; see `rware.warehouse.ImageLayer`). With `image_observation_directional=True` (default), the image is rotated so that the agent faces up. `ObservationType.IMAGE_DICT` returns `{"image": ..., "features": ...}`, where the features are the agent's direction (one-hot), whether it is on a corridor cell and whether it carries a shelf. Calling `rware.image_registration()` registers these variants, e.g. `rware-img-tiny-2ag-v2` and `rware-imgdict-tiny-2ag-v2` (`rware-img-Nd-tiny-2ag-v2` for non-directional images).

## Dynamics: Collisions
The dynamics of the environment are also of particular interest. Like a real, 3-dimensional warehouse, the robots can move beneath the shelves. Of course, when the robots are loaded, they must use the corridors, avoiding any standing shelves.

Any collisions are resolved in a way that allows for maximum mobility. When two or more agents attempt to move to the same location, we prioritise the one that also blocks others. Otherwise, the selection is done arbitrarily. The visuals below demonstrate the resolution of various collisions.

 Example 1                 |   Example 2               | Example 3
:-------------------------:|:-------------------------:|:-------------------------:
![](docs/img/collision1.gif)  |  ![](docs/img/collision2.gif)  |  ![](docs/img/collision3.gif)

## Rewards
At each time a set number of shelves R is requested. When a requested shelf is brought to a goal location, another shelf is uniformly sampled and added to the current requests. Agents are rewarded for successfully delivering a requested shelf to a goal location, with a reward of 1. A significant challenge in these environments is for agents to deliver requested shelves but also finding an empty location to return the previously delivered shelf. Having multiple steps between deliveries leads a very sparse reward signal.

# Environment Parameters

The multi-robot warehouse task is parameterised by:

- The size of the warehouse which is preset to either tiny (10x11), small (10x20), medium (16x20), or large (16x29).
- The number of agents N.
- The number of requested shelves R. By default R=N, but easy and hard variations of the environment use R = 2N and R = N/2, respectively.

Note that R directly affects the difficulty of the environment. A small R, especially on a larger grid, dramatically affects the sparsity of the reward and thus exploration: randomly bringing the correct shelf becomes increasingly improbable.

## Naming Scheme

While RWARE allows fine tuning of multiple parameters when using the Warehouse class, it also registers multiple default environments with Gymnasium for simplicity.

The registered names look like `rware-tiny-2ag-v2` and might seem cryptic in the beginning, but it is not actually complicated. Every name always starts with rware. Next, the map size is appended as -tiny, -small, -medium, or -large. The number of robots in the map is selected as Xag with X between 1 and 19 (e.g. -4ag for 4 agents). A difficulty modifier is optionally appended in the form of -easy or -hard, making requested shelves twice or half the number of agents (see section Rewards). Finally -v2 is the version as required for Gymnasium. At the time of writing all environments are v2, but we will increase it during changes or bugfixes.

A few examples:
```python
import gymnasium as gym
import rware

env = gym.make("rware-tiny-2ag-v2")
env = gym.make("rware-small-4ag-v2")
env = gym.make("rware-medium-6ag-hard-v2")
```


Of course, more settings are available, but have to be changed during environment creation. For example:
```python
import gymnasium as gym
import rware

env = gym.make("rware-tiny-2ag-v2", sensor_range=3, request_queue_size=6)
```

## Custom layout
You can design a custom warehouse layout with the following:
```python
import gymnasium as gym
import rware

layout = """
.......
...x...
..x.x..
.x...x.
..x.x..
...x...
.g...g.
"""
env = gym.make("rware:rware-tiny-2ag-v2", layout=layout)
```
This will transform "X"s to shelves and "G"s to goal locations with a result like the one below:
<p align="center">
 <img width="300px" src="docs/img/rware-round.png" align="center" alt="Multi-Robot Warehouse (RWARE) illustration" />
</p>



A detailed explanation of all parameters can be found in the docstring of `Warehouse.__init__` in [rware/warehouse.py](rware/warehouse.py).

# Installation

Assuming you have Python3 (preferably on a virtual environment: venv or Anaconda) installed, you can use PyPI:
```sh
pip install rware
```

If you prefer to have the code available and be able to edit it, you can use Git to download and install it:
```sh
git clone git@github.com:uoe-agents/robotic-warehouse.git
cd robotic-warehouse
pip install -e .
```

# Getting Started

RWARE follows the [Gymnasium](https://gymnasium.farama.org/) API (formerly OpenAI Gym).

Creating the environment is done exactly as one would create a Gym environment:

```python
import gymnasium as gym
import rware
env = gym.make("rware-tiny-2ag-v2")
```

You can even bypass the `import` statement with Gym, and directly use:
```python
import gymnasium as gym
env = gym.make("rware:rware-tiny-2ag-v2")
```
The `rware:` in the beginning of the environment name tells Gym to import the respective package.

The number of agents, the observation space, and the action space are accessed using:
```python
env.unwrapped.n_agents  # 2
env.action_space  # Tuple(Discrete(5), Discrete(5))
env.observation_space  # Tuple(Box(-inf, inf, (71,), float32), Box(-inf, inf, (71,), float32))
```

The returned spaces are from Gymnasium (`gymnasium.spaces`). Each element of the tuple corresponds to an agent, meaning that `len(env.action_space) == env.unwrapped.n_agents` and `len(env.observation_space) == env.unwrapped.n_agents` are always true.

The reset and step functions again are identical to Gymnasium:

```python
obs, info = env.reset(seed=42)  # a tuple of observations

actions = env.action_space.sample()  # the action space can be sampled
print(actions)  # (1, 0)
obs, reward, terminated, truncated, info = env.step(actions)
print(terminated, truncated)  # False False
print(reward)  # [0.0, 0.0]
```
which leaves as the only difference with Gymnasium: the rewards are a list, and each element corresponds to the respective agent, while `terminated` and `truncated` are single booleans for all agents. Episodes of the registered environments end after 500 steps.

Finally, the environment can be rendered for debugging purposes:
```python
env.render()
```
and should be closed before terminating:
```python
env.close()
```


# Human Play

We also provide a simple script that allows you to play the environment as a human. This is useful for debugging and understanding the environment dynamics. To play the environment, run the following command:
```sh
python human_play.py --env <env_name>
```
where `<env_name>` is the name of the environment you want to play. For example, to play the tiny environment with 2 agents, run:
```sh
python human_play.py --env rware-tiny-2ag-v2
```

Within the script, you can control a single agent at the time using the following keys:
- Up Arrow keys: move current agent forward
- Left/ Right Arrow keys: rotate current agent left/ right
- P/ L: pickup/ drop shelf
- SPACE: do nothing
- TAB: change the current agent (rotates through all agents)
- R: reset the environment and start a new episode
- H: show help
- D: display agent info (at every time step)
- ESC: exit


# Please Cite
If you use this environment, consider citing
1. A comperative evaluation of MARL algorithms that includes this environment
```
@inproceedings{papoudakis2021benchmarking,
   title={Benchmarking Multi-Agent Deep Reinforcement Learning Algorithms in Cooperative Tasks},
   author={Georgios Papoudakis and Filippos Christianos and Lukas Schäfer and Stefano V. Albrecht},
   booktitle = {Proceedings of the Neural Information Processing Systems Track on Datasets and Benchmarks (NeurIPS)},
   year={2021},
   url = {http://arxiv.org/abs/2006.07869},
   openreview = {https://openreview.net/forum?id=cIrPX-Sn5n},
   code = {https://github.com/uoe-agents/epymarl},
}
```
2. A method that achieves state-of-the-art performance in the robotic warehouse task
```
@inproceedings{christianos2020shared,
 author = {Christianos, Filippos and Sch\"{a}fer, Lukas and Albrecht, Stefano},
 booktitle = {Advances in Neural Information Processing Systems},
 editor = {H. Larochelle and M. Ranzato and R. Hadsell and M. F. Balcan and H. Lin},
 pages = {10707--10717},
 publisher = {Curran Associates, Inc.},
 title = {Shared Experience Actor-Critic for Multi-Agent Reinforcement Learning},
 url = {https://proceedings.neurips.cc/paper/2020/file/7967cc8e3ab559e68cc944c44b1cf3e8-Paper.pdf},
 volume = {33},
 year = {2020}
}

```

