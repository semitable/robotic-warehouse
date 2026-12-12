# Based on: https://github.com/proroklab/VectorizedMultiAgentSimulator/blob/main/vmas/interactive_rendering.py
"""
Use this script to interactively play RWARE

You can control the interaction with the following keys:
- Up Arrow keys: move current agent forward
- Left/ Right Arrow keys: rotate current agent left/ right
- W/ S: ascend/ descend
- P/ L: pickup/ drop shelf
- SPACE: do nothing
- TAB: change the current agent
- R: reset the environment
- H: show help
- D: display agent info (per step)
- ESC: exit
"""
from argparse import ArgumentParser
import json
from pathlib import Path
import warnings

import numpy as np
import gymnasium as gym

from rware.utils.run_env import make_run_env
from rware.warehouse import Action, CompassAction


def parse_args():
    parser = ArgumentParser()
    parser.add_argument(
        "--env",
        type=str,
        default="rware-tiny-2ag-v2",
        help="Environment to use",
    )
    parser.add_argument(
        "--run-config", type=Path, help="Replay the environment settings from a run's config.json"
    )
    parser.add_argument("--seed", type=int, help="Use the same starting scenario on each reset")
    parser.add_argument(
        "--max_steps",
        type=int,
        default=500,
        help="Maximum number of steps per episode",
    )
    parser.add_argument(
        "--display_info",
        action="store_true",
        help="Display agent info per step",
    )
    return parser.parse_args()


class InteractiveRWAREEnv:
    """Use this script to interactively play RWARE"""

    def __init__(
        self,
        env: str,
        max_steps,
        display_info: bool = True,
        run_config=None,
        seed=None,
    ):
        self.env = (gym.make(env, render_mode="human", max_steps=max_steps)
                    if run_config is None else make_run_env(run_config, render_mode="human"))
        self.n_agents = self.env.unwrapped.n_agents
        self.action_type = self.env.unwrapped.action_type
        self.seed = seed
        self.running = True
        self.current_agent_index = 0
        self.current_action = None

        self.t = 0
        self.ep_returns = np.zeros(self.n_agents)
        self.reset = False

        self.display_info = display_info

        obss, _ = self.env.reset(seed=self.seed)
        self.env.render()
        self.env.unwrapped.renderer.window.on_key_press = self._key_press

        if self.display_info:
            self._display_info(obss, [0] * self.n_agents, False)

        self._cycle()

    def _help(self):
        if self.action_type is CompassAction:
            print("Use the arrow keys to move north, south, west, or east")
        else:
            print("Use the up arrow key to move the current agent forward")
            print("Use the left/right arrow keys to rotate the current agent left/right")
        print("Press W to ascend or S to descend")
        print("Press P or L to pickup/ drop shelf")
        print("Use the SPACE key to do nothing")
        print("Press TAB to change the current agent")
        print("Press R to reset the environment")
        print("Press H to show help")
        print("Press D to display agent info")
        print("Press ESC to exit")
        print()

    def _get_current_agent_info(self):
        agent_carrying = self.env.unwrapped.agents[self.current_agent_index].carrying_shelf
        agent_x = self.env.unwrapped.agents[self.current_agent_index].x
        agent_y = self.env.unwrapped.agents[self.current_agent_index].y
        agent_z = self.env.unwrapped.agents[self.current_agent_index].z
        level = "ground" if agent_z == 0 else "flight"
        agent_str = f"Agent {self.current_agent_index + 1} (at row {agent_y + 1}, col {agent_x + 1}, level {level}"
        if agent_carrying:
            agent_str += f", carrying box {agent_carrying.id})"
        else:
            agent_str += ")"
        return agent_str
        

    def _display_info(self, obss, rews, done):
        print(f"Step {self.t}:")
        print(f"\tSelected: {self._get_current_agent_info()}")
        warehouse = self.env.unwrapped
        print(f"\tDeliveries: {warehouse.deliveries_completed}, requested boxes: "
              f"{[box.id for box in warehouse.request_queue]}")
        print(f"\tObs: {obss[self.current_agent_index]}")
        print(f"\tRew: {round(rews[self.current_agent_index], 3)}")
        print(f"\tDone: {done}")
        print()

    def _increment_current_agent_index(self, index: int):
        index += 1
        if index == self.n_agents:
            index = 0
        return index

    def _key_press(self, k, mod):
        from pyglet.window import key

        action = self.action_type
        compass = action is CompassAction
        if k == key.LEFT:
            self.current_action = action.WEST if compass else Action.LEFT
        elif k == key.RIGHT:
            self.current_action = action.EAST if compass else Action.RIGHT
        elif k == key.UP:
            self.current_action = action.NORTH if compass else Action.FORWARD
        elif compass and k == key.DOWN:
            self.current_action = action.SOUTH
        elif k == key.W:
            self.current_action = action.ASCEND
        elif k == key.S:
            self.current_action = action.DESCEND
        elif k == key.P or k == key.L:
            self.current_action = action.TOGGLE_LOAD
        elif k == key.SPACE:
            self.current_action = action.NOOP
        elif k == key.TAB:
            self.current_action = None
            self.current_agent_index = self._increment_current_agent_index(
                self.current_agent_index
            )
            if self.display_info:
                print(f"Now selected: {self._get_current_agent_info()}")
        elif k == key.R:
            self.current_action = None
            self.reset = True
        elif k == key.H:
            self.current_action = None
            self._help()
        elif k == key.D:
            self.current_action = None
            self.display_info = not self.display_info
        elif k == key.ESCAPE:
            self.running = False
        else:
            self.current_action = None
            warnings.warn(f"Key {k} not recognized")

    def _cycle(self):
        while self.running:
            if self.reset:
                if self.display_info:
                    print(f"Finished episode with episodic returns: {[round(ret, 3) for ret in self.ep_returns]}")
                    print()
                obss, _ = self.env.reset(seed=self.seed)
                self.reset = False
                self.ep_returns = np.zeros(self.n_agents)
                self.t = 0

                if self.display_info:
                    self._display_info(obss, [0] * self.n_agents, False)

            if self.current_action is not None:
                actions = [self.action_type.NOOP] * self.n_agents
                actions[self.current_agent_index] = self.current_action
                selected_agent = self.env.unwrapped.agents[self.current_agent_index]
                previous_level = selected_agent.z
                previous_box = selected_agent.carrying_shelf
                obss, rews, done, trunc, info = self.env.step([act.value for act in actions])
                if self.current_action in (self.action_type.ASCEND, self.action_type.DESCEND):
                    if selected_agent.z != previous_level:
                        print(f"{self._get_current_agent_info()}")
                    elif self.current_action == self.action_type.ASCEND:
                        print("Cannot ascend: already at flight level, underneath a container, or blocked by another drone.")
                    else:
                        print("Cannot descend: already at ground level, above a container, or blocked by another drone.")
                elif self.current_action == self.action_type.TOGGLE_LOAD and previous_box is not None:
                    if selected_agent.carrying_shelf is None:
                        print(f"Unloaded box {previous_box.id} at ({previous_box.x}, {previous_box.y}).")
                    else:
                        print("Cannot unload here. Use an empty storage cell at ground level.")
                self.ep_returns += np.array(rews)
                self.t += 1

                if self.display_info:
                    self._display_info(obss, rews, done or trunc)

                if done or trunc:
                    self.reset = True

                self.current_action = None
            self.env.render()
        self.env.close()



if __name__ == "__main__":
    args = parse_args()
    config = None if args.run_config is None else json.loads(args.run_config.read_text(encoding="utf-8"))
    InteractiveRWAREEnv(env=args.env, max_steps=args.max_steps, display_info=args.display_info,
                        run_config=config, seed=args.seed)
