import sys
from types import ModuleType, SimpleNamespace

import pytest

from human_play import InteractiveRWAREEnv
from rware.utils.run_env import make_run_env
from rware.warehouse import Action, CompassAction, RewardType, Warehouse


@pytest.fixture
def keys(monkeypatch):
    # Key constants can be tested without opening a graphical window.
    keys = SimpleNamespace(LEFT=1, RIGHT=2, UP=3, W=4, S=5, P=6, L=7,
                           SPACE=8, TAB=9, R=10, H=11, D=12, ESCAPE=13, DOWN=14)
    pyglet = ModuleType("pyglet")
    window = ModuleType("pyglet.window")
    window.key = keys
    pyglet.window = window
    monkeypatch.setitem(sys.modules, "pyglet", pyglet)
    monkeypatch.setitem(sys.modules, "pyglet.window", window)
    return keys


@pytest.mark.parametrize("pressed, expected, starting_level", [
    ("W", Action.ASCEND, 0),
    ("S", Action.DESCEND, 1),
])
def test_altitude_keys_drive_environment(keys, pressed, expected, starting_level):
    player = InteractiveRWAREEnv.__new__(InteractiveRWAREEnv)
    player.current_action = None
    player.action_type = Action
    player._key_press(getattr(keys, pressed), None)
    assert player.current_action == expected

    env = Warehouse(3, 1, 1, 1, 0, 1, 1, None, None, RewardType.GLOBAL,
                    layout="...\n.X.\n.gg")
    env.reset(seed=1)
    agent = env.agents[0]
    agent.x, agent.y, agent.z = 0, 0, starting_level
    env._recalc_grid()
    env.step([player.current_action.value])
    assert agent.z == 1 - starting_level
    env.close()


def test_compass_play_can_return_a_delivered_box_and_deliver_again(keys):
    config = {"env_id": "rware-tiny-1ag-v2", "layout": "X.X\n...\n.g.",
              "action_mode": "compass", "action_cost_mode": "uniform",
              "action_masking": True, "target_deliveries": 3, "max_steps": 500,
              "request_queue_size": 1}
    env = make_run_env(config)
    player = InteractiveRWAREEnv.__new__(InteractiveRWAREEnv)
    player.action_type = CompassAction

    def press(*names):
        for name in names:
            player._key_press(getattr(keys, name), None)
            _, _, terminated, truncated, _ = env.step([player.current_action.value])
            assert not terminated and not truncated

    try:
        env.reset(seed=10042)
        warehouse = env.unwrapped
        (agent,) = warehouse.agents
        (box,) = warehouse.request_queue
        press("UP", "P", "DOWN", "LEFT", "DOWN")
        assert warehouse.deliveries_completed == 1
        press("L")
        assert agent.carrying_shelf is box

        press("RIGHT", "UP", "UP", "L")
        assert agent.carrying_shelf is None
        assert (box.x, box.y) == (2, 0)

        press("LEFT", "LEFT", "P", "DOWN", "RIGHT", "DOWN")
        assert warehouse.deliveries_completed == 2
    finally:
        env.close()
