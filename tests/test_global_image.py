import numpy as np

from rware.warehouse import Direction, ImageLayer, RewardType, Warehouse


def test_global_image_agent_layers():
    env = Warehouse(3, 8, 3, 2, 0, 1, 5, None, None, RewardType.GLOBAL)
    env.reset()
    height, width = env.grid_size

    # bottom-right cell of a non-square grid
    env.agents[0].x, env.agents[0].y = width - 1, height - 1
    env.agents[0].dir = Direction.LEFT
    env.agents[0].carrying_shelf = None

    env.agents[1].x = env.shelfs[0].x = 2
    env.agents[1].y = env.shelfs[0].y = 5
    env.agents[1].dir = Direction.UP
    env.agents[1].carrying_shelf = env.shelfs[0]
    env._recalc_grid()

    agents, direction, load = env.get_global_image(
        image_layers=[
            ImageLayer.AGENTS,
            ImageLayer.AGENT_DIRECTION,
            ImageLayer.AGENT_LOAD,
        ],
        recompute=True,
    )

    assert direction[height - 1, width - 1] == Direction.LEFT.value + 1
    assert direction[5, 2] == Direction.UP.value + 1
    assert np.array_equal(direction > 0, agents > 0)
    assert load[5, 2] == 1.0
    assert load.sum() == 1.0
