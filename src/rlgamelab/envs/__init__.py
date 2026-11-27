from rlgamelab.envs.example_env import ExampleCatchEnv
from rlgamelab.envs.maze_env import MazeEnv
from rlgamelab.envs.registry import LAB_ENV_IDS, register_envs, registered_lab_ids
from rlgamelab.envs.snake_env import SnakeEnv

__all__ = [
    "SnakeEnv",
    "ExampleCatchEnv",
    "MazeEnv",
    "register_envs",
    "registered_lab_ids",
    "LAB_ENV_IDS",
]
