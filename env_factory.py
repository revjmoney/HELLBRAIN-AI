"""
env_factory.py -- DOOM (VizDoom)
--------------------------------
The one game-specific seam train.py depends on: it returns a ready Gymnasium env
and names the game. Swap this file (and config.py) and the same trainer trains a
different game.
"""

import config
from doom_env import DoomEnv

GAME_NAME = "DOOM"


def make_env(render: bool = False):
    return DoomEnv(scenario=config.SCENARIO, render=render)
