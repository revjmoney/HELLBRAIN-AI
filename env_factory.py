"""
env_factory.py -- POKÉMON RED (PyBoy)
-------------------------------------
The one game-specific seam train.py depends on: returns a ready Gymnasium env
and names the game.
"""

import config
from pokemon_env import PokemonEnv

GAME_NAME = "POKEMON RED"


def make_env(render: bool = False):
    return PokemonEnv(rom_path=config.ROM_PATH,
                      init_state=config.INIT_STATE,
                      render=render)
