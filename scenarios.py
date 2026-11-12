"""
scenarios.py
------------
Builds the full list of selectable levels = the built-in CURRICULUM (config.py)
plus any custom WADs the user drops in the `custom/` folder.

Drop files in `custom/`:
  - A VizDoom scenario = `name.wad` + `name.cfg` (the .wad has an ACS reward
    script). These get reward="native" and just work.
  - A raw Doom map = `name.wad` alone (no reward script). These get
    reward="generic" — doom_env shapes a reward from kills/health/exploration.

Each level is a dict: scenario, name, cfg (path|None), wad (path|None),
reward ("native"|"generic"), promote_at, min_episodes, custom (bool).
Built-in levels have cfg=wad=None (doom_env resolves them from vizdoom's path).
"""

import glob
import os

import config

CUSTOM_DIR = os.path.join(os.path.dirname(__file__), "custom")


def _builtin_levels():
    return [
        dict(scenario=l["scenario"], name=l["name"], cfg=None, wad=None,
             reward="native", promote_at=l["promote_at"],
             min_episodes=0, min_steps=l["min_steps"], metric=l["metric"], custom=False,
             shaping=l.get("shaping", False))
        for l in config.CURRICULUM
    ]


def discover_custom():
    """Find custom levels in custom/. .cfg+.wad pair -> native; lone .wad -> generic."""
    out = []
    if not os.path.isdir(CUSTOM_DIR):
        return out
    cfgs = {os.path.splitext(os.path.basename(f))[0]: f
            for f in glob.glob(os.path.join(CUSTOM_DIR, "*.cfg"))}
    wads = {os.path.splitext(os.path.basename(f))[0]: f
            for f in glob.glob(os.path.join(CUSTOM_DIR, "*.wad"))}
    for stem in sorted(set(cfgs) | set(wads)):
        cfg, wad = cfgs.get(stem), wads.get(stem)
        display = stem.upper().replace("_", " ")
        out.append(dict(
            scenario=stem, name=display, cfg=cfg, wad=wad,
            reward="native" if cfg else "generic",
            promote_at=float("inf"),   # custom levels are manual-only endpoints
            min_episodes=10**9, custom=True, shaping=False,
        ))
    return out


def all_levels():
    """Built-in curriculum first, then discovered custom levels."""
    return _builtin_levels() + discover_custom()


def builtin_count():
    return len(config.CURRICULUM)
