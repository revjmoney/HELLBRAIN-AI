DROP CUSTOM DOOM LEVELS HERE
============================

Anything in this folder becomes an extra level after the built-in curriculum.
Train on one with:  python train.py --scenario <name>

1. VizDoom SCENARIO (recommended): put BOTH files, same name
       mymap.wad   (the map plus an ACS reward script)
       mymap.cfg   (VizDoom config)
   These carry their own reward signal.

2. RAW DOOM MAP: put just the .wad
       mymap.wad
   No reward script, so HELLBRAIN shapes a generic reward from kills,
   health and exploration.

Custom levels are never promoted to automatically; pick them by name.
Only use WADs you have the right to use. They are ignored by git.
