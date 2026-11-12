# HELLBRAIN: DOOM

A recurrent PPO agent that learns to play **DOOM** (via [VizDoom](https://vizdoom.farama.org/))
from the screen. No dashboard, no fuss: it trains in your terminal and opens the
game window when you ask.

> This is the `doom` branch of the HELLBRAIN project family. DOOM runs on the
> free/libre **Freedoom** assets bundled with VizDoom, so there's nothing to buy
> and nothing to gate. Just install and go.

## What's in this version

- **Recurrent PPO with memory** (`sb3-contrib` RecurrentPPO plus an LSTM), so it
  can remember where it has been instead of reacting frame by frame.
- **It sees what a player sees:** 84x84 grayscale frame stacks plus its own
  health, armor, ammo and weapons. No enemy positions, no map, no route.
- **Shaped rewards that resist farming:** kills and level completion dominate;
  exploration and pickups pay small, capped bonuses (see below).
- **A six-level curriculum** with automatic promotion based on held-out
  evaluations, not lucky episodes.
- **Parallel Doom workers** (8 by default) and GPU training when available.
- **Safe checkpoints:** every save writes a manifest with a checksum, and resume
  only loads a matching model and manifest pair.

## Status & requirements

- **Experimental R&D.** Results aren't guaranteed and learning takes hours.
- **Python 3.10+** · **OS:** Windows / Linux / macOS.
- **GPU optional.** Trains on CPU; a CUDA `torch` build is much faster.

## Setup

```bash
pip install -r requirements.txt
```

For GPU training, install a CUDA build of PyTorch from pytorch.org first.

## Run

```bash
python train.py                                   # train through the curriculum
python train.py --render                          # also open a DOOM window for worker 0
python train.py --scenario basic --steps 500000   # one level, fixed budget
python train.py --envs 4                          # fewer parallel workers
python evaluate.py --scenario basic --episodes 20 --seed 100000
```

`--steps` is the extra training budget for this launch; without it, training
runs toward the lifetime cap in `config.py`. Ctrl-C saves and exits. Training
auto-resumes from the newest valid checkpoint in `checkpoints/`, including its
curriculum level. Checkpoints from the older feedforward version are not loaded.

## What the agent is rewarded for

- Monster kill: **+2**. Actual scenario or map completion: **+10**.
- Damage dealt: +0.002 per HP. Damage received: -0.01 per HP; death: -1.
  Ammo spent: -0.005 per round; time: -0.001 per decision.
- Exploration: +0.025 per newly visited 64-unit cell, at most +2 per episode.
  Revisits and turning in place do not pay.
- Health, armor, ammo, weapons and powerups pay small inventory-based bonuses,
  worth more when reserves are low, capped at +4 per episode. Switching weapons
  never pays an ammo bonus.

These rewards encourage the behavior; they do not guarantee it. Tune them in
`config.py` and judge by held-out play, not highlight clips.

## Curriculum and evaluation

Basic, 360 Defense, Deadly Corridor, Survival, Maze, Deathmatch.

Promotion needs a minimum amount of training and two consecutive held-out
evaluation batches that reach the level's real goal (success rate, kills or
survival time). Pickup and exploration bonuses can't promote the model. All
workers switch levels together between learning batches. Use `evaluate.py` to
re-check earlier levels for forgetting.

Logs go to `logs/`: per-episode records with reward components, held-out
evaluations with their seeds, and PPO CSV diagnostics.

### Custom levels

Drop VizDoom scenarios (`name.wad` + `name.cfg`) or plain Doom maps (`name.wad`)
into `custom/` and train on them with `--scenario name`. See `custom/README.txt`.

## How it fits together

- `train.py`: the RecurrentPPO trainer, curriculum and checkpointing.
- `doom_env.py`: Gymnasium wrapper around VizDoom (frames plus a status vector).
- `rewards.py`: the reward tracker and its budgets.
- `policy.py`, `features.py`: the recurrent policy and its image plus status encoder.
- `scenarios.py`: the built-in curriculum plus anything in `custom/`.
- `evaluation.py`, `evaluate.py`: held-out evaluation.
- `windows_timing.py`: on Windows, requests a 1 ms timer while Doom runs, which
  removes slow IPC polling (set `WINDOWS_TIMER_MS = 0` in `config.py` to disable).
- `config.py`: every tunable.

## Tests

```bash
python -m pytest test_learning.py -q
```

They cover the reward rules and budgets, weapon-switch exploits, timeout versus
death, curriculum promotion, recurrent updates and checkpoint resume. Short
tests don't prove gameplay quality; longer seeded runs do.

## Troubleshooting

**Windows: "Failed to create message queues: Access is denied."** VizDoom keeps
shared-memory files in `C:\ProgramData\boost_interprocess`, and a hardened
`C:\ProgramData` can block creating it. Fix it once from an administrator
PowerShell:

```powershell
New-Item -ItemType Directory -Force C:\ProgramData\boost_interprocess
icacls C:\ProgramData\boost_interprocess /grant "BUILTIN\Users:(OI)(CI)M"
```

## Limitations & security

- Reinforcement learning is sample-hungry. Be patient.
- Only load checkpoints you trained yourself: loading a model unpickles it. See
  `SECURITY.md` on the `main` branch.

## 📺 Want it on stream?

The **HELLBRAIN Stream Kit** (live OBS dashboard, stat panels, reward graphs,
auto highlight clips, instant replay, reel builder, swappable themes) is a
separate add-on, available for a small, negotiable fee, including custom skins
or wiring up a brand-new game.

📧 **therealrevjmoney@gmail.com**. *Rev. J. Money: I teach the machines to fight
so you don't have to.* 😉

MIT licensed (training code only). See `LICENSE`.
