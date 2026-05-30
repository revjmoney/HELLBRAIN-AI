# HELLBRAIN — DOOM

A PPO agent that learns to play **DOOM** (via [VizDoom](https://vizdoom.farama.org/))
from raw pixels. No dashboard, no fuss — it trains in your terminal and renders
the game window on request.

> This is the `doom` branch of the HELLBRAIN project family. DOOM runs on the
> free/libre **Freedoom** assets bundled with VizDoom, so there's nothing to buy
> and nothing to gate — just install and go.

## Status & requirements

- **Experimental R&D** — results aren't guaranteed and training is slow (expect
  hours of wall-clock before it looks good).
- **Python 3.10+** · **OS:** Windows / Linux / macOS.
- **GPU optional** — trains on CPU; an NVIDIA GPU with a CUDA `torch` build is much
  faster, and it auto-falls back to CPU if CUDA isn't available.

## Setup

```bash
pip install -r requirements.txt
```

## Run

```bash
python train.py            # train (terminal progress + checkpoints/)
python train.py --render   # also open the DOOM window to watch it learn
```

It auto-resumes from the newest checkpoint in `checkpoints/`. Ctrl-C any time;
progress is saved as it goes.

## Configure

Everything lives in `config.py`. The main knob is the scenario:

```python
SCENARIO = "deadly_corridor"   # basic | defend_the_center | deadly_corridor |
                               # my_way_home | health_gathering | deathmatch
```

## How it fits together

- `doom_env.py` — Gymnasium wrapper around VizDoom. The agent sees 4 stacked
  grayscale frames (160x120) and picks from a discrete action set; reward is the
  scenario's native VizDoom reward.
- `env_factory.py` — hands the trainer a `DoomEnv`.
- `train.py` — game-agnostic PPO `CnnPolicy` trainer (shared across all HELLBRAIN
  game branches).
- `config.py` — all tunables.

## Limitations & security

- Reinforcement learning is sample-hungry — be patient.
- Only load checkpoints you trained yourself; `PPO.load()` unpickles them. See
  `SECURITY.md` on the `main` branch.

## 📺 Want it on stream?

The **HELLBRAIN Stream Kit** (live OBS dashboard, stat panels, reward graphs,
auto highlight clips, instant replay, reel builder, swappable themes) is a
separate add-on — available for a small, negotiable fee, including custom skins
or wiring up a brand-new game.

📧 **therealrevjmoney@gmail.com** — *Rev. J. Money. I teach the machines to fight
so you don't have to.* 😉

MIT licensed (training code only). See `LICENSE`.
