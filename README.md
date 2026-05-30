# HELLBRAIN — POKÉMON RED

A PPO agent that learns to play **Pokémon Red** from raw pixels via
[PyBoy](https://github.com/Baekalfen/PyBoy) — exploring Kanto, earning badges, and
leveling its party, all on its own.

> This is the `pokemon` branch of the HELLBRAIN project family.

## Status & requirements

- **Experimental R&D** — results aren't guaranteed; training is slow (hours+).
- **Python 3.10+** · **OS:** Windows / Linux / macOS.
- **GPU optional** — trains on CPU, faster with a CUDA `torch` build (auto-falls
  back to CPU).
- `pip install -r requirements.txt` pulls in PyBoy + pygame (pygame is only used
  by `make_init_state.py`).

## ⚠️ Bring your own ROM

Pokémon Red is commercial Nintendo IP — **no ROM is included**. You supply your
own legally-owned `PokemonRed.gb`, and `train.py` requires `--allow-commercial`
so running it is a deliberate, explicit choice.

## Setup

```bash
pip install -r requirements.txt
```

1. Put your ROM at `roms/PokemonRed.gb` (or edit `ROM_PATH` in `config.py`).
2. **Make a start state** — the agent can't navigate the intro/name-entry, so you
   play past it once:
   ```bash
   python make_init_state.py
   ```
   Play until you can walk around freely (ideally just after your first Pokémon),
   then press **F5** (or close the window). It saves `states/init.state`.
   Controls: arrows move · Z = A · X = B · Enter = Start · R-Shift = Select.

## Run

```bash
python train.py --allow-commercial            # train (terminal progress + checkpoints/)
python train.py --allow-commercial --render   # also open the Game Boy window
```

Auto-resumes from the newest checkpoint. Ctrl-C any time.

## How it fits together

- `pokemon_env.py` — Gymnasium wrapper around PyBoy. Obs = 4 stacked grayscale
  frames (160x120); actions = up/down/left/right/A/B/Start. Reward is a Whidden-
  style progress signal (badges, party levels, story events, Pokédex, exploration).
- `pokemon_ram.py` — **Pokémon Red (US, v1.0)** RAM map + readers. If values look
  wrong (levels > 100, badges > 8), your ROM revision differs — adjust here.
- `env_factory.py` / `train.py` / `config.py` — the shared trainer + tunables
  (`REWARD_W` is where you tune behavior).
- `make_init_state.py` — one-time start-state maker.

## Limitations & security

- RL is sample-hungry — expect long runs before the agent looks competent.
- RAM addresses target Pokémon Red (US, v1.0); other revisions may read wrong.
- Only load checkpoints/states you created yourself (`PPO.load()` unpickles
  checkpoints). See `SECURITY.md` on the `main` branch.

## 📺 Want it on stream?

The **HELLBRAIN Stream Kit** (live OBS dashboard, stat panels, reward/level
graphs, automatic milestone clips for NEW BADGE / NEW AREA, instant replay, reel
builder, swappable themes) is a separate add-on — available for a small,
negotiable fee, including custom skins or wiring up a brand-new game.

📧 **therealrevjmoney@gmail.com** — *Rev. J. Money. I teach the machines to fight
so you don't have to.* 😉

MIT licensed (training code only). See `LICENSE`.
