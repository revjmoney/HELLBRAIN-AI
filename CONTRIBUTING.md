# Contributing

Thanks for the interest! HELLBRAIN is a small experimental project, but PRs and
issues are welcome.

## How the repo is organized

One repo, **one branch per game** — each branch is a complete standalone project:

- `main` — this hub (overview, docs)
- `doom` — VizDoom trainer
- `pokemon` — Pokémon Red (PyBoy) trainer
- `sf` — Street Fighter / stable-retro trainer

Make changes on the branch for the game you're working on, and keep PRs scoped to
that one branch.

## Getting set up

```bash
git clone -b <game> https://github.com/revjmoney/HELLBRAIN-AI.git
cd HELLBRAIN-AI
pip install -r requirements.txt
python train.py --help
```

(See the branch's README for ROM/Python-version specifics.)

## Ground rules

- **Never commit ROMs, save states, checkpoints, or datasets.** They're gitignored
  for a reason — keep them out of PRs.
- Keep the code style clean: `ruff check .` should pass before you push.
- No secrets, API keys, or personal paths in code or commits.
- Be honest in docs — label anything experimental or unfinished.

## Reporting issues

Open a GitHub issue, or email **therealrevjmoney@gmail.com**. Include your OS,
Python version, the game branch, and the full traceback.
