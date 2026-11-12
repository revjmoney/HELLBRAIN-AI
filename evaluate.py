"""Evaluate a saved Hellbrain policy on reproducible held-out games."""
import argparse
import json
from pathlib import Path
from sb3_contrib import RecurrentPPO
import config
import torch
import scenarios
from evaluation import evaluate
from train import latest_checkpoint, resolve_device


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--scenario")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=config.EVAL_SEED)
    args = parser.parse_args()
    torch.set_num_threads(config.TORCH_THREADS)
    if args.episodes < 1:
        raise ValueError("--episodes must be positive")
    root = Path(__file__).resolve().parent
    checkpoint, metadata = latest_checkpoint(root / config.CHECKPOINT_DIR)
    if args.checkpoint:
        checkpoint = args.checkpoint.resolve()
        metadata = json.loads(checkpoint.with_suffix(".json").read_text(encoding="utf-8"))
    if checkpoint is None:
        raise FileNotFoundError("Train a model before evaluating it.")
    scenario = args.scenario or metadata["scenario"]
    level = next(level for level in scenarios.all_levels() if level["scenario"] == scenario)
    model = RecurrentPPO.load(checkpoint, device=resolve_device())
    result = evaluate(model, level, args.episodes, args.seed)
    print(json.dumps(dict(scenario=scenario, **result), indent=2))


if __name__ == "__main__":
    main()
