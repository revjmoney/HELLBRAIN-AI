"""
train.py -- HELLBRAIN standalone PPO trainer (no broadcast dashboard)
---------------------------------------------------------------------
Trains a PPO CnnPolicy on whatever environment env_factory provides, prints
plain progress to stdout, and checkpoints to checkpoints/. Auto-resumes from
the newest checkpoint on the next run.

    python train.py                     # free games (DOOM)
    python train.py --allow-commercial  # commercial ROMs (Pokemon / Street Fighter)
    python train.py --render            # also open the game's own window

This file is identical on every game branch; only env_factory.py + config.py
differ. Ctrl-C any time -- checkpoints are saved as you go.
"""

import argparse
import glob
import os
import time

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

import config
from env_factory import GAME_NAME, make_env


def resolve_device() -> str:
    dev = getattr(config, "DEVICE", "cuda")
    if dev.startswith("cuda") and not torch.cuda.is_available():
        print("[train] CUDA not available -- using CPU (slower).")
        return "cpu"
    return dev


def latest_checkpoint():
    files = glob.glob(os.path.join(config.CHECKPOINT_DIR, "*.zip"))
    return max(files, key=os.path.getmtime) if files else None


def enforce_commercial_gate(allow: bool) -> None:
    """Commercial titles need a ROM you supply yourself; this just makes that an
    explicit, deliberate choice. Free games set COMMERCIAL_ROM=False (no-op)."""
    if not getattr(config, "COMMERCIAL_ROM", False):
        return
    opted = (allow
             or getattr(config, "ALLOW_COMMERCIAL_STREAM", False)
             or os.environ.get("HELLBRAIN_ALLOW_COMMERCIAL") == "1")
    if not opted:
        raise SystemExit(
            f"\n[GATE] {GAME_NAME} runs on a COMMERCIAL ROM you must supply yourself.\n"
            "        Re-run with  --allow-commercial  once you have a legal copy.\n")


class ProgressCallback(BaseCallback):
    """Plain stdout progress -- the open-source stand-in for the Stream Kit."""

    def __init__(self, every: int = 10_000):
        super().__init__()
        self.every = every
        self._t0 = time.time()
        self._next = every
        self.best = float("-inf")

    def _on_step(self) -> bool:
        n = self.model.num_timesteps
        if n >= self._next:
            self._next += self.every
            fps = n / max(1e-6, time.time() - self._t0)
            buf = list(self.model.ep_info_buffer or [])
            if buf:
                rewards = [e["r"] for e in buf]
                mean_r = sum(rewards) / len(rewards)
                self.best = max(self.best, max(rewards))
                print(f"[{GAME_NAME}] step {n:,} | {fps:5.0f} fps | "
                      f"ep_reward mean {mean_r:+.2f} best {self.best:+.2f} "
                      f"(last {len(buf)} eps)")
            else:
                print(f"[{GAME_NAME}] step {n:,} | {fps:5.0f} fps | warming up...")
        return True


def main():
    ap = argparse.ArgumentParser(description=f"Train a PPO agent on {GAME_NAME}.")
    ap.add_argument("--render", action="store_true",
                    help="open the game's own window while training")
    ap.add_argument("--allow-commercial", action="store_true",
                    help="acknowledge you supplied a legal commercial ROM")
    args = ap.parse_args()

    enforce_commercial_gate(args.allow_commercial)
    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
    device = resolve_device()
    print(f"[train] {GAME_NAME} on {device}. Ctrl-C to stop (checkpoints auto-saved).")

    env = DummyVecEnv([lambda: Monitor(make_env(render=args.render))])

    ckpt = latest_checkpoint()
    if ckpt:
        print(f"[train] resuming from {ckpt}")
        model = PPO.load(ckpt, env=env, device=device)
    else:
        model = PPO("CnnPolicy", env,
                    learning_rate=config.LEARNING_RATE, n_steps=config.N_STEPS,
                    batch_size=config.BATCH_SIZE, n_epochs=config.N_EPOCHS,
                    verbose=0, device=device)

    checkpoints = CheckpointCallback(save_freq=config.CHECKPOINT_EVERY,
                                     save_path=config.CHECKPOINT_DIR,
                                     name_prefix="ppo")
    try:
        model.learn(total_timesteps=config.TOTAL_STEPS,
                    callback=[ProgressCallback(), checkpoints])
    except KeyboardInterrupt:
        print("\n[train] stopped by user.")
    model.save(os.path.join(config.CHECKPOINT_DIR, "ppo_final"))
    env.close()
    print("[train] done.")


if __name__ == "__main__":
    main()
