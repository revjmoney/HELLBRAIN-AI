"""Train HELLBRAIN with recurrent PPO. Add --render to watch one worker play."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time
from functools import partial

import numpy as np
import torch
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

import config
import scenarios
from doom_env import DoomEnv
from evaluation import EvaluationCancelled, evaluate
from features import DoomFeatures
from policy import DoomPolicy

ROOT = Path(__file__).resolve().parent
FORMAT_VERSION = 2


class GlobalLearningRate:
    """Decay by lifetime steps, never by a short learn/evaluation chunk."""
    def __init__(self):
        self.steps = 0

    def __call__(self, progress_remaining):
        fraction = min(1.0, self.steps / config.TOTAL_STEPS) if config.LR_DECAY else 0
        return config.LEARNING_RATE + fraction * (config.MIN_LEARNING_RATE-config.LEARNING_RATE)


def resolve_device(requested=None):
    device = requested or config.DEVICE
    if device == "auto":
        device = f"cuda:{1 if torch.cuda.device_count() > 1 else 0}" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        print("[train] CUDA unavailable; using CPU.")
        device = "cpu"
    if device.startswith("cuda"):
        index = torch.device(device).index or 0
        print(f"[train] {device}: {torch.cuda.get_device_name(index)}")
    return device


def level_args(level):
    return dict(scenario=level["scenario"], cfg_path=level.get("cfg"), wad_path=level.get("wad"))


def make_env(rank, level, render=False):
    env = DoomEnv(render=render and rank == 0, **level_args(level))
    env.reset(seed=config.SEED+rank)
    return Monitor(env)


def default_state(level=None):
    level = config.START_LEVEL if level is None else level
    return dict(level=level, level_steps=0, episodes=0, eval_round=0,
                promote_passes=0, last_eval_at=0, mastery={})


def fingerprint():
    keys = ("KILL_REWARD", "COMPLETION_REWARD", "DAMAGE_DEALT_REWARD",
            "DAMAGE_TAKEN_COST", "AMMO_SPENT_COST", "DEATH_COST", "STEP_COST",
            "EXPLORATION_CELL_SIZE", "NEW_CELL_REWARD", "EXPLORATION_BUDGET",
            "HEALTH_PICKUP_REWARD", "ARMOR_PICKUP_REWARD", "AMMO_PICKUP_REWARD",
            "WEAPON_PICKUP_REWARD", "POWERUP_PICKUP_REWARD", "PICKUP_BUDGET",
            "NATIVE_REWARD_WEIGHTS")
    return {key: getattr(config, key) for key in keys}


def save_checkpoint(model, state, folder):
    """Commit model/stats first, manifest last. Resume validates the exact pair."""
    folder.mkdir(parents=True, exist_ok=True)
    stem = f"doom_ppo_{model.num_timesteps}_steps"
    model_path = folder / (stem+".zip")
    temporary = folder / (stem+".tmp.zip")
    model.save(temporary)
    os.replace(temporary, model_path)
    normalizer = model.get_vec_normalize_env()
    normalizer_name = None
    if normalizer is not None:
        normalizer_name = stem+"_vecnormalize.pkl"
        temp_stats = folder / (normalizer_name+".tmp")
        normalizer.save(temp_stats)
        os.replace(temp_stats, folder / normalizer_name)
    metadata = dict(state, format=FORMAT_VERSION, algorithm="RecurrentPPO",
                    num_timesteps=model.num_timesteps,
                    model_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest(),
                    vecnormalize=normalizer_name, rewards=fingerprint(),
                    scenario=scenarios.all_levels()[state["level"]]["scenario"])
    temporary_meta = folder / (stem+".json.tmp")
    temporary_meta.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    os.replace(temporary_meta, folder / (stem+".json"))
    print(f"[checkpoint] {model_path.name}")
    return model_path


def latest_checkpoint(folder):
    candidates = sorted(folder.glob("*.zip"), key=lambda p: p.stat().st_mtime, reverse=True)
    for path in candidates:
        if ".tmp." in path.name:
            continue
        metadata_path = path.with_suffix(".json")
        if not metadata_path.exists():
            print(f"[checkpoint] Ignoring legacy/uncommitted file: {path.name}")
            continue
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if metadata["format"] != FORMAT_VERSION or metadata["algorithm"] != "RecurrentPPO":
                raise ValueError("unsupported checkpoint format")
            if hashlib.sha256(path.read_bytes()).hexdigest() != metadata["model_sha256"]:
                raise ValueError("model/manifest mismatch")
            if metadata.get("vecnormalize") and not (folder / metadata["vecnormalize"]).is_file():
                raise ValueError("matching normalization statistics missing")
        except (OSError, ValueError, KeyError) as ex:
            print(f"[checkpoint] Ignoring incomplete checkpoint {path.name}: {ex}")
            continue
        return path, metadata
    return None, None


def switch_level(model, env, state, target):
    """Only called between learn() chunks; reset ALL workers together."""
    levels = scenarios.all_levels()
    target = max(0, min(target, len(levels)-1))
    env.env_method("queue_scenario", **level_args(levels[target]))
    env.reset()
    # Force SB3 to refresh observations and episode-start flags. Those flags
    # reset both recurrent states on the next rollout.
    model._last_obs = None
    state.update(level=target, level_steps=0, promote_passes=0,
                 last_eval_at=model.num_timesteps)


def record_json(path, row):
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(row, allow_nan=False)+"\n")


class LearningLog(BaseCallback):
    def __init__(self, state, schedule, log_dir):
        super().__init__()
        self.state, self.schedule, self.log_dir = state, schedule, log_dir

    def _on_rollout_start(self):
        self.schedule.steps = self.model.num_timesteps
        fraction = min(1.0, self.model.num_timesteps / config.TOTAL_STEPS)
        self.model.ent_coef = config.ENT_COEF + fraction * (config.MIN_ENT_COEF-config.ENT_COEF)

    def _on_step(self):
        self.schedule.steps = self.model.num_timesteps
        self.state["level_steps"] += self.training_env.num_envs
        for rank, info in enumerate(self.locals["infos"]):
            episode = info.get("episode")
            if episode is not None:
                self.state["episodes"] += 1
                record_json(self.log_dir / "episodes.jsonl", dict(
                    timesteps=self.model.num_timesteps, env=rank, scenario=info["scenario"],
                    reward=episode["r"], length=episode["l"], kills=info["kills"],
                    success=info["is_success"], pickups=info["pickups"], cells=info["cells"],
                    tics=info["episode_tics"], reward_parts=info["episode_reward_parts"]))
        return True


def qualifies(level, state, result):
    return (state["level_steps"] >= level.get("min_steps", math.inf)
            and result[level["metric"]] >= level["promote_at"])


def build_model(env, device, schedule, checkpoint=None):
    if checkpoint is not None:
        model = RecurrentPPO.load(checkpoint, env=env, device=device,
                                  custom_objects=dict(learning_rate=schedule,
                                                      n_steps=config.N_STEPS,
                                                      batch_size=config.BATCH_SIZE,
                                                      n_epochs=config.N_EPOCHS,
                                                      gamma=config.GAMMA,
                                                      gae_lambda=config.GAE_LAMBDA,
                                                      target_kl=config.TARGET_KL))
        schedule.steps = model.num_timesteps
        return model
    return RecurrentPPO(
        DoomPolicy, env, learning_rate=schedule,
        n_steps=config.N_STEPS, batch_size=config.BATCH_SIZE, n_epochs=config.N_EPOCHS,
        gamma=config.GAMMA, gae_lambda=config.GAE_LAMBDA, ent_coef=config.ENT_COEF,
        target_kl=config.TARGET_KL, seed=config.SEED, device=device, verbose=1,
        policy_kwargs=dict(features_extractor_class=DoomFeatures,
                           lstm_hidden_size=config.LSTM_SIZE, n_lstm_layers=1,
                           shared_lstm=True, enable_critic_lstm=False,
                           net_arch=dict(pi=[64], vf=[64]), ortho_init=False))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render", action="store_true", help="Open a DOOM window for worker 0 (slower)")
    parser.add_argument("--steps", type=int, help="Additional decisions this launch; default: lifetime cap")
    parser.add_argument("--scenario", help="Train one scenario with automatic promotion disabled")
    parser.add_argument("--device", help="auto, cuda:0, cuda:1, or cpu")
    parser.add_argument("--envs", type=int, default=config.N_ENVS)
    parser.add_argument("--output", type=Path, help="Isolated run folder for experiments")
    parser.add_argument("--no-eval", action="store_true", help="Smoke tests/throughput measurements only")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.envs < 1 or (args.steps is not None and args.steps < 1):
        raise ValueError("--envs and --steps must be positive")
    os.chdir(ROOT)
    torch.set_num_threads(config.TORCH_THREADS)
    # Small recurrent batches do not benefit from large CPU thread pools.
    device = resolve_device(args.device)
    run_dir = args.output.resolve() if args.output else ROOT
    checkpoint_dir = run_dir / config.CHECKPOINT_DIR
    log_dir = run_dir / config.LOG_DIR
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    checkpoint, metadata = latest_checkpoint(checkpoint_dir)
    state = default_state() if metadata is None else {
        key: metadata[key] for key in default_state()}
    levels = scenarios.all_levels()
    if metadata:
        saved_indices = [i for i, level in enumerate(levels)
                         if level["scenario"] == metadata["scenario"]]
        if not saved_indices:
            raise ValueError("The saved scenario no longer exists")
        state["level"] = saved_indices[0]
    requested_scenario = args.scenario or (config.SCENARIO if not config.CURRICULUM_ENABLED else None)
    if requested_scenario:
        indices = [i for i, level in enumerate(levels) if level["scenario"] == requested_scenario]
        if not indices:
            raise ValueError(f"Unknown scenario: {requested_scenario}")
        requested = indices[0]
        if metadata and state["level"] != requested:
            state.update(level=requested, level_steps=0, promote_passes=0)
        else:
            state["level"] = requested
    if not 0 <= state["level"] < len(levels):
        raise ValueError("Saved level no longer exists in this curriculum")
    if metadata and metadata["rewards"] != fingerprint():
        print("[train] Rewards changed; resetting mastery evidence.")
        state.update(level_steps=0, promote_passes=0)
    env = None
    model = None
    try:
        factories = [partial(make_env, rank, levels[state["level"]], args.render) for rank in range(args.envs)]
        env = SubprocVecEnv(factories, start_method="spawn") if args.envs > 1 else DummyVecEnv(factories)
        if config.NORMALIZE_REWARD:
            stats_name = metadata.get("vecnormalize") if metadata else None
            env = (VecNormalize.load(checkpoint_dir / stats_name, env) if stats_name else
                   VecNormalize(env, norm_obs=False, norm_reward=True, gamma=config.GAMMA))
            env.training = True
        schedule = GlobalLearningRate()
        model = build_model(env, device, schedule, checkpoint)
        if metadata and model.num_timesteps != metadata["num_timesteps"]:
            raise ValueError("Checkpoint training counter does not match manifest")
        model.set_logger(configure(str(log_dir / time.strftime("run_%Y%m%d_%H%M%S")), ["stdout", "csv"]))
        learning = LearningLog(state, schedule, log_dir)
        callbacks = [learning]
        target = model.num_timesteps+args.steps if args.steps else config.TOTAL_STEPS
        print(f"[train] Starting level: {levels[state['level']]['name']}; lifetime steps: {model.num_timesteps}")
        print(f"[train] Parameters: {sum(p.numel() for p in model.policy.parameters()):,}")
        while model.num_timesteps < target:
            chunk = min(config.CHECKPOINT_EVERY, config.EVAL_EVERY, target-model.num_timesteps)
            model.learn(total_timesteps=chunk, callback=callbacks, reset_num_timesteps=False)
            if not args.no_eval and model.num_timesteps-state["last_eval_at"] >= config.EVAL_EVERY:
                level = levels[state["level"]]
                state["eval_round"] += 1
                seed = config.EVAL_SEED+state["eval_round"]*config.EVAL_EPISODES
                result = evaluate(model, level, config.EVAL_EPISODES, seed)
                state["last_eval_at"] = model.num_timesteps
                record_json(log_dir / "evaluations.jsonl", dict(
                    timesteps=model.num_timesteps, scenario=level["scenario"], **result))
                print(f"[eval] {level['scenario']}: {result}")
                automatic = (not args.scenario and config.CURRICULUM_ENABLED
                             and config.AUTO_PROMOTE)
                if automatic and state["level"] < scenarios.builtin_count()-1:
                    state["promote_passes"] = state["promote_passes"]+1 if qualifies(level, state, result) else 0
                    if state["promote_passes"] >= config.PROMOTE_PASSES:
                        state["mastery"][level["scenario"]] = result
                        switch_level(model, env, state, state["level"]+1)
                        print(f"[curriculum] Now training {levels[state['level']]['name']}")
            save_checkpoint(model, state, checkpoint_dir)
    except (KeyboardInterrupt, EvaluationCancelled):
        print("[train] Stop requested; saving current model.")
    finally:
        try:
            if model is not None:
                save_checkpoint(model, state, checkpoint_dir)
        finally:
            if env:
                env.close()


if __name__ == "__main__":
    main()
