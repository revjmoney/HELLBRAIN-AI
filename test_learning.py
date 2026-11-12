"""Regression tests for reward loopholes, curriculum boundaries and checkpoint resume."""
from dataclasses import replace
import json
import types

import numpy as np
import pytest
import torch
from gymnasium import Env, spaces
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.monitor import Monitor

import config
import doom_env
from rewards import RewardTracker, Snapshot
from train import (GlobalLearningRate, build_model, default_state, latest_checkpoint,
                   qualifies, save_checkpoint, switch_level)


def tracker(state=Snapshot(), scenario="deathmatch"):
    result = RewardTracker(scenario)
    result.reset(state)
    return result


def test_kills_completion_dominate_damage_and_exploration():
    t = tracker()
    reward, parts = t.transition(Snapshot(kills=1, health=80), success=True)
    assert parts["kill"] == 2
    assert parts["completion"] == 10
    assert reward > 11


def test_revisits_and_stationary_defense_do_not_pay():
    t = tracker()
    assert t.transition(Snapshot(x=80))[1]["exploration"] > 0
    assert t.transition(Snapshot(x=0))[1]["exploration"] == 0
    assert t.transition(Snapshot(x=80))[1]["exploration"] == 0
    assert tracker(scenario="defend_the_center").transition(Snapshot(x=80))[1]["exploration"] == 0


def test_exploration_has_episode_budget():
    t = tracker()
    for i in range(1, 400):
        t.transition(Snapshot(x=i*80))
    assert t.exploration_paid == pytest.approx(config.EXPLORATION_BUDGET)


def test_health_is_more_valuable_when_needed_and_cannot_be_farmed():
    low = Snapshot(health=20)
    high = Snapshot(health=80)
    t = tracker(low)
    needed = t.transition(replace(low, health=40))[1]["pickup"]
    unneeded = tracker(high).transition(replace(high, health=100))[1]["pickup"]
    assert needed > unneeded > 0
    t.transition(low)
    assert t.transition(replace(low, health=40))[1]["pickup"] == 0


def test_weapon_switch_never_pays_ammo_reward():
    state = Snapshot(ammo=(10, 50)+(0,)*8, selected_ammo=10)
    t = tracker(state)
    assert t.transition(replace(state, selected_ammo=50, selected_weapon=2))[1]["pickup"] == 0


def test_ammo_pickup_priority_and_powerups():
    empty = Snapshot(selected_ammo=0)
    full = replace(empty, selected_ammo=100)
    ammo = (20,)+(0,)*9
    a = tracker(empty).transition(replace(empty, ammo=ammo))[1]["pickup"]
    b = tracker(full).transition(replace(full, ammo=ammo))[1]["pickup"]
    assert a > b > 0
    assert tracker().transition(Snapshot(items=1))[1]["pickup"] > 0
    assert tracker().transition(Snapshot(armor=50))[1]["pickup"] > 0


def test_pickup_budget_and_no_death_reset_bonus():
    t = tracker()
    for i in range(40):
        t.transition(Snapshot(x=80*i, health=10))
        t.transition(Snapshot(x=80*i, health=100, items=i))
    assert t.pickup_paid <= config.PICKUP_BUDGET
    assert tracker(Snapshot(health=10)).transition(Snapshot(health=100), dead=True)[1]["pickup"] == 0


class SyntheticDoom(Env):
    """Exercises the real policy/optimizer without requiring OS engine IPC."""
    def __init__(self):
        self.observation_space = spaces.Dict({
            "screen": spaces.Box(0, 255, (4, config.FRAME_HEIGHT, config.FRAME_WIDTH), np.uint8),
            "status": spaces.Box(0.0, 1.0, (31,), np.float32),
        })
        self.action_space = spaces.Discrete(17)
        self.pending = self.scenario = "basic"
        self.steps = 0

    def queue_scenario(self, scenario, **kwargs):
        self.pending = scenario

    def obs(self):
        return dict(screen=np.full((4,84,84), self.steps % 255, np.uint8),
                    status=np.zeros(31, np.float32))

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.scenario = self.pending
        self.steps = 0
        return self.obs(), {}

    def step(self, action):
        self.steps += 1
        return self.obs(), float(action == 5), False, self.steps >= 12, {}


def test_recurrent_update_resume_and_synchronized_switch(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "N_STEPS", 16)
    monkeypatch.setattr(config, "BATCH_SIZE", 16)
    monkeypatch.setattr(config, "N_EPOCHS", 1)
    torch.set_num_threads(2)
    env = DummyVecEnv([lambda: Monitor(SyntheticDoom()), lambda: Monitor(SyntheticDoom())])
    model = build_model(env, "cpu", GlobalLearningRate())
    model.learn(32)
    state = default_state()
    save_checkpoint(model, state, tmp_path)
    path, meta = latest_checkpoint(tmp_path)
    assert meta["num_timesteps"] == 32
    restored = build_model(env, "cpu", GlobalLearningRate(), path)
    restored.learn(32, reset_num_timesteps=False)
    assert restored.num_timesteps == 64
    switch_level(restored, env, state, 1)
    assert env.get_attr("scenario") == ["defend_the_center"]*2
    assert restored._last_obs is None
    assert state["level_steps"] == 0
    restored.learn(32, reset_num_timesteps=False)
    assert restored.num_timesteps == 96
    # A mismatched model/manifest cannot be resumed.
    manifest = path.with_suffix(".json")
    broken = json.loads(manifest.read_text())
    broken["model_sha256"] = "wrong"
    manifest.write_text(json.dumps(broken))
    assert latest_checkpoint(tmp_path) == (None, None)
    env.close()


def test_mastery_requires_real_metric_and_minimum_training():
    level = config.CURRICULUM[0]
    state = default_state()
    assert not qualifies(level, state, {"success_rate": 1.0})
    state["level_steps"] = level["min_steps"]
    assert not qualifies(level, state, {"success_rate": 0.5})
    assert qualifies(level, state, {"success_rate": 0.95})


def test_lr_does_not_decay_to_zero_each_evaluation_chunk():
    schedule = GlobalLearningRate()
    assert schedule(0.0) == config.LEARNING_RATE
    schedule.steps = config.TOTAL_STEPS*2
    assert schedule(1.0) == pytest.approx(config.MIN_LEARNING_RATE)


def test_timeout_and_death_have_distinct_flags():
    env = object.__new__(doom_env.DoomEnv)
    env._actions = [[False]*9]
    env._scenario = "basic"
    env._frames = np.zeros((4,84,84), np.uint8)
    env._native_total = 0
    env._tracker = tracker(scenario="basic")
    env._snapshot = lambda: Snapshot()
    env._capture = lambda: np.zeros((84,84), np.uint8)
    env._observation = lambda s: {}
    env.game = types.SimpleNamespace(make_action=lambda *args: 0,
                                    is_episode_finished=lambda: True,
                                    is_player_dead=lambda: False,
                                    is_episode_timeout_reached=lambda: True,
                                    get_episode_time=lambda: 300)
    _, _, terminated, truncated, info = env.step(0)
    assert not terminated and truncated and not info["is_success"]
    env.game.is_player_dead = lambda: True
    assert env.step(0)[2:4] == (True, False)
    env.game.is_player_dead = lambda: False
    env.game.is_episode_timeout_reached = lambda: False
    assert env.step(0)[4]["is_success"]


def test_early_task_constraints_apply_to_rollout_and_prediction():
    env = DummyVecEnv([SyntheticDoom])
    torch.set_num_threads(2)
    model = build_model(env, "cpu", GlobalLearningRate())
    obs = env.reset()
    obs["status"][:, -6] = 1
    tensor, _ = model.policy.obs_to_tensor(obs)
    starts = torch.ones(1)
    with torch.no_grad():
        actions, _, _, _ = model.policy(tensor, model._last_lstm_states, starts)
        assert int(actions[0]) in (1, 2, 5)
        dist, _ = model.policy.get_distribution(tensor, model._last_lstm_states.pi, starts)
        probs = dist.distribution.probs[0]
        assert probs[[0,3,4,6,7,8,9,10,11,12,13,14,15,16]].sum().item() == 0
    env.close()


def test_windows_timer_requests_are_balanced(monkeypatch):
    import windows_timing
    calls = []

    class Function:
        def __init__(self, name):
            self.name = name

        def __call__(self, value):
            calls.append((self.name, value))
            return 0

    api = types.SimpleNamespace(timeBeginPeriod=Function("begin"),
                                timeEndPeriod=Function("end"))
    monkeypatch.setattr(windows_timing.sys, "platform", "win32")
    monkeypatch.setattr(windows_timing.ctypes, "WinDLL", lambda name: api, raising=False)
    timer = windows_timing.WindowsTimer(1)
    timer.close()
    timer.close()
    assert calls == [("begin", 1), ("end", 1)]
    windows_timing.WindowsTimer(0).close()
    assert len(calls) == 2


def test_failed_engine_setup_releases_timer(monkeypatch):
    closed = []
    monkeypatch.setattr(doom_env, "WindowsTimer", lambda ms:
                        types.SimpleNamespace(close=lambda: closed.append(True)))

    def fail(env, *args):
        raise RuntimeError("engine setup failed")

    monkeypatch.setattr(doom_env.DoomEnv, "_setup_game", fail)
    with pytest.raises(RuntimeError, match="engine setup failed"):
        doom_env.DoomEnv()
    assert closed == [True]
