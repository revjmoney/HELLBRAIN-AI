"""
pokemon_env.py
--------------
PyBoy (Game Boy) environment wrapper for our Pokémon Red RL agent — the
Pokémon-edition counterpart to the original doom_env.py.

It deliberately mirrors DoomEnv's public surface (same observation shape, a
discrete action space, `render()` returning a full-res RGB frame, and a no-op
`queue_scenario`) so the rest of HELLBRAIN — train.py, the dashboard, recorder,
overlay and reel tooling — drives it unchanged.

The agent sees a stack of 4 grayscale frames (160x120). Reward is the
Whidden-style "make progress" signal: badges, party levels, story events,
Pokédex entries and map exploration only ever ADD reward (tracked as monotonic
maxima so healing/backtracking can't farm it), with a small faint penalty.
"""

import io
import os

import numpy as np
import cv2
from gymnasium import Env, spaces

import config
import pokemon_ram as ram


# ── Tuning knobs (frame geometry shared with the Doom build) ─────────────────
GB_WIDTH  = 160   # native Game Boy screen
GB_HEIGHT = 144
FRAME_WIDTH  = 160   # agent's downscaled view
FRAME_HEIGHT = 120
FRAME_STACK  = 4     # stack 4 frames so the AI can sense motion
# ─────────────────────────────────────────────────────────────────────────────


# Buttons the agent can press (PyBoy v2 button names). One discrete action each.
ACTIONS = ["up", "down", "left", "right", "a", "b", "start"]


class PokemonEnv(Env):
    """A Gymnasium-compatible wrapper around PyBoy running Pokémon Red."""

    metadata = {"render_modes": ["human", "rgb_array"]}

    def __init__(self, rom_path=None, init_state=None, render=False,
                 act_freq=None, max_steps=None):
        super().__init__()

        self.render_mode = "human" if render else "rgb_array"
        self._render = render
        self._rom_path = rom_path or config.ROM_PATH
        self._init_state = init_state if init_state is not None else config.INIT_STATE
        self._act_freq = act_freq or config.ACT_FREQ
        self._max_steps = max_steps or config.EP_MAX_STEPS

        if not self._rom_path or not os.path.exists(self._rom_path):
            raise FileNotFoundError(
                "Pokémon Red ROM not found. Set config.ROM_PATH to your legally "
                f"owned PokemonRed.gb (got: {self._rom_path!r}).")

        self._boot_pyboy()

        # Discrete action space (one button per action) — small + transferable.
        self.action_space = spaces.Discrete(len(ACTIONS))

        # Observation: 4 stacked grayscale frames (identical shape to the Doom
        # build, so PPO's CnnPolicy needs no changes).
        self.observation_space = spaces.Box(
            low=0, high=255,
            shape=(FRAME_STACK, FRAME_HEIGHT, FRAME_WIDTH),
            dtype=np.uint8,
        )
        self._frames = np.zeros(
            (FRAME_STACK, FRAME_HEIGHT, FRAME_WIDTH), dtype=np.uint8)

        # Last full-res color frame, cached for recording/stream.
        self._last_color = None

        # Progress trackers (reset each episode in reset()).
        self._steps = 0
        self._seen = set()
        self._max_badges = self._max_level = 0
        self._max_event = self._max_dex = 0
        self._prev_hp = 1.0
        self._last_stats = {"kills": 0, "health": 100, "badges": 0,
                            "level_sum": 0, "map_name": "", "explored": 0}

    # ── Internal setup ────────────────────────────────────────────────────────

    def _boot_pyboy(self):
        from pyboy import PyBoy   # imported lazily so the module loads w/o pyboy
        window = "SDL2" if self._render else "null"
        self.pyboy = PyBoy(self._rom_path, window=window, sound_emulated=False)
        # Unbounded speed for headless training; real-time when rendering.
        self.pyboy.set_emulation_speed(0 if not self._render else 1)

        # Establish the per-episode reset point: load the user's init state if
        # present (recommended — skips the unlearnable intro/name-entry), else
        # just boot the ROM. Then snapshot it into memory for fast resets.
        if self._init_state and os.path.exists(self._init_state):
            with open(self._init_state, "rb") as f:
                self.pyboy.load_state(f)
        else:
            print("[pokemon_env] No INIT_STATE found - booting from the title "
                  "screen. Training is far easier from an in-game .state; run "
                  "make_init_state.py (or '1. Make Init State.bat') to create one.")
            self.pyboy.tick(180, True)   # let the boot logo settle

        self._reset_snapshot = io.BytesIO()
        self.pyboy.save_state(self._reset_snapshot)

    def queue_scenario(self, *args, **kwargs):
        """No-op. Pokémon is one continuous game (no curriculum), but train.py's
        reset path calls this via env_method — so we accept and ignore it."""
        return None

    def _get_color_frame(self) -> np.ndarray:
        """Full-res (H, W, 3) RGB for recording/stream. Caches the last frame."""
        rgba = self.pyboy.screen.ndarray            # (144, 160, 4) RGBA uint8
        self._last_color = np.ascontiguousarray(rgba[:, :, :3])
        return self._last_color

    def _get_frame(self) -> np.ndarray:
        """What the AGENT sees: grayscale, downscaled (FRAME_HEIGHT, FRAME_WIDTH)."""
        color = self._get_color_frame()
        gray = cv2.cvtColor(color, cv2.COLOR_RGB2GRAY)
        if (FRAME_WIDTH, FRAME_HEIGHT) != (GB_WIDTH, GB_HEIGHT):
            gray = cv2.resize(gray, (FRAME_WIDTH, FRAME_HEIGHT),
                              interpolation=cv2.INTER_AREA)
        return gray

    def _push_frame(self, frame: np.ndarray):
        self._frames = np.roll(self._frames, -1, axis=0)
        self._frames[-1] = frame

    # ── Gymnasium API ─────────────────────────────────────────────────────────

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self._reset_snapshot.seek(0)
        self.pyboy.load_state(self._reset_snapshot)

        self._steps = 0
        self._seen = set()
        self._max_badges = ram.badge_count(self.pyboy)
        self._max_level = ram.party_level_sum(self.pyboy)
        self._max_event = ram.event_count(self.pyboy)
        self._max_dex = ram.dex_owned(self.pyboy)
        self._prev_hp = ram.hp_fraction(self.pyboy)

        first = self._get_frame()
        self._frames = np.stack([first] * FRAME_STACK, axis=0)
        return self._frames.copy(), {}

    def step(self, action: int):
        # Press the chosen button, advance act_freq frames, release it.
        btn = ACTIONS[int(action)]
        self.pyboy.button_press(btn)
        self.pyboy.tick(self._act_freq, True)
        self.pyboy.button_release(btn)
        self._steps += 1

        reward = self._progress_reward()

        self._push_frame(self._get_frame())
        obs = self._frames.copy()

        terminated = False                      # the game never really "ends"
        truncated = self._steps >= self._max_steps
        info = dict(self._last_stats)
        return obs, float(reward), terminated, truncated, info

    def _progress_reward(self) -> float:
        """Reward = positive deltas of monotonic progress maxima + new-tile
        exploration - faint penalty. See module docstring."""
        w = config.REWARD_W
        badges = ram.badge_count(self.pyboy)
        level = ram.party_level_sum(self.pyboy)
        event = ram.event_count(self.pyboy)
        dex = ram.dex_owned(self.pyboy)
        hp = ram.hp_fraction(self.pyboy)

        r = 0.0
        r += w["badge"] * max(0, badges - self._max_badges)
        r += w["level"] * max(0, level - self._max_level)
        r += w["event"] * max(0, event - self._max_event)
        r += w["dex"] * max(0, dex - self._max_dex)
        self._max_badges = max(self._max_badges, badges)
        self._max_level = max(self._max_level, level)
        self._max_event = max(self._max_event, event)
        self._max_dex = max(self._max_dex, dex)

        # exploration: each (map, x, y) tile pays out once.
        pos = ram.position(self.pyboy)
        if pos not in self._seen:
            self._seen.add(pos)
            r += w["explore"]

        # faint: small penalty the step the party HP hits zero.
        if hp == 0.0 and self._prev_hp > 0.0:
            r += w["faint"]
        self._prev_hp = hp

        # Surface stats for the dashboard/overlay/milestones. NOTE: we reuse the
        # legacy secondary-metric key "kills" to carry the party LEVEL sum, so
        # the dashboard's graph/label plumbing is untouched — only the label
        # changes (config.PRIMARY_METRIC_LABEL = "LEVEL").
        self._last_stats = {
            "kills": level,
            "health": int(round(hp * 100)),
            "badges": badges,
            "level_sum": level,
            "map_name": ram.map_name(self.pyboy),
            "explored": len(self._seen),
        }
        return r

    def render(self):
        """Full-res color frame (H, W, 3) RGB for recording/stream."""
        return self._get_color_frame()

    def close(self):
        try:
            self.pyboy.stop(save=False)
        except Exception:
            pass


# ── Quick smoke test ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    if not config.ROM_PATH or not os.path.exists(config.ROM_PATH):
        raise SystemExit(
            "Set config.ROM_PATH to your PokemonRed.gb first (see README.md). "
            f"Current value: {config.ROM_PATH!r}")

    print("Spinning up PokemonEnv...")
    env = PokemonEnv(render=False)
    obs, _ = env.reset()
    print(f"Observation shape: {obs.shape}")   # (4, 120, 160)
    print(f"Action space:      {env.action_space} -> {ACTIONS}")

    total = 0.0
    for i in range(200):
        obs, reward, term, trunc, info = env.step(env.action_space.sample())
        total += reward
        if i == 0 or i == 199:
            print(f"step {i:3d} | r={reward:+.3f} | badges={info['badges']} "
                  f"| level_sum={info['level_sum']} | hp%={info['health']} "
                  f"| map={info['map_name']} | explored={info['explored']}")
        if trunc:
            obs, _ = env.reset()
    print(f"200 steps total reward: {total:+.2f}")

    color = env.render()
    print(f"Broadcast frame: shape={color.shape} dtype={color.dtype} "
          f"nonzero={np.count_nonzero(color)}")
    env.close()
    print("Smoke test passed [OK]")
