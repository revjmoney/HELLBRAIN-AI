"""
doom_env.py
-----------
VizDoom environment wrapper for our Doom RL agent.
Translates between Doom's game state and what Stable-Baselines3 expects.
"""

import os

import vizdoom as vzd
import numpy as np
import cv2
from gymnasium import Env, spaces


# ── Tuning knobs ──────────────────────────────────────────────────────────────
SCREEN_WIDTH  = 320  # native VizDoom render size (RES_320X240)
SCREEN_HEIGHT = 240
FRAME_WIDTH  = 160   # agent's downscaled view (for speed)
FRAME_HEIGHT = 120
FRAME_STACK  = 4     # stack 4 frames so the AI can sense motion
SKIP_FRAMES  = 4     # repeat each action N frames (makes training faster)
# Reward comes from each scenario's NATIVE VizDoom reward (make_action), so the
# same env scores every curriculum level correctly without per-scenario shaping.
# ─────────────────────────────────────────────────────────────────────────────


class DoomEnv(Env):
    """
    A Gymnasium-compatible wrapper around VizDoom.

    The agent sees a stack of 4 grayscale frames (160x120) and can pick
    from a discrete set of actions each step.
    """

    metadata = {"render_modes": ["human", "rgb_array"]}

    def __init__(self, scenario="basic", render=False,
                 cfg_path=None, wad_path=None, reward_mode="native"):
        super().__init__()

        self.render_mode = "human" if render else "rgb_array"
        self._render = render
        self._scenario = scenario
        self._reward_mode = reward_mode   # "native" or "generic" (raw maps)
        self._pending = None              # queued (scenario, cfg, wad, reward)
        self._setup_game(scenario, render, cfg_path, wad_path)

        # Unified action space shared by EVERY scenario, so one trained policy
        # transfers across the curriculum. Buttons (set in _setup_game) are:
        #   0 MOVE_FORWARD  1 MOVE_LEFT  2 MOVE_RIGHT
        #   3 TURN_LEFT     4 TURN_RIGHT 5 ATTACK      6 USE
        # Each action below is a combo over those 7 buttons. Unused effects in a
        # given scenario are simply harmless.
        F, SL, SR, TL, TR, A, U = range(7)
        self._actions = [self._buttons(b) for b in (
            [F], [SL], [SR], [TL], [TR], [A],     # singles
            [F, A], [TL, A], [TR, A],             # move/turn while shooting
            [U],                                  # open doors / use
        )]
        self.action_space = spaces.Discrete(len(self._actions))

        # Observation: 4 stacked grayscale frames (unchanged across scenarios)
        self.observation_space = spaces.Box(
            low=0, high=255,
            shape=(FRAME_STACK, FRAME_HEIGHT, FRAME_WIDTH),
            dtype=np.uint8
        )

        self._frames = np.zeros(
            (FRAME_STACK, FRAME_HEIGHT, FRAME_WIDTH), dtype=np.uint8
        )

        self._prev_kills = 0
        self._prev_health = 100
        self._prev_pos = None        # (x, y) for generic-reward exploration

        # Last full-res color frame, cached for recording/stream
        self._last_color = None

        # Last-known game stats, surfaced via step() info for the dashboard
        self._last_stats = {"kills": 0, "ammo": 0, "health": 100}

    @staticmethod
    def _buttons(pressed):
        """Build a 7-element bool action vector from a list of button indices."""
        vec = [False] * 7
        for i in pressed:
            vec[i] = True
        return vec

    # ── Internal setup ────────────────────────────────────────────────────────

    def _setup_game(self, scenario: str, render: bool,
                    cfg_path=None, wad_path=None):
        self.game = vzd.DoomGame()
        self._scenario = scenario

        # Resolve config + scenario WAD. Built-in scenarios live in vizdoom's
        # path; custom ones pass explicit cfg/wad paths from the custom/ folder.
        cfg = cfg_path or os.path.join(vzd.scenarios_path, f"{scenario}.cfg")
        wad = wad_path or os.path.join(vzd.scenarios_path, f"{scenario}.wad")
        if os.path.exists(cfg):
            self.game.load_config(cfg)
        else:
            # raw map with no cfg: no ACS reward, so cap the episode ourselves
            self.game.set_episode_timeout(2100)   # ~60s at 35 tics
            self.game.set_doom_map("MAP01")
        if wad and os.path.exists(wad):
            self.game.set_doom_scenario_path(wad)

        # Override the button set so EVERY scenario exposes the same controls —
        # this keeps the action space identical across the curriculum so one
        # policy can carry its weights from level to level.
        self.game.set_available_buttons([
            vzd.Button.MOVE_FORWARD, vzd.Button.MOVE_LEFT, vzd.Button.MOVE_RIGHT,
            vzd.Button.TURN_LEFT, vzd.Button.TURN_RIGHT, vzd.Button.ATTACK,
            vzd.Button.USE,
        ])

        # Game variables for the dashboard + generic reward (on top of the cfg's).
        for gv in (vzd.GameVariable.KILLCOUNT, vzd.GameVariable.AMMO2,
                   vzd.GameVariable.HEALTH, vzd.GameVariable.POSITION_X,
                   vzd.GameVariable.POSITION_Y):
            self.game.add_available_game_variable(gv)

        # Screen format. We render in color (RGB24) so recordings/stream look
        # like real Doom; the agent only ever sees a grayscale downconvert of
        # this (see _get_frame), so training speed is unaffected.
        self.game.set_screen_resolution(vzd.ScreenResolution.RES_320X240)
        self.game.set_screen_format(vzd.ScreenFormat.RGB24)

        self.game.set_window_visible(render)
        self.game.set_sound_enabled(False)  # sound off for training speed

        self.game.init()

    def queue_scenario(self, scenario, cfg_path=None, wad_path=None,
                       reward_mode="native"):
        """Request a scenario switch; applied on the next reset(). Obs/action
        spaces are unchanged, so the PPO model keeps training seamlessly."""
        self._pending = (scenario, cfg_path, wad_path, reward_mode)

    def _get_frame(self) -> np.ndarray:
        """Grab current screen, downconvert to gray + resize, return (H, W) uint8.

        This is what the AGENT sees: small and grayscale for training speed.
        """
        color = self._get_color_frame()      # (H, W, 3) RGB, full res
        gray  = cv2.cvtColor(color, cv2.COLOR_RGB2GRAY)
        gray  = cv2.resize(gray, (FRAME_WIDTH, FRAME_HEIGHT),
                           interpolation=cv2.INTER_AREA)
        return gray

    def _get_color_frame(self) -> np.ndarray:
        """Grab current screen as full-res (H, W, 3) RGB for recording/stream.

        Caches the last good frame so callers still get a valid color frame
        when the episode has just finished (game state is None).
        """
        state = self.game.get_state()
        if state is None:
            if self._last_color is not None:
                return self._last_color
            return np.zeros((SCREEN_HEIGHT, SCREEN_WIDTH, 3), dtype=np.uint8)
        self._last_color = state.screen_buffer   # (H, W, 3) in RGB24
        return self._last_color

    def _push_frame(self, frame: np.ndarray):
        """Shift frame stack and add new frame at the end."""
        self._frames = np.roll(self._frames, -1, axis=0)
        self._frames[-1] = frame

    def _read_var(self, gv) -> int:
        """Read a game variable, guarded — not every scenario defines them all."""
        try:
            return int(self.game.get_game_variable(gv))
        except Exception:
            return 0

    # ── Gymnasium API ─────────────────────────────────────────────────────────

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        # Apply a queued scenario switch (the curriculum "level up").
        if self._pending and self._pending[0] != self._scenario:
            scen, cfg, wad, reward_mode = self._pending
            self.game.close()
            self._reward_mode = reward_mode
            self._setup_game(scen, self._render, cfg, wad)
        self._pending = None

        self.game.new_episode()

        # Clear frame stack with 4 copies of first frame
        first_frame = self._get_frame()
        self._frames = np.stack([first_frame] * FRAME_STACK, axis=0)

        self._prev_kills = self._read_var(vzd.GameVariable.KILLCOUNT)
        self._prev_health = self._read_var(vzd.GameVariable.HEALTH) or 100
        self._prev_pos = (self._read_var(vzd.GameVariable.POSITION_X),
                          self._read_var(vzd.GameVariable.POSITION_Y))

        return self._frames.copy(), {}

    def step(self, action: int):
        # Repeat the action for SKIP_FRAMES frames (faster training).
        act = self._actions[action]
        native = self.game.make_action(act, SKIP_FRAMES)

        done = self.game.is_episode_finished()

        # Track game variables for the dashboard (kills/ammo/health), guarded.
        kills  = self._read_var(vzd.GameVariable.KILLCOUNT)
        ammo   = self._read_var(vzd.GameVariable.AMMO2)
        health = self._read_var(vzd.GameVariable.HEALTH)

        # Reward: scenario's native reward, or our generic shaping for raw maps.
        if self._reward_mode == "generic":
            reward = self._generic_reward(kills, health)
        else:
            reward = float(native)
        self._prev_kills = max(self._prev_kills, kills)

        if not done:
            self._last_stats = {"kills": kills, "ammo": ammo, "health": health}
            self._push_frame(self._get_frame())
        else:
            self._last_stats = {**self._last_stats, "kills": kills}

        obs  = self._frames.copy()
        info = dict(self._last_stats)   # kills/ammo/health for dashboard + overlay
        truncated = False   # VizDoom handles episode length internally

        return obs, float(reward), done, truncated, info

    def _generic_reward(self, kills, health):
        """Shaped reward for raw maps with no ACS reward script: reward kills,
        survival and exploration; penalize taking damage."""
        r = 0.01                                    # small living reward
        r += 1.0 * max(0, kills - self._prev_kills)  # kills
        r -= 0.01 * max(0, self._prev_health - health)  # damage taken
        # exploration: reward distance moved (capped so it can't be farmed)
        px, py = self._read_var(vzd.GameVariable.POSITION_X), \
            self._read_var(vzd.GameVariable.POSITION_Y)
        if self._prev_pos is not None:
            dist = ((px - self._prev_pos[0]) ** 2 + (py - self._prev_pos[1]) ** 2) ** 0.5
            r += min(0.05, dist * 0.001)
        self._prev_pos = (px, py)
        self._prev_health = health
        return r

    def render(self):
        """Return current full-res color frame (H, W, 3) RGB for recording/stream."""
        return self._get_color_frame()

    def close(self):
        self.game.close()


# ── Quick smoke test ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Spinning up DoomEnv...")
    env = DoomEnv(scenario="basic", render=True)

    obs, _ = env.reset()
    print(f"Observation shape: {obs.shape}")   # should be (4, 120, 160)
    print(f"Action space:      {env.action_space}")

    total_reward = 0
    steps = 0

    for _ in range(500):
        action = env.action_space.sample()     # random agent for now
        obs, reward, done, _, _ = env.step(action)
        total_reward += reward
        steps += 1
        if done:
            print(f"Episode ended after {steps} steps | reward: {total_reward:.2f}")
            obs, _ = env.reset()
            total_reward = 0
            steps = 0

    env.close()
    print("Smoke test passed ✓")
