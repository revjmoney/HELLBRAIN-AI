"""Seeded Doom environment with pixels, inventory status, and task rewards."""
import os
import cv2
import numpy as np
import vizdoom as vzd
from gymnasium import Env, spaces
import config
from rewards import RewardTracker, Snapshot
from windows_timing import WindowsTimer

SCREEN_WIDTH, SCREEN_HEIGHT = 320, 240
FRAME_WIDTH, FRAME_HEIGHT = config.FRAME_WIDTH, config.FRAME_HEIGHT
FRAME_STACK, SKIP_FRAMES = 4, config.SKIP_FRAMES
ACTION_LABELS = ["FWD", "STRF-L", "STRF-R", "TRN-L", "TRN-R", "FIRE",
                 "FWD-L", "FWD-R", "FWD+FIRE", "TRN-L+FIRE", "TRN-R+FIRE",
                 "USE", "BACK", "STRF-L+FIRE", "STRF-R+FIRE", "NEXT-GUN", "WAIT"]


class DoomEnv(Env):
    metadata = {"render_modes": ["human", "rgb_array"]}

    def __init__(self, scenario="basic", render=False, cfg_path=None,
                 wad_path=None, reward_mode="native", shaping=True):
        super().__init__()
        self.render_mode = "human" if render else "rgb_array"
        self._render = render
        self._pending = None
        self._last_color = None
        self._signature = (scenario, cfg_path, wad_path, reward_mode, shaping)
        combinations = [(0,), (1,), (2,), (3,), (4,), (5,), (0,3), (0,4),
                        (0,5), (3,5), (4,5), (6,), (7,), (1,5), (2,5), (8,), ()]
        self._actions = [[i in combo for i in range(9)] for combo in combinations]
        self.action_space = spaces.Discrete(len(self._actions))
        self.observation_space = spaces.Dict({
            "screen": spaces.Box(0, 255, (FRAME_STACK, FRAME_HEIGHT, FRAME_WIDTH), np.uint8),
            # Health/armor, ten ammo pools, ten owned weapons, selected ammo,
            # selected weapon, time remaining, and six task identifiers.
            "status": spaces.Box(0.0, 1.0, (31,), np.float32),
        })
        cv2.setNumThreads(1)
        self._timer = WindowsTimer(config.WINDOWS_TIMER_MS)
        try:
            self._setup_game(*self._signature[:3])
        except BaseException:
            self.close()
            raise

    def _setup_game(self, scenario, cfg_path=None, wad_path=None):
        self._scenario = scenario
        self.game = vzd.DoomGame()
        cfg = cfg_path or os.path.join(vzd.scenarios_path, f"{scenario}.cfg")
        wad = wad_path or os.path.join(vzd.scenarios_path, f"{scenario}.wad")
        if os.path.isfile(cfg):
            self.game.load_config(cfg)
        elif cfg_path:
            raise FileNotFoundError(cfg_path)
        else:
            self.game.set_episode_timeout(config.CUSTOM_EPISODE_TICS)
            self.game.set_doom_map("MAP01")
        if not os.path.isfile(wad):
            self.game.close()
            raise FileNotFoundError(wad)
        self.game.set_doom_scenario_path(wad)
        self.game.set_available_buttons([
            vzd.Button.MOVE_FORWARD, vzd.Button.MOVE_LEFT, vzd.Button.MOVE_RIGHT,
            vzd.Button.TURN_LEFT, vzd.Button.TURN_RIGHT, vzd.Button.ATTACK,
            vzd.Button.USE, vzd.Button.MOVE_BACKWARD, vzd.Button.SELECT_NEXT_WEAPON,
        ])
        names = ["KILLCOUNT", "HEALTH", "ARMOR", "ITEMCOUNT", "DAMAGECOUNT",
                 "POSITION_X", "POSITION_Y", "SELECTED_WEAPON", "SELECTED_WEAPON_AMMO"]
        names += [f"AMMO{i}" for i in range(10)] + [f"WEAPON{i}" for i in range(10)]
        for name in names:
            self.game.add_available_game_variable(getattr(vzd.GameVariable, name))
        self.game.set_screen_resolution(vzd.ScreenResolution.RES_320X240)
        self.game.set_screen_format(vzd.ScreenFormat.RGB24)
        self.game.set_window_visible(self._render)
        self.game.set_sound_enabled(False)
        self.game.init()
        self._tracker = RewardTracker(scenario)

    def queue_scenario(self, scenario, cfg_path=None, wad_path=None,
                       reward_mode="native", shaping=True):
        self._pending = (scenario, cfg_path, wad_path, reward_mode, shaping)

    def _read(self, name):
        return float(self.game.get_game_variable(getattr(vzd.GameVariable, name)))

    def _snapshot(self):
        return Snapshot(
            health=max(0, self._read("HEALTH")), armor=max(0, self._read("ARMOR")),
            ammo=tuple(self._read(f"AMMO{i}") for i in range(10)),
            weapons=tuple(self._read(f"WEAPON{i}") for i in range(10)),
            selected_ammo=max(0, self._read("SELECTED_WEAPON_AMMO")),
            selected_weapon=int(self._read("SELECTED_WEAPON")),
            kills=int(self._read("KILLCOUNT")), items=int(self._read("ITEMCOUNT")),
            damage=self._read("DAMAGECOUNT"), x=self._read("POSITION_X"), y=self._read("POSITION_Y"))

    def _capture(self):
        state = self.game.get_state()
        if state is not None:
            self._last_color = state.screen_buffer.copy()
        if self._last_color is None:
            self._last_color = np.zeros((SCREEN_HEIGHT, SCREEN_WIDTH, 3), np.uint8)
        gray = cv2.cvtColor(self._last_color, cv2.COLOR_RGB2GRAY)
        return cv2.resize(gray, (FRAME_WIDTH, FRAME_HEIGHT), interpolation=cv2.INTER_AREA)

    def _observation(self, state):
        timeout = self.game.get_episode_timeout()
        remaining = max(0, 1-self.game.get_episode_time() / timeout) if timeout else 1
        task = [float(self._scenario == level["scenario"]) for level in config.CURRICULUM]
        status = [state.health / 200, state.armor / 200]
        status += [a / cap for a, cap in zip(state.ammo, config.AMMO_CAPACITIES)]
        status += [float(w > 0) for w in state.weapons]
        status += [state.selected_ammo / 200, state.selected_weapon / 9, remaining] + task
        return {"screen": self._frames.copy(), "status": np.clip(status, 0, 1).astype(np.float32)}

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if self._pending is not None:
            if self._pending != self._signature:
                self.game.close()
                self._signature = self._pending
                self._last_color = None
                self._setup_game(*self._signature[:3])
            self._pending = None
        if seed is not None:
            self.game.set_seed(int(seed) % (2**32))
        self.game.new_episode()
        self._last_color = None
        self._frames = np.repeat(self._capture()[None], FRAME_STACK, axis=0)
        state = self._snapshot()
        self._tracker.reset(state)
        self._native_total = 0.0
        return self._observation(state), {"scenario": self._scenario}

    def step(self, action):
        native = float(self.game.make_action(self._actions[int(action)], SKIP_FRAMES))
        self._native_total += native
        finished = self.game.is_episode_finished()
        dead = self.game.is_player_dead()
        timeout = finished and self.game.is_episode_timeout_reached() and not dead
        terminated = finished and not timeout
        success = finished and not dead and not timeout
        state = self._snapshot()
        reward, parts = self._tracker.transition(state, native, success, dead)
        # No engine screen after termination: last available screen, but CURRENT
        # inventory/time. Never return a newly reset episode as terminal state.
        self._frames[:-1] = self._frames[1:]
        self._frames[-1] = self._capture()
        info = dict(kills=state.kills, ammo=int(state.selected_ammo), health=int(state.health),
                    raw_reward=reward, native_reward=self._native_total,
                    scenario=self._scenario, is_success=success, dead=dead,
                    episode_tics=self.game.get_episode_time(), pickups=self._tracker.pickups,
                    cells=len(self._tracker.visited), reward_parts=parts,
                    episode_reward_parts=dict(self._tracker.total))
        return self._observation(state), float(reward), terminated, bool(timeout), info

    def render(self):
        return self._last_color

    def close(self):
        try:
            if hasattr(self, "game"):
                self.game.close()
        finally:
            self._timer.close()


if __name__ == "__main__":
    env = DoomEnv(render=True)
    env.reset(seed=42)
    try:
        for _ in range(500):
            _, _, terminated, truncated, _ = env.step(env.action_space.sample())
            if terminated or truncated:
                env.reset()
    finally:
        env.close()
