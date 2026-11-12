"""Held-out, seeded evaluation with recurrent state isolated per episode."""
import numpy as np
from doom_env import DoomEnv


class EvaluationCancelled(Exception):
    pass


def evaluate(model, level, episodes, seed, abort=None):
    env = DoomEnv(scenario=level["scenario"], cfg_path=level.get("cfg"),
                  wad_path=level.get("wad"))
    rows = []
    try:
        for episode in range(episodes):
            obs, _ = env.reset(seed=seed+episode)
            memory = None
            start = np.ones(1, dtype=bool)
            total = 0.0
            while True:
                if abort is not None and abort():
                    raise EvaluationCancelled()
                action, memory = model.predict(obs, state=memory,
                                               episode_start=start, deterministic=True)
                start[:] = False
                obs, reward, terminated, truncated, info = env.step(int(action))
                total += reward
                if terminated or truncated:
                    rows.append(dict(reward=total, kills=info["kills"],
                                     tics=info["episode_tics"], pickups=info["pickups"],
                                     cells=info["cells"], success=float(info["is_success"]),
                                     dead=float(info["dead"])))
                    break
    finally:
        env.close()
    return dict(success_rate=float(np.mean([r["success"] for r in rows])),
                mean_reward=float(np.mean([r["reward"] for r in rows])),
                mean_kills=float(np.mean([r["kills"] for r in rows])),
                mean_tics=float(np.mean([r["tics"] for r in rows])),
                mean_pickups=float(np.mean([r["pickups"] for r in rows])),
                mean_cells=float(np.mean([r["cells"] for r in rows])),
                episodes=episodes, seed=seed)
