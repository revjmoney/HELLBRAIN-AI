"""HELLBRAIN training settings. Everything tunable lives here."""
# Recurrent image + inventory policy, small enough for a 4 GB GPU.
SCENARIO = "basic"
TOTAL_STEPS = 50_000_000
N_ENVS = 8  # parallel Doom workers; lower with --envs 4 on smaller machines
N_STEPS = 256
BATCH_SIZE = 256
N_EPOCHS = 4
LEARNING_RATE = 0.00025
MIN_LEARNING_RATE = 0.000025
LR_DECAY = True
GAMMA = 0.995
GAE_LAMBDA = 0.95
ENT_COEF = 0.01
MIN_ENT_COEF = 0.003
TARGET_KL = 0.03
NORMALIZE_REWARD = False  # bounded, consistent reward units across tasks
DEVICE = "auto"  # CUDA if available (prefers a second GPU, leaving GPU 0 for the display), else CPU
TORCH_THREADS = 2
WINDOWS_TIMER_MS = 1  # remove coarse Windows IPC polling delays; balanced on close
SEED = 42
FRAME_WIDTH = 84
FRAME_HEIGHT = 84
SKIP_FRAMES = 4
CUSTOM_EPISODE_TICS = 4200
LSTM_SIZE = 128
CHECKPOINT_DIR = "checkpoints"
CHECKPOINT_EVERY = 50_000
LOG_DIR = "logs"
EVAL_EVERY = 50_000
EVAL_EPISODES = 12
EVAL_SEED = 100_000
PROMOTE_PASSES = 2  # consecutive independent evaluation batches
CURRICULUM_ENABLED = True
AUTO_PROMOTE = True
START_LEVEL = 0
CURRICULUM = [
    {"scenario": "basic", "name": "BASIC TRAINING", "metric": "success_rate", "promote_at": 0.85, "min_steps": 100_000},
    {"scenario": "defend_the_center", "name": "360 DEFENSE", "metric": "mean_kills", "promote_at": 8, "min_steps": 200_000},
    {"scenario": "deadly_corridor", "name": "DEADLY CORRIDOR", "metric": "success_rate", "promote_at": 0.65, "min_steps": 200_000},
    {"scenario": "health_gathering", "name": "SURVIVAL", "metric": "mean_tics", "promote_at": 1000, "min_steps": 200_000},
    {"scenario": "my_way_home", "name": "THE MAZE", "metric": "success_rate", "promote_at": 0.65, "min_steps": 200_000},
    {"scenario": "deathmatch", "name": "DEATHMATCH", "metric": "mean_kills", "promote_at": float("inf"), "min_steps": 400_000},
]
# Kill and completion bonuses dominate bounded exploration and pickup bonuses.
KILL_REWARD = 2.0
COMPLETION_REWARD = 10.0
DAMAGE_DEALT_REWARD = 0.002
DAMAGE_TAKEN_COST = 0.01
AMMO_SPENT_COST = 0.005
DEATH_COST = 1.0
STEP_COST = 0.001
EXPLORATION_CELL_SIZE = 64.0
NEW_CELL_REWARD = 0.025
EXPLORATION_BUDGET = 2.0
HEALTH_PICKUP_REWARD = 0.04
ARMOR_PICKUP_REWARD = 0.01
AMMO_PICKUP_REWARD = 0.02
WEAPON_PICKUP_REWARD = 0.5
POWERUP_PICKUP_REWARD = 0.5
PICKUP_BUDGET = 4.0
AMMO_CAPACITIES = (200, 50, 300, 300, 100, 100, 100, 100, 100, 100)
# Keep the survival task's clock reward. Native scores remain logged separately.
# Other tasks use explicit kills/completion, avoiding duplicate kill bonuses
# and reversible corridor-distance rewards.
NATIVE_REWARD_WEIGHTS = {"health_gathering": 0.01}
