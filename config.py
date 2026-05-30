"""config.py -- DOOM standalone trainer settings (read me in 30 seconds)."""

# Any built-in VizDoom scenario:
#   basic | defend_the_center | deadly_corridor | my_way_home |
#   health_gathering | deathmatch
SCENARIO = "deadly_corridor"

# ── PPO / training ───────────────────────────────────────────────────────────
TOTAL_STEPS   = 10_000_000     # Ctrl-C any time; resumes from newest checkpoint
LEARNING_RATE = 3e-4
N_STEPS       = 2048
BATCH_SIZE    = 64
N_EPOCHS      = 4
DEVICE        = "cuda"         # "cuda" or "cpu" (auto-falls back to cpu)

CHECKPOINT_DIR   = "checkpoints"
CHECKPOINT_EVERY = 50_000

# DOOM uses VizDoom's free/libre Freedoom assets, so there's nothing to gate.
COMMERCIAL_ROM = False
