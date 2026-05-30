"""config.py -- POKÉMON RED standalone trainer settings (read me in 30 seconds)."""

# ── Your ROM (supply your own legally-owned copy) ────────────────────────────
ROM_PATH   = r"roms/PokemonRed.gb"    # put your ROM here (Gen-1 RED)
INIT_STATE = r"states/init.state"     # make one with: python make_init_state.py

# ── Emulator ─────────────────────────────────────────────────────────────────
ACT_FREQ     = 24       # Game Boy frames each action is held
EP_MAX_STEPS = 16384    # truncate an episode after this many actions

# Reward: a "make progress" signal -- every term only ADDS (monotonic maxima),
# so healing / backtracking can't farm it. See pokemon_env._progress_reward.
REWARD_W = dict(
    badge=16.0,    # per new Gym badge
    level=1.0,     # per party-level gained
    event=1.0,     # per new story event flag
    dex=2.0,       # per new Pokedex entry owned
    explore=0.02,  # per newly-seen (map, x, y) tile
    faint=-2.0,    # the step the whole party faints
)

# ── PPO / training ───────────────────────────────────────────────────────────
TOTAL_STEPS   = 50_000_000
LEARNING_RATE = 3e-4
N_STEPS       = 2048
BATCH_SIZE    = 64
N_EPOCHS      = 4
DEVICE        = "cuda"

CHECKPOINT_DIR   = "checkpoints"
CHECKPOINT_EVERY = 50_000

# Pokemon Red is commercial Nintendo IP -- you must supply the ROM yourself, and
# train.py requires --allow-commercial to run (a deliberate, explicit choice).
COMMERCIAL_ROM          = True
ALLOW_COMMERCIAL_STREAM = False
