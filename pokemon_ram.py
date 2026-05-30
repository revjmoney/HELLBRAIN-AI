"""
pokemon_ram.py
--------------
Pokémon Red (US, v1.0) RAM map + readers. Everything Game-Boy-memory-specific
lives here so the addresses are easy to verify against your ROM revision in ONE
place — pokemon_env.py never touches a raw address.

All values are read through PyBoy v2's `pyboy.memory[addr]` accessor (returns an
int 0-255). Multi-byte stats in Pokémon are stored BIG-ENDIAN.

Addresses come from the pokered disassembly / Data Crystal RAM map. If the smoke
test in pokemon_env.py prints nonsense (e.g. levels > 100, badges > 8), you're
almost certainly on a different ROM revision — adjust the constants below.
"""

# ── Single-byte / coordinate addresses ───────────────────────────────────────
BADGES        = 0xD356   # 1 byte, one bit per Gym badge (8 badges max)
PARTY_COUNT   = 0xD163   # number of Pokémon in the party (0-6)
CUR_MAP       = 0xD35E   # current map id (see MAP_NAMES)
Y_COORD       = 0xD361   # player Y tile on the current map
X_COORD       = 0xD362   # player X tile on the current map

# ── Party Pokémon structures ──────────────────────────────────────────────────
# Six 44-byte (0x2C) structs starting at 0xD16B. Offsets within a struct:
#   +0x01 current HP (2 bytes BE)   +0x21 level   +0x22 max HP (2 bytes BE)
PARTY_BASE    = 0xD16B
PARTY_STRIDE  = 0x2C
OFF_CUR_HP    = 0x01
OFF_LEVEL     = 0x21
OFF_MAX_HP    = 0x22

# ── Bit-region addresses (count set bits = "progress") ───────────────────────
# Event flags: every story event sets a bit here. Counting them is a dense,
# always-climbing progress signal (great for exploration-style reward).
EVENT_FLAGS_LO = 0xD747
EVENT_FLAGS_HI = 0xD87E   # inclusive
# Pokédex "owned" bitfield (19 bytes) — how many species you've actually caught.
DEX_OWNED_LO   = 0xD2F7
DEX_OWNED_HI   = 0xD309   # inclusive


# ── Low-level readers ─────────────────────────────────────────────────────────
def read_u8(pyboy, addr: int) -> int:
    return int(pyboy.memory[addr])


def read_u16(pyboy, addr: int) -> int:
    """Read a 2-byte BIG-ENDIAN value (Pokémon's stat convention)."""
    return (int(pyboy.memory[addr]) << 8) | int(pyboy.memory[addr + 1])


def popcount_region(pyboy, lo: int, hi: int) -> int:
    """Total number of set bits across an inclusive byte range [lo, hi]."""
    total = 0
    for addr in range(lo, hi + 1):
        total += bin(int(pyboy.memory[addr])).count("1")
    return total


# ── Semantic readers (what pokemon_env actually calls) ───────────────────────
def badge_count(pyboy) -> int:
    return bin(read_u8(pyboy, BADGES)).count("1")


def party_size(pyboy) -> int:
    return min(6, read_u8(pyboy, PARTY_COUNT))


def party_level_sum(pyboy) -> int:
    """Sum of every party member's level (1-100 each). Climbs as you train."""
    n = party_size(pyboy)
    total = 0
    for i in range(n):
        total += read_u8(pyboy, PARTY_BASE + PARTY_STRIDE * i + OFF_LEVEL)
    return total


def hp_fraction(pyboy) -> float:
    """Party-wide current/max HP as a 0.0-1.0 fraction (0.0 if wiped/none)."""
    n = party_size(pyboy)
    cur = mx = 0
    for i in range(n):
        base = PARTY_BASE + PARTY_STRIDE * i
        cur += read_u16(pyboy, base + OFF_CUR_HP)
        mx += read_u16(pyboy, base + OFF_MAX_HP)
    return (cur / mx) if mx > 0 else 0.0


def event_count(pyboy) -> int:
    return popcount_region(pyboy, EVENT_FLAGS_LO, EVENT_FLAGS_HI)


def dex_owned(pyboy) -> int:
    return popcount_region(pyboy, DEX_OWNED_LO, DEX_OWNED_HI)


def position(pyboy):
    """(map_id, x, y) — the key for the exploration 'seen tiles' set."""
    return (read_u8(pyboy, CUR_MAP),
            read_u8(pyboy, X_COORD),
            read_u8(pyboy, Y_COORD))


def map_name(pyboy) -> str:
    mid = read_u8(pyboy, CUR_MAP)
    return MAP_NAMES.get(mid, f"AREA {mid}")


# ── Map id → display name (early/mid game; falls back to "AREA <id>") ─────────
# Used only for the broadcast level banner — purely cosmetic, safe to extend.
MAP_NAMES = {
    0:  "PALLET TOWN",
    1:  "VIRIDIAN CITY",
    2:  "PEWTER CITY",
    3:  "CERULEAN CITY",
    4:  "LAVENDER TOWN",
    5:  "VERMILION CITY",
    6:  "CELADON CITY",
    7:  "FUCHSIA CITY",
    8:  "CINNABAR ISLAND",
    9:  "INDIGO PLATEAU",
    10: "SAFFRON CITY",
    12: "ROUTE 1",
    13: "ROUTE 2",
    14: "ROUTE 3",
    15: "ROUTE 4",
    16: "ROUTE 5",
    17: "ROUTE 6",
    18: "ROUTE 7",
    19: "ROUTE 8",
    20: "ROUTE 9",
    21: "ROUTE 10",
    22: "ROUTE 11",
    23: "ROUTE 12",
    24: "ROUTE 13",
    25: "ROUTE 14",
    26: "ROUTE 15",
    27: "ROUTE 16",
    28: "ROUTE 17",
    29: "ROUTE 18",
    33: "ROUTE 22",
    37: "RED'S HOUSE 1F",
    38: "RED'S HOUSE 2F",
    39: "BLUE'S HOUSE",
    40: "OAK'S LAB",
    41: "VIRIDIAN POKéMON CENTER",
    42: "VIRIDIAN MART",
    47: "VIRIDIAN FOREST",
    51: "PEWTER GYM",
    54: "MT. MOON 1F",
    59: "MT. MOON B1F",
    60: "MT. MOON B2F",
    65: "CERULEAN GYM",
    142: "ROCK TUNNEL 1F",
    166: "VERMILION GYM",
}
