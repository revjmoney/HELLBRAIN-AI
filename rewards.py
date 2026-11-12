"""Auditable combat, traversal and resource rewards."""
from dataclasses import dataclass
import math
import config


@dataclass(frozen=True)
class Snapshot:
    health: float = 100.0
    armor: float = 0.0
    ammo: tuple = (0.0,) * 10
    weapons: tuple = (0.0,) * 10
    selected_ammo: float = 0.0
    selected_weapon: int = 0
    kills: int = 0
    items: int = 0
    damage: float = 0.0
    x: float = 0.0
    y: float = 0.0


class RewardTracker:
    def __init__(self, scenario):
        self.scenario = scenario

    @staticmethod
    def cell(state):
        return (math.floor(state.x / config.EXPLORATION_CELL_SIZE),
                math.floor(state.y / config.EXPLORATION_CELL_SIZE))

    def reset(self, state):
        self.previous = state
        self.visited = {self.cell(state)}
        self.pickup_cells = set()
        self.exploration_paid = self.pickup_paid = 0.0
        self.pickups = 0
        self.total = {}

    def transition(self, state, native=0.0, success=False, dead=False):
        prev = self.previous
        parts = {
            "kill": config.KILL_REWARD * max(0, state.kills - prev.kills),
            "damage_dealt": config.DAMAGE_DEALT_REWARD * min(100, max(0, state.damage - prev.damage)),
            "damage_taken": -config.DAMAGE_TAKEN_COST * max(0, prev.health - state.health),
            "ammo_spent": -config.AMMO_SPENT_COST * sum(max(0, a-b) for a, b in zip(prev.ammo, state.ammo)),
            "time": -config.STEP_COST,
            "completion": config.COMPLETION_REWARD if success else 0.0,
            "death": -config.DEATH_COST if dead else 0.0,
            "exploration": 0.0,
            "pickup": 0.0,
            "task": native * config.NATIVE_REWARD_WEIGHTS.get(self.scenario, 0.0),
        }
        cell = self.cell(state)
        # Defense and aiming must not encourage running away.
        if self.scenario not in ("basic", "defend_the_center") and not dead:
            if cell not in self.visited:
                self.visited.add(cell)
                amount = min(config.NEW_CELL_REWARD,
                             max(0.0, config.EXPLORATION_BUDGET - self.exploration_paid))
                parts["exploration"] = amount
                self.exploration_paid += amount
        # Inventory pools, not selected ammo: switching guns is not a pickup.
        health_gain = max(0, state.health - prev.health)
        armor_gain = max(0, state.armor - prev.armor)
        ammo_gain = sum(max(0, b-a) for a, b in zip(prev.ammo, state.ammo))
        weapon_gain = sum(a <= 0 < b for a, b in zip(prev.weapons, state.weapons))
        candidates = {
            "health": min(health_gain, 50) * config.HEALTH_PICKUP_REWARD *
                      (0.25 + 0.75 * max(0, 1-prev.health / 100)),
            "armor": min(armor_gain, 100) * config.ARMOR_PICKUP_REWARD *
                     (0.25 + 0.75 * max(0, 1-prev.armor / 100)),
            "ammo": min(ammo_gain, 50) * config.AMMO_PICKUP_REWARD *
                    (0.25 + 0.75 * max(0, 1-prev.selected_ammo / 30)),
            "weapon": weapon_gain * config.WEAPON_PICKUP_REWARD,
        }
        # Counted bonuses/powerups, without double-paying other pickups.
        if state.items > prev.items and not any(candidates.values()):
            candidates["powerup"] = config.POWERUP_PICKUP_REWARD
        if not dead:
            for kind, amount in candidates.items():
                key = (cell, kind)
                if amount > 0 and key not in self.pickup_cells:
                    self.pickup_cells.add(key)
                    paid = min(amount, max(0.0, config.PICKUP_BUDGET - self.pickup_paid))
                    parts["pickup"] += paid
                    self.pickup_paid += paid
                    self.pickups += 1
        self.previous = state
        for name, value in parts.items():
            self.total[name] = self.total.get(name, 0.0) + value
        return sum(parts.values()), parts
