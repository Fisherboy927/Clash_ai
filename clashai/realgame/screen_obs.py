"""Rebuilds crforge's v4 seat observation and action mask from what ClashRoyaleBuildABot reads off the
screen, so a policy trained in crforge can choose plays in the real game.

The screen gives much less than crforge's observation (see docs/real_game.md):

- Units: name, side and the 18 x 32 tile their feet are on. No hit points, levels, targets, attack
  timers or buffs, and no projectiles or spells. Each unit is written at full health and at the
  training level; its move (`dx`, `dy`) comes from tracking it across frames; its target is the
  nearest enemy it can attack, its state "attacking" once that target is in range.
- Towers: hit points from the health bars. They are written as the same fraction of the training
  towers' full hit points, since the model only saw level 16 towers.
- Elixir: whole elixir only; the fraction is estimated from the time since it last went up. The
  enemy's elixir is counted as crforge counts it, from the plays seen (spells are never seen).
- Enemy plays: a new enemy unit that no earlier unit spawned is a play, at the tile it was first
  seen on. Its card is named when only one card (or only one card the enemy has shown) makes it.
- Own plays: for the second after a play (crforge runs a play 20 ticks after it is given) the hand,
  elixir and pending rows show the play waiting, as crforge does.

All points are in the seat's frame, which is the screen's: x grows to the right, y from our own
back line (tile y 0) to the enemy's (31). A tile is 1000 game units; a unit stands at its tile's
centre. The battle clock comes from the timer, kept running between readings.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .game_facts import TOWER_HITPOINTS, TRAIN_LEVEL, TRAIN_TOWER_HP, GameFacts, tower_full_hp

TICK_MS = 50
DECISION_TICKS = 5
DECISION_MS = DECISION_TICKS * TICK_MS
PLAY_DELAY_TICKS = 20
PLAY_DELAY_MS = PLAY_DELAY_TICKS * TICK_MS
PLAY_OPEN_TICKS = 90  # the start cooldown crforge shows at time 0
REGULATION_MS = 180_000
OVERTIME_MS = 120_000
TILE = 1000
MAX_ELIXIR = 100_000  # ten-thousandths

KIND_CHARACTER = 1
KIND_TOWER = 2
STATE_STANDING = 0
STATE_MOVING = 1
STATE_ATTACKING = 2
STATE_DEPLOYING = 4
FLAG_ALIVE = 1
FLAG_AIR = 16
FLAG_BUILDING = 32
FLAG_KING = 64
FLAG_AWAKE = 256
PLAY_KIND_TROOP = 1
PLAY_CARD_SHOWN = 1
PLAY_POINT_SHOWN = 2

# (header prefix, BuildABot tower name, kind, side, x, y, range in game units)
TOWERS = [
    ("own_king", "ally_king", "king", 0, 9000, 3000, 7000),
    ("own_left", "left_ally_princess", "princess", 0, 3500, 6500, 7500),
    ("own_right", "right_ally_princess", "princess", 0, 14500, 6500, 7500),
    ("enemy_king", "enemy_king", "king", 1, 9000, 29000, 7000),
    ("enemy_left", "left_enemy_princess", "princess", 1, 3500, 25500, 7500),
    ("enemy_right", "right_enemy_princess", "princess", 1, 14500, 25500, 7500),
]

MATCH_UNITS = 2500  # a unit moves at most this far between two frames it is seen in
LOST_MS = 800  # a track not seen for this long is gone
SHOW_MS = 400  # a track not seen for this long is no longer written
VELOCITY_MS = 1000  # moves are measured over this window
PLAY_MIN_HITS = 2  # frames a new enemy unit must be seen in before it counts as a play
GROUP_MS = 1500  # units of one card that show within this time ...
GROUP_UNITS = 4000  # ... and distance are one play
SPAWN_UNITS = 3500  # a unit this close to an older unit whose card makes it was spawned by it
GONE_MS = 1500  # dead units can still have spawned units (death spawns) for this long


@dataclass
class SeenUnit:
    name: str  # BuildABot unit name, e.g. "knight"
    side: int  # 0 ours, 1 the enemy's
    tile_x: int  # 0..17 from the left
    tile_y: int  # 0..31 from our back line


@dataclass
class SeenTower:
    hp: float = math.inf  # inf until read (standing), 0 once destroyed
    level: int = 0  # 0 while unknown


@dataclass
class ScreenFrame:
    now: float  # seconds, monotonic
    time_left: float  # seconds on the battle clock (overtime: overtime left); inf until read
    overtime: bool
    elixir: int  # whole elixir, 0..10
    hand: list  # the 4 hand slots, left to right: BuildABot card names, None for empty/unknown
    next_card: str | None
    open_tiles: list  # per hand slot: the (tile_x, tile_y) its card can be played on now; [] if none
    towers: dict  # BuildABot tower name -> SeenTower
    units: list  # SeenUnit
    opponent_cards: list = field(default_factory=list)  # BuildABot card names


@dataclass
class Track:
    id: int
    name: str
    side: int
    x: int
    y: int
    first_x: int
    first_y: int
    born_ms: float
    last_ms: float
    hits: int = 1
    history: list = field(default_factory=list)  # (t_ms, x, y)
    checked: bool = False  # looked at as a possible enemy play


@dataclass
class EnemyPlay:
    t_ms: float
    x: int
    y: int
    card: str | None
    candidates: list


def clock_fields(t_ms: float) -> tuple[int, int, int, int, int]:
    """(section, section_type, section_left_ms, full_bar_ms, overtime) at battle time t_ms, as the
    training rows have them."""
    t = int(t_ms)
    if t < 120_000:
        return 0, 0, REGULATION_MS - t, 28_000, 0
    if t < REGULATION_MS:
        return 0, 0, REGULATION_MS - t, 14_000, 0
    if t < 240_000:
        return 1, 1, REGULATION_MS + OVERTIME_MS - t, 14_000, 1
    return 1, 1, max(0, REGULATION_MS + OVERTIME_MS - t), 9_300, 1


def tile_centre(tile: int) -> int:
    return tile * TILE + TILE // 2


def distance(ax: float, ay: float, bx: float, by: float) -> float:
    return math.hypot(ax - bx, ay - by)


class ScreenObsBuilder:
    """Call `observe(frame)` on every frame of a battle, `build()` when the policy decides, and
    `note_play(...)` when it plays. `reset()` between battles."""

    def __init__(self, metadata: dict, facts: GameFacts, deck: list, level: int = TRAIN_LEVEL):
        s = metadata["schema"]
        self.facts = facts
        self.deck = list(deck)
        self.level = level
        self.seat_ints = s["seat_ints"]
        self.header_ints = s["header_ints"]
        self.entity_ints = s["entity_ints"]
        self.max_entities = s["max_entities"]
        self.actions = s["actions"]
        self.hand_slots = s["hand_slots"]
        self.cols = s["cols"]
        self.rows = s["rows"]
        self.tiles = self.cols * self.rows
        self.header_at = {}
        names = s["header_fields"]
        for i in range(len(names)):
            if names[i] not in self.header_at:
                self.header_at[names[i]] = []
            self.header_at[names[i]].append(i)
        self.entity_at = {}
        names = s["entity_fields"]
        for i in range(len(names)):
            self.entity_at[names[i]] = i
        self.reset()

    # ---------------------------------------------------------------- state across frames

    def reset(self) -> None:
        self.frame = None
        self.clock_ms = None
        self.clock_now = None
        self.tracks = []
        self.gone = []  # (track, gone_ms)
        self.next_id = len(TOWERS)
        self.enemy_plays = []
        self.enemy_play_count = 0
        self.enemy_seen = []
        self.enemy_elixir = None
        self.last_elixir = None
        self.elixir_up_ms = 0.0
        self.own_played_ms = {}
        self.pending = None
        self.tower_full = {}

    def observe(self, frame: ScreenFrame) -> None:
        last_t = self.clock_ms
        t = self.update_clock(frame)
        ms_per_elixir = clock_fields(t)[3] / 10.0
        if self.last_elixir is None or frame.elixir > self.last_elixir:
            self.elixir_up_ms = t
        self.last_elixir = frame.elixir
        if self.enemy_elixir is None:
            self.enemy_elixir = float(self.own_elixir(frame, t))
        elif last_t is not None:
            self.enemy_elixir = min(float(MAX_ELIXIR), self.enemy_elixir + (t - last_t) / ms_per_elixir * 10_000)
        self.update_towers(frame)
        self.update_tracks(frame, t)
        self.update_enemy_plays(frame, t)
        self.frame = frame

    def note_play(self, slot: int, card: str, tile_x: int, tile_y: int) -> None:
        """The policy just played `card` from hand slot `slot` on (tile_x, tile_y)."""
        t = self.clock_ms or 0.0
        next_card = None
        if self.frame is not None:
            next_card = self.frame.next_card
        self.pending = {"slot": slot, "card": card, "x": tile_centre(tile_x), "y": tile_centre(tile_y),
                        "run_ms": t + PLAY_DELAY_MS, "next_card": next_card}
        self.own_played_ms[card] = t

    def update_clock(self, frame: ScreenFrame) -> float:
        estimate = None
        if self.clock_ms is not None:
            estimate = self.clock_ms + (frame.now - self.clock_now) * 1000.0
        low = None
        high = None
        if math.isfinite(frame.time_left):
            left_ms = frame.time_left * 1000.0
            if frame.overtime:
                read = REGULATION_MS + OVERTIME_MS - left_ms
            else:
                read = REGULATION_MS - left_ms
            # The timer shows whole seconds; allow a second either way.
            low = read - 1000.0
            high = read + 1000.0
        if estimate is None:
            t = 0.0
            if low is not None:
                t = max(0.0, low + 1000.0)
        else:
            t = estimate
            if low is not None:
                t = min(max(t, low), high)
        if frame.overtime and t < REGULATION_MS:
            t = float(REGULATION_MS)
        t = max(0.0, t)
        self.clock_ms = t
        self.clock_now = frame.now
        return t

    def own_elixir(self, frame: ScreenFrame, t: float) -> int:
        """Elixir in ten-thousandths: the whole elixir read, plus the fraction since it last rose."""
        whole = max(0, min(10, int(frame.elixir)))
        if whole >= 10:
            return MAX_ELIXIR
        ms_per_elixir = clock_fields(t)[3] / 10.0
        fraction = int((t - self.elixir_up_ms) / ms_per_elixir * 10_000)
        fraction = max(0, min(9_500, fraction))
        return whole * 10_000 + fraction

    def update_towers(self, frame: ScreenFrame) -> None:
        for prefix, name, kind, side, x, y, reach in TOWERS:
            tower = frame.towers.get(name)
            if tower is None or not math.isfinite(tower.hp) or tower.hp <= 0:
                continue
            full = tower_full_hp(kind, tower.level) if tower.level > 0 else None
            if full is None:
                # A princess tower's first reading is its full hit points; a king's level is its side's.
                full = self.tower_full.get(name)
                if full is None and kind == "king":
                    full = self.side_king_full(frame, side)
                if full is None:
                    full = tower.hp
            self.tower_full[name] = max(float(full), float(tower.hp))

    def side_king_full(self, frame: ScreenFrame, side: int):
        for prefix, name, kind, tower_side, x, y, reach in TOWERS:
            if kind != "princess" or tower_side != side or name not in self.tower_full:
                continue
            table = TOWER_HITPOINTS["princess"]
            full = int(self.tower_full[name])
            if full in table:
                return tower_full_hp("king", table.index(full) + 1)
        return None

    def tower_fraction(self, frame: ScreenFrame, name: str) -> float:
        tower = frame.towers.get(name)
        if tower is None or not math.isfinite(tower.hp):
            return 1.0
        if tower.hp <= 0:
            return 0.0
        full = self.tower_full.get(name, tower.hp)
        return max(0.0, min(1.0, float(tower.hp) / max(float(full), 1.0)))

    def update_tracks(self, frame: ScreenFrame, t: float) -> None:
        detections = []
        for unit in frame.units:
            fact = self.facts.units.get(unit.name)
            if fact is None or fact.projectile:
                continue
            detections.append(unit)
        pairs = []
        for i in range(len(self.tracks)):
            track = self.tracks[i]
            for j in range(len(detections)):
                unit = detections[j]
                if unit.name != track.name or unit.side != track.side:
                    continue
                d = distance(track.x, track.y, tile_centre(unit.tile_x), tile_centre(unit.tile_y))
                if d <= MATCH_UNITS:
                    pairs.append((d, i, j))
        pairs.sort()
        track_used = set()
        unit_used = set()
        for d, i, j in pairs:
            if i in track_used or j in unit_used:
                continue
            track_used.add(i)
            unit_used.add(j)
            track = self.tracks[i]
            unit = detections[j]
            track.x = tile_centre(unit.tile_x)
            track.y = tile_centre(unit.tile_y)
            track.last_ms = t
            track.hits += 1
            track.history.append((t, track.x, track.y))
            kept = []
            for entry in track.history:
                if t - entry[0] <= VELOCITY_MS:
                    kept.append(entry)
            track.history = kept
        for j in range(len(detections)):
            if j in unit_used:
                continue
            unit = detections[j]
            x = tile_centre(unit.tile_x)
            y = tile_centre(unit.tile_y)
            track = Track(id=self.next_id, name=unit.name, side=unit.side, x=x, y=y, first_x=x, first_y=y,
                          born_ms=t, last_ms=t, history=[(t, x, y)])
            self.next_id += 1
            self.tracks.append(track)
        alive = []
        for track in self.tracks:
            if t - track.last_ms <= LOST_MS:
                alive.append(track)
            else:
                self.gone.append((track, t))
        self.tracks = alive
        recent = []
        for track, gone_ms in self.gone:
            if t - gone_ms <= GONE_MS:
                recent.append((track, gone_ms))
        self.gone = recent

    # ---------------------------------------------------------------- enemy plays

    def update_enemy_plays(self, frame: ScreenFrame, t: float) -> None:
        for track in self.tracks:
            if track.side != 1 or track.checked or track.hits < PLAY_MIN_HITS:
                continue
            track.checked = True
            self.enemy_unit_seen(track, frame)

    def enemy_unit_seen(self, track: Track, frame: ScreenFrame) -> None:
        candidates = self.facts.cards_of_unit.get(track.name, [])
        if not candidates:
            return  # only ever spawned by another unit
        # Part of a play just seen (the rest of a Skeleton Army, the second Archer)?
        for k in range(len(self.enemy_plays) - 1, -1, -1):
            play = self.enemy_plays[k]
            if track.born_ms - play.t_ms > GROUP_MS:
                break
            if distance(play.x, play.y, track.first_x, track.first_y) > GROUP_UNITS:
                continue
            shared = []
            for card in play.candidates:
                if card in candidates:
                    shared.append(card)
            if shared:
                if play.card is None:
                    play.candidates = shared
                    play.card = self.resolve_card(shared, frame)
                    if play.card is not None:
                        self.enemy_card_seen(play.card)
                return
        # Spawned by an older enemy unit, living or just dead (a Witch's skeletons, a Golem's golemites)?
        spawners = []
        for other in self.tracks:
            spawners.append(other)
        for other, gone_ms in self.gone:
            spawners.append(other)
        for other in spawners:
            if other is track or other.side != 1 or other.born_ms >= track.born_ms:
                continue
            if distance(other.x, other.y, track.first_x, track.first_y) > SPAWN_UNITS:
                continue
            for card in self.facts.cards_of_unit.get(other.name, []):
                if track.name in self.facts.cards[card].units and other.name != track.name:
                    return
        card = self.resolve_card(candidates, frame)
        play = EnemyPlay(t_ms=track.born_ms, x=track.first_x, y=track.first_y, card=card,
                         candidates=list(candidates))
        self.enemy_plays.append(play)
        self.enemy_play_count += 1
        cost = 0
        if card is not None:
            cost = self.facts.card_cost(card)
            self.enemy_card_seen(card)
        else:
            costs = []
            for name in candidates:
                costs.append(self.facts.card_cost(name))
            cost = min(costs)
        self.enemy_elixir = max(0.0, self.enemy_elixir - cost * 10_000)

    def resolve_card(self, candidates: list, frame: ScreenFrame):
        if len(candidates) == 1:
            return candidates[0]
        known = []
        for card in candidates:
            if card in self.enemy_seen or card in frame.opponent_cards:
                known.append(card)
        if len(known) == 1:
            return known[0]
        return None

    def enemy_card_seen(self, card: str) -> None:
        if card not in self.enemy_seen:
            self.enemy_seen.append(card)

    # ---------------------------------------------------------------- the observation

    def put(self, header: np.ndarray, name: str, value, k: int = 0) -> None:
        places = self.header_at.get(name)
        if places is None or k >= len(places):
            return
        header[places[k]] = int(value)

    def build(self) -> tuple[np.ndarray, np.ndarray]:
        """(observation int32 [seat_ints], mask bool [actions]) for the last frame observed."""
        frame = self.frame
        if frame is None:
            raise RuntimeError("observe a frame before build")
        t = self.clock_ms
        obs = np.zeros(self.seat_ints, dtype=np.int32)
        header = obs[: self.header_ints]
        facts = self.facts
        tick = int(t) // TICK_MS
        section, section_type, section_left, full_bar, overtime = clock_fields(t)

        pending = None
        if self.pending is not None and t < self.pending["run_ms"]:
            pending = self.pending
        hand = list(frame.hand)
        while len(hand) < self.hand_slots:
            hand.append(None)
        next_card = frame.next_card
        elixir = self.own_elixir(frame, t)
        reserved = 0
        if pending is not None:
            # crforge keeps the card in hand, its play waiting and its elixir held back for 20 ticks.
            hand[pending["slot"]] = pending["card"]
            if pending["next_card"] is not None:
                next_card = pending["next_card"]
            reserved = facts.card_cost(pending["card"]) * 10_000
            elixir = min(MAX_ELIXIR, elixir + reserved)

        self.put(header, "tick", tick)
        self.put(header, "episode_step", tick // DECISION_TICKS)
        self.put(header, "seat", 0)
        self.put(header, "decision_ticks", DECISION_TICKS)
        self.put(header, "play_delay_ticks", PLAY_DELAY_TICKS)
        self.put(header, "result", 0)
        self.put(header, "elixir", elixir)
        self.put(header, "elixir_reserved", reserved)
        self.put(header, "hand_refill_ms", 0)
        for k in range(self.hand_slots):
            self.put(header, "hand_card", facts.card_row(hand[k]), k)
            self.put(header, "hand_cost", facts.card_cost(hand[k]), k)
            waiting = 0
            if pending is not None and pending["slot"] == k:
                waiting = 1
            self.put(header, "hand_pending", waiting, k)
            self.put(header, "hand_form", 0, k)
        self.put(header, "next_card", facts.card_row(next_card))
        for k in range(len(self.header_at.get("deck", []))):
            card = None
            if k < len(self.deck):
                card = self.deck[k]
            self.put(header, "deck", facts.card_row(card), k)
            self.put(header, "deck_slot", 0, k)
            self.put(header, "deck_evolution", 0, k)
            self.put(header, "deck_level", self.level, k)
        seen = list(self.enemy_seen)
        for card in frame.opponent_cards:
            if card not in seen:
                seen.append(card)
        for k in range(len(self.header_at.get("enemy_seen", []))):
            card = None
            if k < len(seen):
                card = seen[k]
            self.put(header, "enemy_seen", facts.card_row(card), k)
            self.put(header, "enemy_seen_evolution", -1, k)
            self.put(header, "enemy_seen_evolution_need", 0, k)

        crowns = 0
        crowns_enemy = 0
        for prefix, name, kind, side, x, y, reach in TOWERS:
            fraction = self.tower_fraction(frame, name)
            full = TRAIN_TOWER_HP[kind]
            self.put(header, prefix + "_hp", int(round(fraction * full)))
            self.put(header, prefix + "_max_hp", full)
            if fraction <= 0.0:
                gained = 1
                if kind == "king":
                    gained = 3
                if side == 1:
                    crowns += gained
                else:
                    crowns_enemy += gained
        self.put(header, "crowns", min(crowns, 3))
        self.put(header, "crowns_enemy", min(crowns_enemy, 3))

        self.put(header, "time_ms", int(t))
        self.put(header, "section", section)
        self.put(header, "section_type", section_type)
        self.put(header, "section_left_ms", section_left)
        self.put(header, "full_bar_ms", full_bar)
        self.put(header, "overtime", overtime)
        self.put(header, "play_open_in_ticks", max(0, PLAY_OPEN_TICKS - tick))
        self.put(header, "last_refusal", 0)
        self.put(header, "last_run_refusal", 0)
        self.put(header, "illegal", 0)
        self.put(header, "last_ability_run_refusal", 0)

        rows = len(self.header_at.get("pending_card", []))
        for k in range(rows):
            self.put(header, "pending_card", -1, k)
            self.put(header, "pending_x", 0, k)
            self.put(header, "pending_y", 0, k)
            self.put(header, "pending_ticks", 0, k)
        if pending is not None:
            self.put(header, "pending_count", 1)
            self.put(header, "pending_card", facts.card_row(pending["card"]), 0)
            self.put(header, "pending_x", pending["x"], 0)
            self.put(header, "pending_y", pending["y"], 0)
            self.put(header, "pending_ticks", math.ceil((pending["run_ms"] - t) / TICK_MS), 0)
        else:
            self.put(header, "pending_count", 0)

        for k in range(len(self.header_at.get("ability_champion", []))):
            self.put(header, "ability_champion", -1, k)
            self.put(header, "ability_unit", -1, k)
            self.put(header, "ability_state", 0, k)
            self.put(header, "ability_cooldown_ms", 0, k)
            self.put(header, "ability_charges", -1, k)
            self.put(header, "ability_command_ticks", 0, k)

        self.put(header, "enemy_play_count", self.enemy_play_count)
        self.put(header, "enemy_elixir", int(self.enemy_elixir or 0))
        rows = len(self.header_at.get("enemy_play_card", []))
        for k in range(rows):
            for name in ("enemy_play_card", "enemy_play_cast"):
                self.put(header, name, -1, k)
            for name in ("enemy_play_form", "enemy_play_ticks", "enemy_play_x", "enemy_play_y",
                         "enemy_play_kind", "enemy_play_flags", "enemy_play_point_ticks"):
                self.put(header, name, 0, k)
        newest = []
        for k in range(len(self.enemy_plays) - 1, -1, -1):
            newest.append(self.enemy_plays[k])
            if len(newest) >= rows:
                break
        for k in range(len(newest)):
            play = newest[k]
            ticks = max(1, int(t - play.t_ms) // TICK_MS)
            flags = PLAY_POINT_SHOWN
            form = -1
            if play.card is not None:
                flags = flags | PLAY_CARD_SHOWN
                form = 0
            self.put(header, "enemy_play_card", facts.card_row(play.card), k)
            self.put(header, "enemy_play_cast", facts.card_row(play.card), k)
            self.put(header, "enemy_play_form", form, k)
            self.put(header, "enemy_play_ticks", ticks, k)
            self.put(header, "enemy_play_x", play.x, k)
            self.put(header, "enemy_play_y", play.y, k)
            self.put(header, "enemy_play_kind", PLAY_KIND_TROOP, k)
            self.put(header, "enemy_play_flags", flags, k)
            self.put(header, "enemy_play_point_ticks", ticks, k)

        queue = self.own_queue(hand, next_card)
        for k in range(len(self.header_at.get("queue", []))):
            card = None
            if k < len(queue):
                card = queue[k]
            self.put(header, "queue", facts.card_row(card), k)

        entities = self.entity_rows(frame, t)
        count = min(len(entities), self.max_entities)
        self.put(header, "entity_count", count)
        self.put(header, "entity_overflow", len(entities) - count)
        for k in range(count):
            start = self.header_ints + k * self.entity_ints
            obs[start: start + self.entity_ints] = entities[k]

        return obs, self.build_mask(frame, pending)

    def own_queue(self, hand: list, next_card) -> list:
        """The cards behind the hand in the order they come back: the next card, then the rest of the
        deck, cards never played first (deck order), then by when they were played."""
        rest = []
        for k in range(len(self.deck)):
            card = self.deck[k]
            if card in hand or card == next_card:
                continue
            rest.append((self.own_played_ms.get(card, -1.0), k, card))
        rest.sort()
        queue = [next_card]
        for played_ms, k, card in rest:
            queue.append(card)
        return queue

    def build_mask(self, frame: ScreenFrame, pending) -> np.ndarray:
        mask = np.zeros(self.actions, dtype=bool)
        mask[0] = True
        for slot in range(self.hand_slots):
            if pending is not None and pending["slot"] == slot:
                continue
            if slot >= len(frame.open_tiles):
                continue
            for tile_x, tile_y in frame.open_tiles[slot]:
                if 0 <= tile_x < self.cols and 0 <= tile_y < self.rows:
                    mask[1 + slot * self.tiles + tile_y * self.cols + tile_x] = True
        return mask

    # ---------------------------------------------------------------- entity rows

    def blank_row(self) -> np.ndarray:
        row = np.zeros(self.entity_ints, dtype=np.int32)
        for name in ("target", "buff_0", "buff_1", "buff_2", "ability_ticks"):
            if name in self.entity_at:
                row[self.entity_at[name]] = -1
        for name in ("speed_percent", "hit_speed_percent"):
            if name in self.entity_at:
                row[self.entity_at[name]] = 100
        return row

    def set_field(self, row: np.ndarray, name: str, value) -> None:
        if name in self.entity_at:
            row[self.entity_at[name]] = int(value)

    def visible_tracks(self, t: float) -> list:
        out = []
        for track in self.tracks:
            if t - track.last_ms <= SHOW_MS:
                out.append(track)
        out.sort(key=lambda track: track.born_ms)
        return out

    def entity_rows(self, frame: ScreenFrame, t: float) -> list:
        tracks = self.visible_tracks(t)
        towers = []  # (id, side, x, y, alive) of standing towers, for targets
        fractions = {}
        for i in range(len(TOWERS)):
            prefix, name, kind, side, x, y, reach = TOWERS[i]
            fractions[name] = self.tower_fraction(frame, name)
            if fractions[name] > 0.0:
                towers.append((i, side, x, y))

        out = []
        for i in range(len(TOWERS)):
            prefix, name, kind, side, x, y, reach = TOWERS[i]
            fraction = fractions[name]
            if fraction <= 0.0:
                continue
            full = TRAIN_TOWER_HP[kind]
            row = self.blank_row()
            self.set_field(row, "id", i)
            self.set_field(row, "kind", KIND_TOWER)
            self.set_field(row, "side", side)
            self.set_field(row, "row", self.facts.tower_rows[kind])
            self.set_field(row, "x", x)
            self.set_field(row, "y", y)
            self.set_field(row, "hp", int(round(fraction * full)))
            self.set_field(row, "max_hp", full)
            flags = FLAG_ALIVE | FLAG_BUILDING
            if kind == "king":
                flags = flags | FLAG_KING
                if self.king_awake(frame, side, fractions):
                    flags = flags | FLAG_AWAKE
            else:
                flags = flags | FLAG_AWAKE
            self.set_field(row, "flags", flags)
            self.set_field(row, "level", self.level)
            target = self.nearest_target(side, x, y, "all", tracks, [])
            state = STATE_STANDING
            if target is not None and target[3] <= reach:
                state = STATE_ATTACKING
                self.set_field(row, "target", target[0])
                self.set_field(row, "target_x", target[1])
                self.set_field(row, "target_y", target[2])
            self.set_field(row, "state", state)
            out.append(row)

        for track in tracks:
            fact = self.facts.units[track.name]
            row = self.blank_row()
            self.set_field(row, "id", track.id)
            self.set_field(row, "kind", KIND_CHARACTER)
            self.set_field(row, "side", track.side)
            self.set_field(row, "row", fact.row)
            self.set_field(row, "x", track.x)
            self.set_field(row, "y", track.y)
            if track.side == 1 and fact.bar_rule != 2:
                self.set_field(row, "hp", -1)
                self.set_field(row, "shield", -1)
            else:
                self.set_field(row, "hp", fact.max_hp)
                self.set_field(row, "shield", fact.shield)
            self.set_field(row, "max_hp", fact.max_hp)
            flags = FLAG_ALIVE
            if fact.air:
                flags = flags | FLAG_AIR
            if fact.building:
                flags = flags | FLAG_BUILDING
            self.set_field(row, "flags", flags)
            self.set_field(row, "level", self.level)
            dx, dy = self.track_move(track)
            self.set_field(row, "dx", dx)
            self.set_field(row, "dy", dy)
            target = self.nearest_target(track.side, track.x, track.y, fact.target, tracks, towers, track)
            if target is not None:
                self.set_field(row, "target", target[0])
                self.set_field(row, "target_x", target[1])
                self.set_field(row, "target_y", target[2])
            age = t - track.born_ms
            if age < fact.deploy_ms:
                state = STATE_DEPLOYING
                self.set_field(row, "deploy_ms", int(fact.deploy_ms - age))
            elif target is not None and target[3] <= fact.range_units + TILE:
                state = STATE_ATTACKING
            elif fact.building:
                state = STATE_STANDING
            else:
                state = STATE_MOVING
            self.set_field(row, "state", state)
            out.append(row)
        return out

    def king_awake(self, frame: ScreenFrame, side: int, fractions: dict) -> bool:
        for prefix, name, kind, tower_side, x, y, reach in TOWERS:
            if tower_side != side:
                continue
            if kind == "king" and fractions[name] < 1.0:
                return True
            if kind == "princess" and fractions[name] <= 0.0:
                return True
        return False

    def track_move(self, track: Track) -> tuple[int, int]:
        """The move over one decision (250 ms), from the track's moves over the last second."""
        if len(track.history) < 2:
            return 0, 0
        t0, x0, y0 = track.history[0]
        t1, x1, y1 = track.history[-1]
        if t1 - t0 < 150:
            return 0, 0
        scale = DECISION_MS / (t1 - t0)
        dx = int(round((x1 - x0) * scale))
        dy = int(round((y1 - y0) * scale))
        dx = max(-1500, min(1500, dx))
        dy = max(-1500, min(1500, dy))
        return dx, dy

    def nearest_target(self, side: int, x: int, y: int, kind, tracks: list, towers: list, me=None):
        """(id, x, y, distance) of the nearest enemy of `side` that a unit attacking `kind` can attack."""
        if kind is None:
            return None
        best = None
        for other in tracks:
            if other is me or other.side == side:
                continue
            fact = self.facts.units[other.name]
            if kind == "buildings" and not fact.building:
                continue
            if kind == "ground" and fact.air:
                continue
            if kind == "air" and not fact.air:
                continue
            d = distance(x, y, other.x, other.y)
            if best is None or d < best[3]:
                best = (other.id, other.x, other.y, d)
        if kind != "air":
            for tower_id, tower_side, tx, ty in towers:
                if tower_side == side:
                    continue
                d = distance(x, y, tx, ty)
                if best is None or d < best[3]:
                    best = (tower_id, tx, ty, d)
        return best
