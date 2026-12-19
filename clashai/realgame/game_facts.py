"""Card and unit facts for rebuilding crforge observations from the screen.

Names are ClashRoyaleBuildABot's (snake case, as in its `game_data.json`, e.g. "baby_dragon").
Each card and unit is matched to the crforge vocabulary row the model was trained on through the
game's own name (`game_name`, e.g. "BabyDragon"), which crforge uses as its row name.

The screen shows no unit levels and no unit hit points, so every unit is described at the level the
training rows hold (`TRAIN_LEVEL`, ~98% of the dataset's `deck_level`) and at full health.
Hit points scale as BuildABot's game data says: the level-1 value times `multipliers[level - 1]`,
over 100, rounded down (this matches crforge's level-16 rows for 88 of 90 units checked).
"""

from __future__ import annotations

from dataclasses import dataclass

TRAIN_LEVEL = 16
# Full tower hit points at TRAIN_LEVEL in the training rows (crforge tables 17.456.261210).
TRAIN_TOWER_HP = {"king": 7728, "princess": 4858}
# Full tower hit points by tower level from 1, as BuildABot's game_data.TOWER_HITPOINTS has them
# (levels 1-15), plus crforge's level 16.
TOWER_HITPOINTS = {
    "princess": [1400, 1512, 1624, 1750, 1890, 2030, 2184, 2352, 2534, 2786, 3052, 3346, 3668, 4032,
                 4424, 4858],
    "king": [2400, 2568, 2736, 2904, 3096, 3312, 3528, 3768, 4008, 4392, 4824, 5304, 5832, 6408, 7032,
             7728],
}
TOWER_ROWS = {"king": "KingTower", "princess": "PrincessTower"}
BAR_ALWAYS = 2  # crforge's bar_rule code for a unit whose health bar is always drawn


@dataclass
class UnitFact:
    name: str
    row: int  # crforge vocabulary id
    max_hp: int
    shield: int
    air: bool
    building: bool
    projectile: bool
    target: str | None  # "buildings", "ground", "air", "all" or None
    range_units: int  # attack range in game units (1 tile = 1000)
    deploy_ms: int
    bar_rule: int


@dataclass
class CardFact:
    name: str
    row: int  # crforge vocabulary id
    cost: int
    target_anywhere: bool
    units: list[str]


def camel_case(name: str) -> str:
    parts = name.split("_")
    out = ""
    for part in parts:
        out += part[:1].upper() + part[1:]
    return out


def scale_stat(value, level: int, multipliers: list[int]) -> int:
    if value is None:
        return 0
    return int(value) * multipliers[level - 1] // 100


def unit_target(stats: dict) -> str | None:
    if stats.get("targets_only_buildings"):
        return "buildings"
    air = bool(stats.get("attacks_air"))
    ground = bool(stats.get("attacks_ground"))
    if air and ground:
        return "all"
    if ground:
        return "ground"
    if air:
        return "air"
    return None


class GameFacts:
    """The vocabulary ids and stats the observation needs, for one model's metadata.

    metadata: crforge's schema export (the ONNX file's `crforge.metadata`).
    game_data: BuildABot's game_data.json as a dict.
    """

    def __init__(self, metadata: dict, game_data: dict, level: int = TRAIN_LEVEL):
        self.level = level
        names = metadata["vocabulary"]["names"]
        self.vocab = {}
        for i in range(len(names)):
            self.vocab[names[i]] = i
        bar_rules = None
        fields = metadata.get("fields", {})
        rows = fields.get("rows", {}) if isinstance(fields, dict) else {}
        if "bar_rule" in rows:
            bar_rules = rows["bar_rule"]["values"]
        multipliers = game_data["multipliers"]

        # The game name each card summons a unit as, for units whose own entry has none.
        summon_names = {}
        for card_name in game_data["cards"]:
            card = game_data["cards"][card_name]
            for summon in card.get("summons", []):
                if summon.get("game_name") and summon["unit"] not in summon_names:
                    summon_names[summon["unit"]] = summon["game_name"]

        self.units: dict[str, UnitFact] = {}
        self.unmapped_units: list[str] = []
        for unit_name in game_data["units"]:
            stats = game_data["units"][unit_name]
            candidates = [stats.get("game_name"), summon_names.get(unit_name), camel_case(unit_name), unit_name]
            row = -1
            for candidate in candidates:
                if candidate and candidate in self.vocab:
                    row = self.vocab[candidate]
                    break
            if row < 0:
                self.unmapped_units.append(unit_name)
                continue
            bar_rule = BAR_ALWAYS
            if bar_rules is not None:
                bar_rule = int(bar_rules[row])
            deploy = stats.get("deploy_time") or 0.0
            self.units[unit_name] = UnitFact(
                name=unit_name,
                row=row,
                max_hp=scale_stat(stats.get("hitpoints"), level, multipliers),
                shield=scale_stat(stats.get("shield_hitpoints"), level, multipliers),
                air=bool(stats.get("flying")),
                building=bool(stats.get("building")),
                projectile=bool(stats.get("projectile")),
                target=unit_target(stats),
                range_units=int(round(float(stats.get("range") or 0.0) * 1000)),
                deploy_ms=int(round(float(deploy) * 1000)),
                bar_rule=bar_rule,
            )

        self.cards: dict[str, CardFact] = {}
        self.unmapped_cards: list[str] = []
        for card_name in game_data["cards"]:
            card = game_data["cards"][card_name]
            game_name = card.get("game_name")
            if not game_name or game_name not in self.vocab:
                self.unmapped_cards.append(card_name)
                continue
            self.cards[card_name] = CardFact(
                name=card_name,
                row=self.vocab[game_name],
                cost=int(card["cost"]),
                target_anywhere=bool(card.get("target_anywhere")),
                units=list(card.get("units", [])),
            )

        # The cards that put each unit on the battlefield.
        self.cards_of_unit: dict[str, list[str]] = {}
        for card_name in self.cards:
            for unit_name in self.cards[card_name].units:
                if unit_name not in self.cards_of_unit:
                    self.cards_of_unit[unit_name] = []
                self.cards_of_unit[unit_name].append(card_name)

        self.tower_rows = {}
        for kind in TOWER_ROWS:
            self.tower_rows[kind] = self.vocab.get(TOWER_ROWS[kind], -1)

    def card_row(self, card_name: str | None) -> int:
        if card_name is None or card_name not in self.cards:
            return -1
        return self.cards[card_name].row

    def card_cost(self, card_name: str | None) -> int:
        if card_name is None or card_name not in self.cards:
            return 0
        return self.cards[card_name].cost


def tower_full_hp(kind: str, level: int) -> int | None:
    """A tower's full hit points at a tower level from 1, or None if the level is unknown."""
    table = TOWER_HITPOINTS[kind]
    if 1 <= level <= len(table):
        return table[level - 1]
    return None


def load_buildabot_game_data() -> dict:
    """BuildABot's game_data.json (needs clashroyalebuildabot importable)."""
    from clashroyalebuildabot.game import game_data

    return game_data.data()
