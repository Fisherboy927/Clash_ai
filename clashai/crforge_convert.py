"""Rebuild IL_Replay battles as crforge replay documents.

IL_Replay (RoyaleAPI's view of a battle) has the decks with levels, the tower troop, and for each
play the card, the 20 Hz tick and the point in game units. crforge's replay labeller wants the game
server's replay: a random seed, account ids (whose low word seeds each deck's shuffle), a data
version and each play's packed card item. This module invents the missing parts:

- data version: every battle is read on the tables of one version (crforge's examples' version),
  so a battle played on another balance patch runs on the wrong card stats;
- seed and account ids: the seed is fixed per battle, and each side's account low word is searched
  (in `crforge_rows.py`) so that its opening deal is consistent with its order of plays;
- items: built here the way crforge's player client builds them (deck index, level, slot flags,
  evolution count and field, cost);
- header: every battle is written as a plain Ladder battle (Path of Legends plays the same rules).

Ability commands need the champion's object id from the simulated battle, so they are left out
for now (counted in the battle's report). Battles with the Mirror or a variant card (Spirit
Empress) are dropped: their items depend on the battle in ways not rebuilt here.

The result is an approximate reconstruction: the simulated board drifts from the real one.
"""

from __future__ import annotations

import itertools
import json
import re
from pathlib import Path

VARIANT_SUFFIX = re.compile(r"-(ev\d+|hero)$")
EVOLUTION_SLOT = 1
HERO_SLOT = 2
FIELD_EVOLVED = 1
FIELD_HERO = 2
PLAY_DELAY_TICKS = 20
CARD_PLAY_COMMAND = 153
ABILITY_COMMAND = 189
CARD_TABLES = ["spells_characters", "spells_buildings", "spells_other"]
# battle_type, game_mode pairs played under Ladder rules with the players' own levels
LADDER_LIKE = {("pathOfLegend", "Ranked"), ("trail", "Ladder")}

# A plain Ladder header of data version 17.456.261210, as crforge's examples write it.
CAPTURE = {
    "client_version": "17.456.261206",
    "content_version": "17.456.261210",
    "content_sha": "68fd183ca597b6745fe238f12111055900b92717",
}
LADDER_HEADER = {
    "gmt": 1,
    "plt": 1,
    "t1s": 0,
    "t2s": 0,
    "gamemode": 72000006,
    "hm": False,
    "lvlcap": 0,
    "stp": 0,
    "trail": 170000000,
    "te": -1,
    "tps": 1,
    "arena": 0,
    "cardlvlmin": 0,
    "rrb": False,
    "seb": False,
}
LOCATION = 15000000
AVATAR_ARENA = 54000001
ACCOUNT_HIGH = 1
# the battle's y of a raw RoyaleAPI y: the length mirrored
LENGTH_MIRROR = 31999


class Drop(Exception):
    """A battle this converter does not rebuild; the message is the reason."""


def to_int32(value: int) -> int:
    value = value & 0xFFFFFFFF
    if value >= 2**31:
        value -= 2**32
    return value


class CardDb:
    """Card rows of one data version's tables, looked up by RoyaleAPI card key."""

    def __init__(self, tables_dir: str | Path, key_map_path: str | Path):
        tables_dir = Path(tables_dir)
        self.key_to_name = json.loads(Path(key_map_path).read_text())
        self.version = None
        self.content_sha = None

        self.relative_level = {}
        rarities = json.loads((tables_dir / "rarities.json").read_text())
        for name in rarities["rows"]:
            self.relative_level[name] = rarities["rows"][name]["columns"]["RelativeLevel"]
        self.support_relative_level = {}
        support_rarities = json.loads((tables_dir / "support_rarities.json").read_text())
        for name in support_rarities["rows"]:
            columns = support_rarities["rows"][name]["columns"]
            self.support_relative_level[name] = columns["RelativeLevel"]

        self.evolved_rows = {}
        evolved = json.loads((tables_dir / "spells_evolved.json").read_text())
        for name in evolved["rows"]:
            columns = evolved["rows"][name]["columns"]
            self.evolved_rows[name] = {
                "cost": columns.get("ManaCost") or 0,
                "dark": columns.get("DarkElixirCost") or 0,
            }
        self.hero_rows = {}
        hero = json.loads((tables_dir / "spells_hero_form.json").read_text())
        for name in hero["rows"]:
            columns = hero["rows"][name]["columns"]
            self.hero_rows[name] = {"cost": columns.get("ManaCost") or 0}

        self.cards = {}
        for table in CARD_TABLES:
            data = json.loads((tables_dir / f"{table}.json").read_text())
            self.version = data["version"]
            self.content_sha = data["content_sha"]
            for name in data["rows"]:
                row = data["rows"][name]
                columns = row["columns"]
                card = {
                    "name": name,
                    "id": data["id"] * 1000000 + row["index"],
                    "rarity": columns.get("Rarity"),
                    "cost": columns.get("ManaCost") or 0,
                    "mirror": bool(columns.get("Mirror")),
                    "variant": bool(columns.get("CustomClassType")),
                    "not_in_use": bool(columns.get("NotInUse")),
                    "evolved": None,
                    "hero": None,
                }
                for form in columns.get("EvolvedSpells") or []:
                    if form in self.evolved_rows and card["evolved"] is None:
                        card["evolved"] = self.evolved_rows[form]
                    if form in self.hero_rows and card["hero"] is None:
                        card["hero"] = self.hero_rows[form]
                self.cards[name] = card

        self.supports = {}
        support = json.loads((tables_dir / "support_cards.json").read_text())
        for name in support["rows"]:
            row = support["rows"][name]
            self.supports[name] = {
                "name": name,
                "id": support["id"] * 1000000 + row["index"],
                "rarity": row["columns"].get("Rarity"),
            }

    def card(self, key: str) -> dict:
        base = VARIANT_SUFFIX.sub("", key)
        name = self.key_to_name.get(base)
        if name is None or name not in self.cards:
            raise Drop("unknown_card:" + base)
        card = self.cards[name]
        if card["not_in_use"]:
            raise Drop("card_not_in_use:" + base)
        return card

    def tower(self, key: str) -> dict:
        name = self.key_to_name.get(key)
        if name is None or name not in self.supports:
            raise Drop("unknown_tower:" + key)
        return self.supports[name]


def slot_flags(card_key: str) -> int:
    if card_key.endswith("-hero"):
        return HERO_SLOT
    if re.search(r"-ev\d+$", card_key):
        return EVOLUTION_SLOT
    return 0


class SideDeck:
    """One side's deck as crforge reads it, and the items its plays carry."""

    def __init__(self, db: CardDb, player: dict):
        deck = player["deck"]
        if len(deck) != 8:
            raise Drop("deck_not_8_cards")
        self.cards = []
        self.keys = []
        self.levels = []
        self.flags = []
        for entry in deck:
            card = db.card(entry["card_key"])
            if card["mirror"]:
                raise Drop("mirror")
            if card["variant"]:
                raise Drop("variant_card")
            level = int(entry["level"])
            relative = db.relative_level.get(card["rarity"])
            if relative is None:
                raise Drop("unknown_rarity")
            if level - relative - 1 < 0:
                raise Drop("level_below_rarity")
            self.cards.append(card)
            self.keys.append(VARIANT_SUFFIX.sub("", entry["card_key"]))
            self.levels.append(level)
            self.flags.append(slot_flags(entry["card_key"]))
        if len(set(self.keys)) != 8:
            raise Drop("duplicate_card")
        tower_entry = player["tower_card"]
        self.tower = db.tower(tower_entry["card_key"])
        self.tower_level = int(tower_entry["level"])
        self.tower_relative = db.support_relative_level[self.tower["rarity"]]
        self.relative = db.relative_level
        self.counts = [0] * 8

    def names(self) -> list[str]:
        out = []
        for card in self.cards:
            out.append(card["name"])
        return out

    def deck_json(self) -> dict:
        sp = []
        for i in range(8):
            card = self.cards[i]
            level_index = self.levels[i] - self.relative[card["rarity"]] - 1
            entry = {"d": card["id"], "l": level_index}
            if self.flags[i] != 0:
                entry["el"] = self.flags[i]
            sp.append(entry)
        tower = {
            "d": self.tower["id"],
            "l": self.tower_level - self.tower_relative - 1,
            "t": 0,
        }
        return {"sp": sp, "sc": [tower]}

    def item(self, index: int) -> int:
        """The packed item of a play of the card at a deck index, then the count moved.

        As crforge's MatchSide.item and ScenarioWriter build it: evolved once an evolution slot's
        count reaches the evolved row's DarkElixirCost, else the hero form for a hero slot's card;
        the cost is the cast row's; the count field is an evolution slot's count plus 1."""
        card = self.cards[index]
        flags = self.flags[index]
        evolution_slot = (flags & EVOLUTION_SLOT) != 0
        evolved = card["evolved"]
        field = 0
        cost = card["cost"]
        if evolved is not None and evolved["dark"] >= 1 and self.counts[index] >= evolved["dark"]:
            field = FIELD_EVOLVED
            cost = evolved["cost"]
        elif (flags & HERO_SLOT) != 0:
            field = FIELD_HERO
            if card["hero"] is not None:
                cost = card["hero"]["cost"]
        count_field = 0
        if evolution_slot:
            count_field = self.counts[index] + 1
        packed = field
        packed = packed | (count_field << 7)
        packed = packed | ((self.levels[index] - 1) << 10)
        packed = packed | (flags << 19)
        packed = packed | ((index + 1) << 22)
        packed = packed | (cost << 28)
        # the count moves as MatchSide.count does
        if evolution_slot:
            if field != 0:
                self.counts[index] = 0
            elif evolved is not None and self.counts[index] < evolved["dark"]:
                self.counts[index] = self.counts[index] + 1
        return to_int32(packed)


def team_side(events: list[dict]) -> int | None:
    """The game side (0 or 1) of IL_Replay's team: every event's data_i names it."""
    for event in events:
        fields = event.get("source_fields") or {}
        if fields.get("data_i") is not None:
            return int(fields["data_i"])
    return None


def battle_point(coordinates: dict) -> tuple[int, int] | None:
    """A play's point in crforge's battle frame (side 0 at low y).

    RoyaleAPI's raw units are the game's frame seen from side 1 (x kept, length mirrored), so the
    battle's point is (x, 31999 - y): this gives side 0's points on tile centres and side 1's one
    unit below them, as the game's own replays have them. (FirstLight's native units put the team
    at the bottom instead: a half turn of the battle frame when the team is side 1.)"""
    raw = coordinates.get("raw_royaleapi_units") if coordinates else None
    if raw is None or raw.get("x") is None or raw.get("y") is None:
        return None
    return int(raw["x"]), LENGTH_MIRROR - int(raw["y"])


def convert(row: dict, db: CardDb, tick_offset: int = 0) -> dict:
    """An IL_Replay replay row as a crforge replay plan, before account ids are chosen.

    Returns a dict with the replay document (account low words 0), each side's deck names and
    each side's deck-index play order, and what was left out."""
    if (row["battle_type"], row["game_mode"]) not in LADDER_LIKE:
        raise Drop("not_ladder:" + str(row["battle_type"]) + "/" + str(row["game_mode"]))
    payload = json.loads(row["payload_json"])
    battle = payload["battle"]
    events = payload["events"]

    players = {}
    for side in ("team", "opponent"):
        if len(battle[side]["players"]) != 1:
            raise Drop("not_1v1")
        players[side] = battle[side]["players"][0]

    team_index = team_side(events)
    if team_index is None:
        raise Drop("no_side_index")
    game_side = {"team": team_index, "opponent": 1 - team_index}

    decks = [None, None]
    for side in ("team", "opponent"):
        decks[game_side[side]] = SideDeck(db, players[side])

    ordered = []
    for event in events:
        ordered.append(event)
    ordered.sort(key=lambda e: (e["replay_tick_20hz"], e.get("source_index", 0)))

    commands = []
    abilities = []
    play_order = [[], []]
    left_out = {"abilities_unknown": 0, "plays_without_point": 0, "plays_before_tick_1": 0}
    last_tick = 0
    for event in ordered:
        tick = int(event["replay_tick_20hz"]) + tick_offset
        last_tick = max(last_tick, tick)
        if event["kind"] == "activate_ability":
            if tick < 1:
                left_out["abilities_unknown"] += 1
                continue
            sources = []
            for key in event.get("ability_source_candidates") or []:
                try:
                    sources.append(db.card(key)["name"])
                except Drop:
                    pass
            # placed before the play commands of later events: its position among the commands
            abilities.append({
                "tick": tick,
                "side": game_side[event["side"]],
                "sources": sources,
                "position": len(commands),
            })
            continue
        if event["kind"] != "play_card":
            left_out["abilities_unknown"] += 1
            continue
        side = game_side[event["side"]]
        deck = decks[side]
        key = VARIANT_SUFFIX.sub("", event["card_key"])
        if key not in deck.keys:
            raise Drop("played_card_not_in_deck")
        index = deck.keys.index(key)
        point = battle_point(event.get("coordinates"))
        if point is None:
            left_out["plays_without_point"] += 1
            continue
        if tick < 1:
            left_out["plays_before_tick_1"] += 1
            continue
        item = deck.item(index)
        play_order[side].append(index)
        commands.append({
            "ct": CARD_PLAY_COMMAND,
            "c": {
                "t": tick,
                "t2": tick + PLAY_DELAY_TICKS,
                "idHi": ACCOUNT_HIGH,
                "idLo": side,  # replaced by the side's account low word
                "px": point[0],
                "py": point[1],
                "sid": -1,
                "sel": {"os": deck.cards[index]["id"], "pd": item},
            },
        })
    if len(commands) == 0:
        raise Drop("no_plays")

    duration = payload.get("replay", {}).get("duration", {}).get("timeline_seconds")
    end_tick = last_tick + PLAY_DELAY_TICKS + 20
    if duration is not None:
        end_tick = max(end_tick, int(float(duration) * 20) + 20)

    header = dict(LADDER_HEADER)
    header["deck0"] = decks[0].deck_json()
    header["avatar0"] = {"accountID.hi": ACCOUNT_HIGH, "accountID.lo": 0, "npc": False,
                         "name": "Side 0", "arena": AVATAR_ARENA}
    header["deck1"] = decks[1].deck_json()
    header["avatar1"] = {"accountID.hi": ACCOUNT_HIGH, "accountID.lo": 0, "npc": False,
                         "name": "Side 1", "arena": AVATAR_ARENA}
    header["location"] = LOCATION
    header["hbd"] = []
    for side in range(2):
        header["hbd"].append({"kt": decks[side].tower_level, "em": {"oe": [], "de": []}})

    seed = to_int32(int(row["replay_tag"][:8], 16))
    document = {
        "battle": header,
        "endTick": end_tick,
        "cmd": commands,
        "evt": [],
        "srq": [],
        "srs": [],
        "rndSeed": seed,
        "time": 0,
        "capture": dict(CAPTURE),
    }
    return {
        "tag": row["replay_tag"],
        "document": document,
        "deck_names": [decks[0].names(), decks[1].names()],
        "play_order": play_order,
        "abilities": abilities,
        "team_side": game_side["team"],
        "result": row.get("result"),
        "left_out": left_out,
    }


def set_accounts(document: dict, low_words: list[int]) -> dict:
    """The document with each side's account low word set, on the avatars and the commands."""
    out = json.loads(json.dumps(document))
    out["battle"]["avatar0"]["accountID.lo"] = low_words[0]
    out["battle"]["avatar1"]["accountID.lo"] = low_words[1]
    for command in out["cmd"]:
        side = command["c"]["idLo"]
        command["c"]["idLo"] = low_words[side]
    return out


def with_abilities(document: dict, abilities: list[dict], object_ids: list) -> dict:
    """The document with each ability command whose unit was found put in its place.

    An ability command names the champion's unit by its object id in the battle (cgid)."""
    out = json.loads(json.dumps(document))
    low = [out["battle"]["avatar0"]["accountID.lo"], out["battle"]["avatar1"]["accountID.lo"]]
    plays = out["cmd"]
    merged = []
    k = 0
    for i in range(len(plays) + 1):
        while k < len(abilities) and abilities[k]["position"] == i:
            if object_ids[k] is not None:
                tick = abilities[k]["tick"]
                side = abilities[k]["side"]
                merged.append({"ct": ABILITY_COMMAND, "c": {
                    "t": tick, "t2": tick + PLAY_DELAY_TICKS, "idHi": ACCOUNT_HIGH,
                    "idLo": low[side], "cgid": int(object_ids[k])}})
            k += 1
        if i < len(plays):
            merged.append(plays[i])
    out["cmd"] = merged
    return out


def consistent_states(order_of_plays: list[int]) -> set:
    """Every opening deal (hand as a set, queue in order) a side's plays fit.

    The hand holds 4 cards and the queue the other 4; a played card leaves the hand, the queue's
    head comes in, and the played card goes to the queue's back. The refill delay is ignored."""
    found = set()
    for hand in itertools.combinations(range(8), 4):
        rest = []
        for i in range(8):
            if i not in hand:
                rest.append(i)
        for queue in itertools.permutations(rest):
            if fits(set(hand), list(queue), order_of_plays):
                found.add((frozenset(hand), tuple(queue)))
    return found


def fits(hand: set, queue: list, order_of_plays: list[int]) -> bool:
    hand = set(hand)
    queue = list(queue)
    for index in order_of_plays:
        if index not in hand:
            return False
        hand.remove(index)
        queue.append(index)
        hand.add(queue.pop(0))
    return True


def deal_state(order: list[int]) -> tuple:
    """A deck shuffle's order as an opening deal: the first four in hand, the rest queued."""
    return (frozenset(order[:4]), tuple(order[4:]))
