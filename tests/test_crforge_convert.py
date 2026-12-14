"""Checks of the IL_Replay -> crforge converter that need no JVM.

The item test rebuilds the packed items of crforge's example battle `real_ladder` (a real Ladder
battle the game recorded) from its decks and plays, and needs crforge's tables of 17.456.261210
(set CRFORGE_TABLES and CRFORGE_EXAMPLES, else it is skipped).
"""

import json
import os
from pathlib import Path

import pytest

from clashai import crforge_convert as cc

TABLES = os.environ.get("CRFORGE_TABLES", str(Path.home() / ".crforge/tables/17.456.261210"))
EXAMPLES = os.environ.get("CRFORGE_EXAMPLES", "")
KEY_MAP = Path(__file__).resolve().parent.parent / "configs" / "crforge_card_keys.json"


def test_fits_and_consistent_states():
    # hand 0-3, queue 4-7: playing 0 brings 4 in, 0 goes to the back
    assert cc.fits({0, 1, 2, 3}, [4, 5, 6, 7], [0, 4, 5])
    assert not cc.fits({0, 1, 2, 3}, [4, 5, 6, 7], [0, 5])
    states = cc.consistent_states([0, 1, 2, 3, 4, 5, 6, 7])
    assert (frozenset({0, 1, 2, 3}), (4, 5, 6, 7)) in states
    for hand, queue in states:
        assert cc.fits(set(hand), list(queue), [0, 1, 2, 3, 4, 5, 6, 7])


def test_battle_point_mirrors_length():
    coordinates = {"raw_royaleapi_units": {"x": 1499, "y": 30499}}
    assert cc.battle_point(coordinates) == (1499, 1500)
    assert cc.battle_point(None) is None


@pytest.mark.skipif(not (Path(TABLES).is_dir() and EXAMPLES), reason="crforge tables/examples")
def test_items_of_real_ladder():
    db = cc.CardDb(TABLES, KEY_MAP)
    by_id = {}
    for name in db.cards:
        by_id[db.cards[name]["id"]] = db.cards[name]
    scenario = json.loads(
        (Path(EXAMPLES) / "17.456.261210/battles/real_ladder/scenario.json").read_text())
    decks = []
    for side in range(2):
        entries = scenario["battle"]["deck" + str(side)]["sp"]
        deck = cc.SideDeck.__new__(cc.SideDeck)
        deck.cards = []
        deck.levels = []
        deck.flags = []
        for entry in entries:
            card = by_id[entry["d"]]
            deck.cards.append(card)
            deck.levels.append(entry["l"] + db.relative_level[card["rarity"]] + 1)
            deck.flags.append(entry.get("el", 0))
        deck.counts = [0] * 8
        decks.append(deck)
    accounts = [scenario["battle"]["avatar0"]["accountID.lo"],
                scenario["battle"]["avatar1"]["accountID.lo"]]
    cosmetic_mask = 0x3 << 17
    for command in scenario["cmd"]:
        body = command["c"]
        side = accounts.index(body["idLo"])
        deck = decks[side]
        index = -1
        for i in range(8):
            if deck.cards[i]["id"] == body["sel"]["os"]:
                index = i
        recorded = body["sel"]["pd"] & ~cosmetic_mask  # cosmetics are not rebuilt
        assert deck.item(index) == cc.to_int32(recorded)
