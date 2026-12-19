"""How much the screen loses: the model's choices on crforge's full observation against its choices on
the observation screen_obs.py rebuilds from what the screen would show of the same moment.

Each dataset row is turned into a ScreenFrame (units on their tiles with names only, whole elixir,
tower hit points, hand, the enemy cards seen, the row's own mask), the rows of each battle seat are
fed in order to one ScreenObsBuilder, and the ONNX model scores both observations.

Usage (BuildABot's game_data.json from a clone of ClashRoyaleBuildABot):
    python -m clashai.realgame.fidelity --model model.onnx --chunk data/.../chunk-0000.npz \
        --game-data ../ClashRoyaleBuildABot/clashroyalebuildabot/data/game_data.json --rows 4000
"""

from __future__ import annotations

import argparse
import json
import math

import numpy as np

from .game_facts import GameFacts
from .onnx_model import CLOSED, OnnxPolicyModel
from .screen_obs import ScreenFrame, ScreenObsBuilder, SeenTower, SeenUnit

TOWER_NAMES = [("own_king", "ally_king"), ("own_left", "left_ally_princess"), ("own_right", "right_ally_princess"),
               ("enemy_king", "enemy_king"), ("enemy_left", "left_enemy_princess"),
               ("enemy_right", "right_enemy_princess")]


class RowReader:
    def __init__(self, metadata: dict, facts: GameFacts):
        s = metadata["schema"]
        self.s = s
        self.at = {}
        for i in range(len(s["header_fields"])):
            name = s["header_fields"][i]
            if name not in self.at:
                self.at[name] = []
            self.at[name].append(i)
        self.e = {}
        for i in range(len(s["entity_fields"])):
            self.e[s["entity_fields"][i]] = i
        self.card_of_row = {}
        for name in facts.cards:
            self.card_of_row[facts.cards[name].row] = name
        self.unit_of_row = {}
        for name in facts.units:
            self.unit_of_row[facts.units[name].row] = name

    def get(self, obs: np.ndarray, name: str, k: int = 0) -> int:
        return int(obs[self.at[name][k]])

    def frame(self, obs: np.ndarray, mask: np.ndarray) -> ScreenFrame:
        s = self.s
        t = self.get(obs, "time_ms")
        overtime = self.get(obs, "overtime") == 1
        if overtime:
            time_left = max(0.0, (300_000 - t) / 1000.0)
        else:
            time_left = max(0.0, (180_000 - t) / 1000.0)
        time_left = float(math.floor(time_left))
        elixir = (self.get(obs, "elixir") - self.get(obs, "elixir_reserved")) // 10_000
        hand = []
        for k in range(s["hand_slots"]):
            hand.append(self.card_of_row.get(self.get(obs, "hand_card", k)))
        next_card = self.card_of_row.get(self.get(obs, "next_card"))
        tiles = s["cols"] * s["rows"]
        open_tiles = []
        for slot in range(s["hand_slots"]):
            part = mask[1 + slot * tiles: 1 + (slot + 1) * tiles]
            opened = []
            for tile in np.flatnonzero(part):
                opened.append((int(tile) % s["cols"], int(tile) // s["cols"]))
            open_tiles.append(opened)
        towers = {}
        for prefix, name in TOWER_NAMES:
            hp = self.get(obs, prefix + "_hp")
            full = self.get(obs, prefix + "_max_hp")
            if hp >= full:
                towers[name] = SeenTower(hp=math.inf, level=0) if "king" in name else SeenTower(hp=float(hp))
            else:
                towers[name] = SeenTower(hp=float(hp))
        units = []
        count = self.get(obs, "entity_count")
        for k in range(count):
            start = s["header_ints"] + k * s["entity_ints"]
            row = obs[start: start + s["entity_ints"]]
            if row[self.e["kind"]] != 1:
                continue
            name = self.unit_of_row.get(int(row[self.e["row"]]))
            if name is None:
                continue
            side = int(row[self.e["side"]])
            if side not in (0, 1):
                continue
            tile_x = min(17, max(0, int(row[self.e["x"]]) // 1000))
            tile_y = min(31, max(0, int(row[self.e["y"]]) // 1000))
            units.append(SeenUnit(name, side, tile_x, tile_y))
        seen = []
        for k in range(len(self.at["enemy_seen"])):
            card = self.card_of_row.get(self.get(obs, "enemy_seen", k))
            if card is not None:
                seen.append(card)
        return ScreenFrame(now=t / 1000.0, time_left=time_left, overtime=overtime, elixir=int(elixir), hand=hand,
                           next_card=next_card, open_tiles=open_tiles, towers=towers, units=units,
                           opponent_cards=seen)


def play_probability(first: np.ndarray) -> float:
    return 1.0 - math.exp(float(first[0]))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--chunk", required=True)
    ap.add_argument("--game-data", required=True)
    ap.add_argument("--rows", type=int, default=4000)
    args = ap.parse_args()

    model = OnnxPolicyModel(args.model, threads=4)
    with open(args.game_data) as f:
        game_data = json.load(f)
    facts = GameFacts(model.metadata, game_data)
    reader = RowReader(model.metadata, facts)
    z = np.load(args.chunk)
    observations = z["observations"]
    masks = z["masks"].astype(bool)
    actions = z["actions"]
    battles = z["battle"]
    seats = z["seats"]
    n = min(args.rows, len(observations))
    tiles = model.cols * model.rows

    builders = {}
    p_full = []
    p_screen = []
    label_nll_full = []
    label_nll_screen = []
    slot_agree = 0
    tile_agree = 0
    plays = 0
    for i in range(n):
        key = (int(battles[i]), int(seats[i]))
        if key not in builders:
            deck = []
            for k in range(len(reader.at["deck"])):
                deck.append(reader.card_of_row.get(reader.get(observations[i], "deck", k)))
            builders[key] = ScreenObsBuilder(model.metadata, facts, deck)
        builder = builders[key]
        builder.observe(reader.frame(observations[i], masks[i]))
        rebuilt, rebuilt_mask = builder.build()
        first_full, tiles_full = model.logps(observations[i], masks[i])
        first_screen, tiles_screen = model.logps(rebuilt, rebuilt_mask)
        p_full.append(play_probability(first_full))
        p_screen.append(play_probability(first_screen))
        action = int(actions[i])
        if 0 < action < 1 + model.hand_slots * tiles:
            slot = (action - 1) // tiles
            tile = (action - 1) % tiles
            opened = first_full[1 + slot] > CLOSED and first_screen[1 + slot] > CLOSED
            opened = opened and tiles_full[slot, tile] > CLOSED and tiles_screen[slot, tile] > CLOSED
            if opened:
                plays += 1
                label_nll_full.append(-(float(first_full[1 + slot]) + float(tiles_full[slot, tile])))
                label_nll_screen.append(-(float(first_screen[1 + slot]) + float(tiles_screen[slot, tile])))
                if int(np.argmax(first_full[1:1 + model.hand_slots])) == int(np.argmax(first_screen[1:1 + model.hand_slots])):
                    slot_agree += 1
                if int(np.argmax(tiles_full[slot])) == int(np.argmax(tiles_screen[slot])):
                    tile_agree += 1
    p_full = np.array(p_full)
    p_screen = np.array(p_screen)
    report = {
        "rows": n,
        "battle_seats": len(builders),
        "p_play_mean_full": float(p_full.mean()),
        "p_play_mean_screen": float(p_screen.mean()),
        "p_play_corr": float(np.corrcoef(p_full, p_screen)[0, 1]),
        "plays": plays,
        "label_nll_full": float(np.mean(label_nll_full)) if plays else None,
        "label_nll_screen": float(np.mean(label_nll_screen)) if plays else None,
        "slot_argmax_agree": slot_agree / max(plays, 1),
        "tile_argmax_agree": tile_agree / max(plays, 1),
    }
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
