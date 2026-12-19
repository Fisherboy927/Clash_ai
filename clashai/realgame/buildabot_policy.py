"""A ClashRoyaleBuildABot policy that plays with a crforge-trained ONNX model.

BuildABot (https://github.com/Pbatch/ClashRoyaleBuildABot, MIT) reads the game off an Android
device's screen and calls `policy.choose(state)` on each battle frame; the play it returns is checked
against the game's rules and tapped. This policy turns BuildABot's `State` into crforge's
observation (screen_obs.py), runs the model every 250 ms (onnx_model.py) and returns its play.

Use it from BuildABot's folder (see docs/real_game.md):

    from clashai.realgame.buildabot_policy import ClashAIPolicy
    from clashroyalebuildabot.cli import main
    main(policy=ClashAIPolicy("models/model.onnx"))

Each battle's observations, masks and choices are saved to `record_dir` as an .npz for review.
"""

from __future__ import annotations

import os
import time

import numpy as np

from .game_facts import GameFacts, load_buildabot_game_data
from .onnx_model import OnnxPolicyModel, choose
from .screen_obs import DECISION_MS, ScreenFrame, ScreenObsBuilder, SeenTower, SeenUnit

NEW_BATTLE_GAP_S = 8.0  # no battle frame for this long: the next frame starts a new battle
FLUSH_EVERY = 200  # decisions between saves of the battle's record

try:
    from loguru import logger
except ImportError:  # outside BuildABot's environment
    import logging

    logger = logging.getLogger("clashai.realgame")


def frame_from_state(state, now: float) -> ScreenFrame:
    """A ScreenFrame from BuildABot's State (clashroyalebuildabot.game.state.State)."""
    from clashroyalebuildabot.bot.plays import affordable_hand, tiles_for

    hand = []
    for k in range(1, 5):
        card = None
        if k < len(state.cards):
            card = state.cards[k]
        if card is None:
            hand.append(None)
        else:
            hand.append(card.name)
    next_card = None
    if state.cards and state.cards[0] is not None:
        next_card = state.cards[0].name
    open_tiles = [[], [], [], []]
    for index, card in affordable_hand(state):
        tiles = []
        for tile in tiles_for(card, state):
            tiles.append((int(tile[0]), int(tile[1])))
        open_tiles[index] = tiles
    towers = {}
    for name, tower in state.towers.items():
        towers[name] = SeenTower(hp=float(tower.hp), level=int(tower.level))
    units = []
    for detection in state.allies:
        units.append(SeenUnit(detection.unit.name, 0, int(detection.position.tile_x), int(detection.position.tile_y)))
    for detection in state.enemies:
        units.append(SeenUnit(detection.unit.name, 1, int(detection.position.tile_x), int(detection.position.tile_y)))
    opponent_cards = []
    for card in state.opponent_cards:
        opponent_cards.append(card.name)
    return ScreenFrame(
        now=now,
        time_left=float(state.timer.time_left),
        overtime=bool(state.timer.overtime),
        elixir=int(state.elixir),
        hand=hand,
        next_card=next_card,
        open_tiles=open_tiles,
        towers=towers,
        units=units,
        opponent_cards=opponent_cards,
    )


class ClashAIPolicy:
    """BuildABot policy: `choose(state) -> Play | None`.

    model_path: an ONNX file from crforge_export.py.
    deck: 8 BuildABot card names; default `bot.deck` from BuildABot's config, read at each battle.
    sample: draw plays from the model's probabilities (its most likely choice is nearly always the
    wait, so taking the argmax barely plays). temperature: for the tile choice.
    record_dir: where each battle's record is saved ("" to save nothing).
    """

    def __init__(self, model_path: str, deck: list | None = None, sample: bool = True,
                 temperature: float = 1.0, record_dir: str = "debug/clashai", seed: int | None = None,
                 threads: int = 1):
        self.model = OnnxPolicyModel(model_path, threads=threads)
        self.facts = GameFacts(self.model.metadata, load_buildabot_game_data())
        self.fixed_deck = None
        if deck is not None:
            self.fixed_deck = list(deck)
        self.sample = sample
        self.temperature = temperature
        self.record_dir = record_dir
        self.rng = np.random.default_rng(seed)
        self.builder = ScreenObsBuilder(self.model.metadata, self.facts, self.current_deck())
        self.last_call = None
        self.last_decision = None
        self.last_time_left = None
        self.battle_name = None
        self.record = []
        logger.info(f"ClashAI policy: model {model_path} ({self.model.name}), deck {self.builder.deck}")

    def current_deck(self) -> list:
        if self.fixed_deck is not None:
            deck = self.fixed_deck
        else:
            from clashroyalebuildabot.config import load_config

            deck = list(load_config().bot.deck)
        unknown = []
        for card in deck:
            if card not in self.facts.cards:
                unknown.append(card)
        if unknown:
            logger.warning(f"Cards the model's vocabulary lacks (shown as none): {unknown}")
        return deck

    def is_new_battle(self, state, now: float) -> bool:
        if self.last_call is None or now - self.last_call > NEW_BATTLE_GAP_S:
            return True
        time_left = float(state.timer.time_left)
        if self.last_time_left is not None and time_left != float("inf") and self.last_time_left != float("inf"):
            if time_left > self.last_time_left + 20 and not state.timer.overtime:
                return True
        return False

    def start_battle(self, now: float) -> None:
        self.save_record()
        self.builder.deck = self.current_deck()
        self.builder.reset()
        self.last_decision = None
        self.record = []
        self.battle_name = time.strftime("battle-%Y%m%d-%H%M%S")
        logger.info(f"ClashAI policy: new battle {self.battle_name}")

    def choose(self, state):
        now = time.monotonic()
        if self.is_new_battle(state, now):
            self.start_battle(now)
        self.last_call = now
        if state.timer.time_left != float("inf"):
            self.last_time_left = float(state.timer.time_left)
        frame = frame_from_state(state, now)
        self.builder.observe(frame)
        if self.last_decision is not None and (now - self.last_decision) * 1000.0 < DECISION_MS:
            return None
        periods = 1.0
        if self.last_decision is not None:
            periods = (now - self.last_decision) * 1000.0 / DECISION_MS
        self.last_decision = now
        obs, mask = self.builder.build()
        first, tiles = self.model.logps(obs, mask)
        slot, tile, p_play = choose(first, tiles, periods, self.rng, self.sample, self.temperature)
        self.remember(obs, mask, first, slot, tile, p_play, periods)
        if slot is None:
            return None
        card = frame.hand[slot]
        if card is None:
            return None
        tile_x = tile % self.model.cols
        tile_y = tile // self.model.cols
        self.builder.note_play(slot, card, tile_x, tile_y)
        logger.info(f"ClashAI policy: {card} at ({tile_x}, {tile_y}), p_play {p_play:.2f}")
        from clashroyalebuildabot.bot.plays import Play

        return Play(hand_index=slot, tile_x=tile_x, tile_y=tile_y)

    def remember(self, obs, mask, first, slot, tile, p_play, periods) -> None:
        if not self.record_dir:
            return
        chosen = -1
        if slot is not None:
            chosen = 1 + slot * self.model.cols * self.model.rows + tile
        self.record.append({
            "time_ms": float(self.builder.clock_ms or 0.0),
            "obs": obs.copy(),
            "mask": np.packbits(mask),
            "first": np.asarray(first, dtype=np.float32),
            "action": chosen,
            "p_play": float(p_play),
            "periods": float(periods),
        })
        if len(self.record) % FLUSH_EVERY == 0:
            self.save_record()

    def save_record(self) -> None:
        if not self.record_dir or not self.record or self.battle_name is None:
            return
        os.makedirs(self.record_dir, exist_ok=True)
        n = len(self.record)
        arrays = {
            "time_ms": np.zeros(n, dtype=np.float64),
            "observations": np.zeros((n, len(self.record[0]["obs"])), dtype=np.int32),
            "masks_packed": np.zeros((n, len(self.record[0]["mask"])), dtype=np.uint8),
            "first_logp": np.zeros((n, len(self.record[0]["first"])), dtype=np.float32),
            "actions": np.zeros(n, dtype=np.int64),
            "p_play": np.zeros(n, dtype=np.float32),
            "periods": np.zeros(n, dtype=np.float32),
        }
        for i in range(n):
            entry = self.record[i]
            arrays["time_ms"][i] = entry["time_ms"]
            arrays["observations"][i] = entry["obs"]
            arrays["masks_packed"][i] = entry["mask"]
            arrays["first_logp"][i] = entry["first"]
            arrays["actions"][i] = entry["action"]
            arrays["p_play"][i] = entry["p_play"]
            arrays["periods"][i] = entry["periods"]
        path = os.path.join(self.record_dir, self.battle_name + ".npz")
        np.savez_compressed(path, **arrays)
