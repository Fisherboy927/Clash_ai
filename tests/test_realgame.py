"""Checks of the real-game adapter (clashai/realgame) on a synthetic schema and game data (no dataset,
no model file, no torch). The BuildABot check runs only where clashroyalebuildabot is installed."""

import math

import numpy as np
import pytest

from clashai.realgame.game_facts import TRAIN_TOWER_HP, GameFacts
from clashai.realgame.onnx_model import choose
from clashai.realgame.screen_obs import (
    PLAY_DELAY_MS, ScreenFrame, ScreenObsBuilder, SeenTower, SeenUnit, clock_fields,
)
from synthetic_schema import ENTITY_FIELDS, TILES, synthetic_metadata

NAMES = ["KingTower", "PrincessTower", "Knight", "Archer", "Witch", "Skeleton", "Fireball", "Giant",
         "MovingCannon", "CannonCart", "Musketeer", "Arrows"]

GAME_DATA = {
    "multipliers": [100, 110, 121, 133, 146, 160, 176, 193, 212, 233, 256, 281, 309, 339, 372, 409],
    "cards": {
        "knight": {"cost": 3, "game_name": "Knight", "target_anywhere": False, "units": ["knight"],
                   "summons": [{"unit": "knight", "game_name": "Knight"}]},
        "archers": {"cost": 3, "game_name": "Archer", "target_anywhere": False, "units": ["archer"],
                    "summons": [{"unit": "archer", "game_name": "Archer"}]},
        "witch": {"cost": 5, "game_name": "Witch", "target_anywhere": False, "units": ["witch", "skeleton"],
                  "summons": [{"unit": "witch", "game_name": "Witch"}]},
        "skeletons": {"cost": 1, "game_name": "Skeleton", "target_anywhere": False, "units": ["skeleton"],
                      "summons": [{"unit": "skeleton", "game_name": "Skeleton"}]},
        "fireball": {"cost": 4, "game_name": "Fireball", "target_anywhere": True, "units": [], "summons": []},
        "giant": {"cost": 5, "game_name": "Giant", "target_anywhere": False, "units": ["giant"],
                  "summons": [{"unit": "giant", "game_name": "Giant"}]},
        "cannon_cart": {"cost": 5, "game_name": "CannonCart", "target_anywhere": False, "units": ["cannon_cart"],
                        "summons": [{"unit": "cannon_cart", "game_name": "MovingCannon"}]},
        "musketeer": {"cost": 4, "game_name": "Musketeer", "target_anywhere": False, "units": [], "summons": []},
    },
    "units": {
        "knight": {"game_name": "Knight", "hitpoints": 690, "flying": False, "building": False, "projectile": False,
                   "attacks_ground": True, "range": 1.2, "deploy_time": 1.0},
        "archer": {"game_name": "Archer", "hitpoints": 119, "flying": False, "building": False, "projectile": False,
                   "attacks_ground": True, "attacks_air": True, "range": 5.0, "deploy_time": 1.0},
        "witch": {"game_name": "Witch", "hitpoints": 345, "flying": False, "building": False, "projectile": False,
                  "attacks_ground": True, "attacks_air": True, "range": 5.0, "deploy_time": 1.0},
        "skeleton": {"game_name": "Skeleton", "hitpoints": 32, "flying": False, "building": False,
                     "projectile": False, "attacks_ground": True, "range": 0.5, "deploy_time": 1.0},
        "giant": {"game_name": "Giant", "hitpoints": 2000, "flying": False, "building": False, "projectile": False,
                  "attacks_ground": True, "targets_only_buildings": True, "range": 1.2, "deploy_time": 1.0},
        "cannon_cart": {"game_name": None, "hitpoints": 707, "flying": False, "building": False,
                        "projectile": False, "attacks_ground": True, "range": 5.5, "deploy_time": 1.0},
        "mystery": {"game_name": None, "hitpoints": 10, "flying": False, "building": False, "projectile": False},
    },
}
DECK = ["knight", "archers", "witch", "skeletons", "fireball", "giant", "cannon_cart", "musketeer"]
ALL_TOWERS = ("ally_king", "left_ally_princess", "right_ally_princess", "enemy_king", "left_enemy_princess",
              "right_enemy_princess")


def metadata():
    m = synthetic_metadata()
    names = list(NAMES)
    while len(names) < len(m["vocabulary"]["names"]):
        names.append(f"Filler{len(names)}")
    m["vocabulary"]["names"] = names
    return m


def make(deck=DECK):
    m = metadata()
    facts = GameFacts(m, GAME_DATA)
    return m, facts, ScreenObsBuilder(m, facts, deck)


def towers(**hp):
    out = {}
    for name in ALL_TOWERS:
        out[name] = SeenTower(hp=hp.get(name, math.inf), level=hp.get("level", 0))
    return out


def frame(now, time_left=None, elixir=5, units=(), hand=("knight", "archers", "witch", "skeletons"),
          next_card="fireball", open_tiles=None, tower_hp=None, overtime=False, opponent_cards=()):
    if time_left is None:
        time_left = 180.0 - math.floor(now)  # the battle started at now = 0
    if open_tiles is None:
        open_tiles = [[(3, 10), (4, 10)], [(5, 5)], [], [(9, 2)]]
    return ScreenFrame(now=now, time_left=time_left, overtime=overtime, elixir=elixir, hand=list(hand),
                       next_card=next_card, open_tiles=open_tiles, towers=tower_hp or towers(), units=list(units),
                       opponent_cards=list(opponent_cards))


def header(m, obs, name, k=0):
    places = [i for i, n in enumerate(m["schema"]["header_fields"]) if n == name]
    return int(obs[places[k]])


def entities(m, obs):
    s = m["schema"]
    count = header(m, obs, "entity_count")
    out = []
    for k in range(count):
        row = obs[s["header_ints"] + k * s["entity_ints"]: s["header_ints"] + (k + 1) * s["entity_ints"]]
        out.append({ENTITY_FIELDS[i]: int(row[i]) for i in range(len(ENTITY_FIELDS))})
    return out


def test_facts_map_cards_and_units_to_the_vocabulary():
    m, facts, _ = make()
    vocab = m["vocabulary"]["names"]
    assert facts.cards["archers"].row == vocab.index("Archer")
    assert facts.units["knight"].max_hp == 690 * 409 // 100
    assert facts.units["cannon_cart"].row == vocab.index("MovingCannon")  # through the card's summon name
    assert "mystery" in facts.unmapped_units
    assert facts.units["giant"].target == "buildings"
    assert sorted(facts.cards_of_unit["skeleton"]) == ["skeletons", "witch"]
    assert facts.cards["fireball"].target_anywhere
    assert "musketeer" in facts.cards  # a card with no unit facts still maps


def test_header_hand_elixir_towers_and_mask():
    m, facts, b = make()
    vocab = m["vocabulary"]["names"]
    b.observe(frame(0.0, elixir=5, tower_hp=towers(left_enemy_princess=2212.0, level=15)))
    obs, mask = b.build()
    assert obs.dtype == np.int32 and obs.shape == (m["schema"]["seat_ints"],)
    assert header(m, obs, "hand_card", 1) == vocab.index("Archer")
    assert header(m, obs, "hand_cost", 2) == 5
    assert header(m, obs, "next_card") == vocab.index("Fireball")
    assert header(m, obs, "elixir") == 50_000
    assert header(m, obs, "enemy_left_hp") == round(2212 / 4424 * TRAIN_TOWER_HP["princess"])
    assert header(m, obs, "enemy_left_max_hp") == TRAIN_TOWER_HP["princess"]
    assert header(m, obs, "own_king_hp") == TRAIN_TOWER_HP["king"]
    assert header(m, obs, "play_open_in_ticks") == 90
    assert header(m, obs, "queue", 0) == vocab.index("Fireball")
    assert mask[0] and mask.sum() == 1 + 2 + 1 + 1
    assert mask[1 + 0 * TILES + 10 * 18 + 3] and mask[1 + 3 * TILES + 2 * 18 + 9]
    assert not mask[1 + 2 * TILES: 1 + 3 * TILES].any()


def test_elixir_fraction_grows_until_the_next_whole_elixir():
    m, facts, b = make()
    b.observe(frame(0.0, time_left=170.0, elixir=4))
    b.observe(frame(1.4, time_left=169.0, elixir=4))
    obs, _ = b.build()
    assert 40_000 < header(m, obs, "elixir") < 50_000


def test_clock_follows_the_timer_and_overtime():
    assert clock_fields(0)[3] == 28_000 and clock_fields(130_000)[3] == 14_000
    assert clock_fields(250_000) == (1, 1, 50_000, 9_300, 1)
    m, facts, b = make()
    b.observe(frame(0.0, time_left=59.0))
    assert 120_000 <= b.clock_ms <= 122_000
    b.observe(frame(10.0, time_left=50.0, overtime=True))
    obs, _ = b.build()
    assert header(m, obs, "overtime") == 1 and header(m, obs, "time_ms") >= 180_000


def test_entities_towers_units_moves_and_targets():
    m, facts, b = make()
    vocab = m["vocabulary"]["names"]
    knight = SeenUnit("knight", 0, 3, 10)
    b.observe(frame(0.0, units=[knight]))
    obs, _ = b.build()
    first = [r for r in entities(m, obs) if r["kind"] == 1][0]
    assert first["state"] == 4 and first["deploy_ms"] == 1000  # just placed: deploying
    for k in range(1, 5):
        giant = SeenUnit("giant", 1, 3, 25 - k)
        b.observe(frame(k * 0.25, units=[knight, giant]))
    obs, _ = b.build()
    rows = entities(m, obs)
    kinds = [r["kind"] for r in rows]
    assert kinds.count(2) == 6 and kinds.count(1) == 2
    own_king = [r for r in rows if r["kind"] == 2 and r["side"] == 0 and r["x"] == 9000][0]
    assert own_king["y"] == 3000 and own_king["row"] == vocab.index("KingTower") and own_king["flags"] & 64
    giant_row = [r for r in rows if r["row"] == vocab.index("Giant")][0]
    assert giant_row["side"] == 1 and giant_row["x"] == 3500 and giant_row["y"] == 21500
    assert giant_row["dy"] < 0 and giant_row["dx"] == 0  # walking towards us
    assert giant_row["max_hp"] == 2000 * 409 // 100 and giant_row["level"] == 16
    assert giant_row["target"] in (1, 2)  # a building: one of our princess towers
    knight_row = [r for r in rows if r["row"] == vocab.index("Knight")][0]
    assert knight_row["target"] == giant_row["id"]
    assert knight_row["state"] == 1  # deployed, its target out of reach: moving


def test_destroyed_tower_gives_a_crown_and_leaves_the_board():
    m, facts, b = make()
    b.observe(frame(0.0, tower_hp=towers(right_enemy_princess=0.0)))
    obs, _ = b.build()
    assert header(m, obs, "crowns") == 1 and header(m, obs, "enemy_right_hp") == 0
    assert len([r for r in entities(m, obs) if r["kind"] == 2]) == 5


def test_enemy_plays_counted_once_and_spawns_left_out():
    m, facts, b = make()
    vocab = m["vocabulary"]["names"]
    witch = SeenUnit("witch", 1, 9, 24)
    archer1 = SeenUnit("archer", 1, 8, 20)
    archer2 = SeenUnit("archer", 1, 10, 20)
    b.observe(frame(0.0, units=[witch]))
    b.observe(frame(0.25, units=[witch]))
    obs, _ = b.build()
    assert header(m, obs, "enemy_play_count") == 1
    assert header(m, obs, "enemy_play_card", 0) == vocab.index("Witch")
    assert header(m, obs, "enemy_seen", 0) == vocab.index("Witch")
    assert header(m, obs, "enemy_elixir") < 2_000  # 5 elixir at the start (as ours), the witch cost 5
    skeletons = [SeenUnit("skeleton", 1, 9, 23), SeenUnit("skeleton", 1, 10, 24)]
    for k in range(3):
        b.observe(frame(3.0 + 0.25 * k, units=[witch] + skeletons))
    obs, _ = b.build()
    assert header(m, obs, "enemy_play_count") == 1  # the witch's skeletons are no play
    b.observe(frame(5.0, units=[witch, archer1, archer2]))
    b.observe(frame(5.25, units=[witch, archer1, archer2]))
    obs, _ = b.build()
    assert header(m, obs, "enemy_play_count") == 2  # two archers, one play
    assert header(m, obs, "enemy_play_card", 0) == vocab.index("Archer")
    assert header(m, obs, "enemy_play_flags", 0) == 3
    assert header(m, obs, "enemy_play_x", 0) in (8500, 10500) and header(m, obs, "enemy_play_y", 0) == 20500
    assert header(m, obs, "enemy_play_ticks", 1) > header(m, obs, "enemy_play_ticks", 0)
    assert header(m, obs, "enemy_elixir") == 0  # ~1.8 elixir regained, archers cost 3


def test_ambiguous_enemy_unit_named_by_the_cards_shown():
    m, facts, b = make()
    vocab = m["vocabulary"]["names"]
    skeleton = SeenUnit("skeleton", 1, 4, 20)
    b.observe(frame(0.0, units=[skeleton]))
    b.observe(frame(0.25, units=[skeleton]))
    obs, _ = b.build()
    assert header(m, obs, "enemy_play_card", 0) == -1 and header(m, obs, "enemy_play_flags", 0) == 2
    m, facts, b = make()
    b.observe(frame(0.0, units=[skeleton], opponent_cards=["skeletons"]))
    b.observe(frame(0.25, units=[skeleton], opponent_cards=["skeletons"]))
    obs, _ = b.build()
    assert header(m, obs, "enemy_play_card", 0) == vocab.index("Skeleton")


def test_own_play_waits_one_second_like_crforge():
    m, facts, b = make()
    vocab = m["vocabulary"]["names"]
    b.observe(frame(0.0, elixir=6))
    b.note_play(0, "knight", 3, 10)
    # The screen already shows the play: the knight left slot 0 for the fireball, 3 elixir paid.
    b.observe(frame(0.5, elixir=3, hand=("fireball", "archers", "witch", "skeletons"), next_card="giant"))
    obs, mask = b.build()
    assert header(m, obs, "hand_card", 0) == vocab.index("Knight")
    assert header(m, obs, "hand_pending", 0) == 1
    assert header(m, obs, "next_card") == vocab.index("Fireball")
    assert header(m, obs, "elixir_reserved") == 30_000
    assert 60_000 <= header(m, obs, "elixir") < 70_000
    assert header(m, obs, "pending_count") == 1 and header(m, obs, "pending_card", 0) == vocab.index("Knight")
    assert header(m, obs, "pending_x", 0) == 3500 and header(m, obs, "pending_y", 0) == 10500
    assert 0 < header(m, obs, "pending_ticks", 0) <= PLAY_DELAY_MS // 50
    assert not mask[1: 1 + TILES].any()
    b.observe(frame(1.5, elixir=3, hand=("fireball", "archers", "witch", "skeletons"), next_card="giant"))
    obs, mask = b.build()
    assert header(m, obs, "pending_count") == 0 and header(m, obs, "hand_pending", 0) == 0
    assert header(m, obs, "hand_card", 0) == vocab.index("Fireball")
    # The knight was played last, so it is last in the queue.
    queue = [header(m, obs, "queue", k) for k in range(4)]
    assert queue[0] == vocab.index("Giant") and queue[-1] == vocab.index("Knight")


def test_choose_scales_the_wait_with_time_and_keeps_closed_choices_closed():
    first = np.log(np.array([0.9, 0.1, 1e-30, 1e-30, 1e-30, 1e-30, 1e-30]))
    first[2:] = -1e9
    tiles = np.full((4, TILES), -1e9, dtype=np.float32)
    tiles[0, 100] = 0.0
    slot, tile, p_play = choose(first, tiles, 1.0, np.random.default_rng(0), sample=False)
    assert slot is None and abs(p_play - 0.1) < 1e-6
    slot, tile, p_play = choose(first, tiles, 10.0, np.random.default_rng(0), sample=False)
    assert slot == 0 and tile == 100 and abs(p_play - (1 - 0.9 ** 10)) < 1e-6
    rng = np.random.default_rng(1)
    plays = 0
    for _ in range(2000):
        slot, tile, _ = choose(first, tiles, 2.0, rng)
        if slot is not None:
            assert slot == 0 and tile == 100
            plays += 1
    assert 0.15 < plays / 2000 < 0.23  # 1 - 0.9 ** 2 = 0.19


def test_frame_from_buildabot_state():
    pytest.importorskip("clashroyalebuildabot")
    from clashroyalebuildabot.game import ScreenName, State
    from clashroyalebuildabot.game.cards import Cards
    from clashroyalebuildabot.game.timer import Timer
    from clashroyalebuildabot.game.towers import Tower, Towers
    from clashroyalebuildabot.game.units import Position, UnitDetection, Units

    from clashai.realgame.buildabot_policy import frame_from_state

    state = State(
        allies=[UnitDetection(Units.KNIGHT, Position(1.0, 3, 10))],
        enemies=[UnitDetection(Units.ARCHER, Position(1.0, 8, 20))],
        elixir=4,
        towers=Towers(left_enemy_princess=Tower(hp=2212.0, level=15)),
        timer=Timer(time_left=95.0),
        cards=[Cards.GIANT, Cards.KNIGHT, Cards.FIREBALL, Cards.WITCH, None],
        ready=[0, 1, 2],
        screen=ScreenName.IN_GAME,
    )
    f = frame_from_state(state, 12.5)
    assert f.now == 12.5 and f.time_left == 95.0 and not f.overtime and f.elixir == 4
    assert f.next_card == "giant" and f.hand == ["knight", "fireball", "witch", None]
    assert 0 < len(f.open_tiles[0]) < len(f.open_tiles[1])  # a troop goes on our side, the fireball anywhere
    assert f.open_tiles[2] == [] and f.open_tiles[3] == []  # witch costs 5; slot 3 empty
    assert f.towers["left_enemy_princess"].hp == 2212.0 and f.towers["left_enemy_princess"].level == 15
    assert math.isinf(f.towers["ally_king"].hp)
    assert f.units[0] == SeenUnit("knight", 0, 3, 10) and f.units[1] == SeenUnit("archer", 1, 8, 20)
