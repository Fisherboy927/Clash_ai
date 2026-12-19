"""The synthetic crforge v4 schema the tests use (no dataset, no JVM, no torch)."""

HEADER_COUNTS = {
    "tick": 1, "elixir": 1, "elixir_reserved": 1, "crowns": 1, "crowns_enemy": 1, "hand_refill_ms": 1,
    "hand_card": 4, "hand_cost": 4, "hand_pending": 4, "next_card": 1, "deck": 8, "enemy_seen": 8,
    "own_king_hp": 1, "own_king_max_hp": 1, "own_left_hp": 1, "own_left_max_hp": 1, "own_right_hp": 1,
    "own_right_max_hp": 1, "enemy_king_hp": 1, "enemy_king_max_hp": 1, "enemy_left_hp": 1,
    "enemy_left_max_hp": 1, "enemy_right_hp": 1, "enemy_right_max_hp": 1, "entity_count": 1,
    "pending_count": 1, "time_ms": 1, "section": 1, "section_type": 1, "section_left_ms": 1,
    "full_bar_ms": 1, "overtime": 1, "play_open_in_ticks": 1, "deck_slot": 8, "deck_evolution": 8,
    "hand_form": 4, "ability_champion": 2, "ability_state": 2, "ability_cooldown_ms": 2,
    "ability_charges": 2, "ability_command_ticks": 2, "enemy_play_count": 1, "enemy_elixir": 1,
    "queue": 4, "deck_level": 8, "enemy_seen_evolution": 8, "enemy_seen_evolution_need": 8,
}
INTERLEAVED = {
    "pending": (4, ["pending_card", "pending_x", "pending_y", "pending_ticks"]),
    "enemy_play": (8, ["enemy_play_card", "enemy_play_cast", "enemy_play_form", "enemy_play_ticks",
                       "enemy_play_x", "enemy_play_y", "enemy_play_kind", "enemy_play_flags",
                       "enemy_play_point_ticks"]),
}
ENTITY_FIELDS = ["id", "kind", "side", "row", "x", "y", "hp", "max_hp", "shield", "state", "flags", "level",
                 "dx", "dy", "target", "target_x", "target_y", "deploy_ms", "attack_ms", "load_ms",
                 "speed_percent", "hit_speed_percent", "buff_count", "buff_0", "buff_ms_0", "buff_1",
                 "buff_ms_1", "buff_2", "buff_ms_2", "aim_x", "aim_y", "time_left_ms", "radius",
                 "ability_ticks"]
COLS, ROWS, SLOTS, ABILITIES = 18, 32, 4, 2
TILES = COLS * ROWS
ACTIONS = 1 + SLOTS * TILES + ABILITIES
MAX_ENTITIES = 20
VOCAB = 50
SMALL = {"entities": 8, "d_card": 16, "d_entity": 32, "entity_layers": 1, "entity_heads": 2,
         "width": 64, "trunk_layers": 1, "dropout": 0.0}


def synthetic_metadata() -> dict:
    header = []
    for name in HEADER_COUNTS:
        for _ in range(HEADER_COUNTS[name]):
            header.append(name)
    for group in INTERLEAVED:
        count, names = INTERLEAVED[group]
        for _ in range(count):
            for name in names:
                header.append(name)
    while len(header) % 8:
        header.append("reserved")
    schema = {
        "version": 4, "seat_ints": len(header) + MAX_ENTITIES * len(ENTITY_FIELDS), "header_ints": len(header),
        "entity_ints": len(ENTITY_FIELDS), "max_entities": MAX_ENTITIES, "actions": ACTIONS, "cols": COLS,
        "rows": ROWS, "hand_slots": SLOTS, "ability_slots": ABILITIES, "first_ability": 1 + SLOTS * TILES,
        "header_fields": header, "entity_fields": ENTITY_FIELDS,
        "scales": {"width_units": 18000, "height_units": 32000},
    }
    names = []
    for i in range(VOCAB):
        names.append(f"Card{i}")
    return {"schema": schema, "vocabulary": {"data_version": "test", "names": names, "buff_names": ["b0", "b1"]},
            "config": {"decision_ticks": 5}}
