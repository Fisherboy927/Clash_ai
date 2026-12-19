"""Checks of the crforge imitation policy, its data stream and its ONNX export on a synthetic schema
(no dataset, no JVM)."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from clashai import crforge_data as cd
from clashai.crforge_policy import CLOSED, build_policy, decision_parts
from clashai.crforge_train import row_losses

from synthetic_schema import (
    ABILITIES, ACTIONS, ENTITY_FIELDS, MAX_ENTITIES, SLOTS, SMALL, TILES, VOCAB, synthetic_metadata,
)


def random_rows(metadata: dict, n: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    s = metadata["schema"]
    header = s["header_fields"]
    obs = np.zeros((n, s["seat_ints"]), dtype=np.int32)
    for i in range(len(header)):
        name = header[i]
        if name in ("hand_card", "next_card", "deck", "enemy_seen", "queue", "pending_card", "enemy_play_card",
                    "ability_champion"):
            obs[:, i] = rng.integers(-1, VOCAB, n)
        elif name == "entity_count":
            obs[:, i] = rng.integers(1, MAX_ENTITIES + 1, n)
        else:
            obs[:, i] = rng.integers(0, 1000, n)
    entities = obs[:, s["header_ints"]:].reshape(n, MAX_ENTITIES, len(ENTITY_FIELDS))
    entities[:] = rng.integers(-1, 1000, entities.shape)
    entities[..., ENTITY_FIELDS.index("row")] = rng.integers(-1, VOCAB, entities.shape[:2])
    masks = (rng.random((n, ACTIONS)) < 0.3).astype(np.uint8)
    masks[:, 0] = 1
    masks[:, 1 + 2 * TILES: 1 + 3 * TILES] = 0  # slot 2 closed everywhere
    return obs, masks


def test_forward_masks_and_decision_parts():
    metadata = synthetic_metadata()
    model = build_policy(metadata, SMALL).eval()
    obs, masks = random_rows(metadata, 16)
    masks_t = torch.from_numpy(masks).bool()
    with torch.no_grad():
        logits, win = model(torch.from_numpy(obs), masks_t)
    assert logits.shape == (16, ACTIONS) and win.shape == (16,)
    assert torch.all(logits[~masks_t] == CLOSED)
    assert torch.all(torch.isfinite(logits[masks_t]))
    first, tiles = decision_parts(model, logits, masks_t)
    assert first.shape == (16, 1 + SLOTS + ABILITIES) and tiles.shape == (16, SLOTS, TILES)
    assert torch.allclose(torch.exp(first).sum(1), torch.ones(16), atol=1e-4)
    assert torch.all(first[:, 1 + 2] <= -1e8)  # the closed slot
    # first + tile reconstructs each open play's log-probability
    logp = torch.log_softmax(logits, dim=-1)
    for row in range(4):
        for slot in (0, 1, 3):
            for tile in (0, 100, 575):
                action = 1 + slot * TILES + tile
                if masks[row, action]:
                    assert abs(float(first[row, 1 + slot] + tiles[row, slot, tile] - logp[row, action])) < 1e-3
                else:
                    assert float(tiles[row, slot, tile]) <= -1e8


def test_act_and_choice_split_the_nll():
    metadata = synthetic_metadata()
    model = build_policy(metadata, SMALL)
    obs, masks = random_rows(metadata, 8)
    actions = np.zeros(8, dtype=np.int64)
    for i in range(1, 8):
        actions[i] = int(np.flatnonzero(masks[i, 1:])[0]) + 1
    batch = {"actions": torch.from_numpy(actions), "win": torch.tensor([1, 0, -1, 1, 0, 1, 0, 1], dtype=torch.float32)}
    logits, win = model(torch.from_numpy(obs), torch.from_numpy(masks).bool())
    parts = row_losses(logits, win, batch)
    nll = -torch.log_softmax(logits, dim=-1).gather(1, batch["actions"][:, None]).squeeze(1)
    assert torch.allclose(parts["act_nll"] + parts["choice_nll"], nll, atol=1e-4)
    assert float(parts["win_bce"][2].detach()) == 0.0


def write_unit(folder: Path, metadata: dict, rows: int = 40) -> Path:
    unit = folder / "part-000003-s1"
    unit.mkdir(parents=True)
    obs, masks = random_rows(metadata, rows, seed=1)
    actions = np.zeros(rows, dtype=np.int32)
    flags = np.zeros(rows, dtype=np.int32)
    for i in range(rows):
        if i % 2 == 1:
            actions[i] = int(np.flatnonzero(masks[i, 1:])[0]) + 1
    flags[3] = 1  # label masked: dropped
    flags[5] = 4  # inexpressible: dropped
    masks[6, 1:] = 0  # only the wait open: dropped
    masks[7, actions[7]] = 0  # label closed: dropped
    battle = np.array([0] * (rows // 2) + [1] * (rows - rows // 2), dtype=np.int32)
    seats = np.tile(np.array([0, 1], dtype=np.int32), rows // 2)
    np.savez_compressed(unit / "chunk-0000.npz", observations=obs, masks=masks, actions=actions,
                        ticks=np.arange(rows, dtype=np.int32), seats=seats, flags=flags, battle=battle)
    with open(unit / "battles.jsonl", "w") as f:
        f.write(json.dumps({"battle": 0, "chunk": "chunk-0000.npz", "result": "victory", "team_side": 1,
                            "rows_kept": rows // 2}) + "\n")
        f.write(json.dumps({"battle": 1, "chunk": "chunk-0000.npz", "result": "draw", "team_side": 0,
                            "rows_kept": rows - rows // 2}) + "\n")
    (unit / "metadata.json").write_text(json.dumps(metadata))
    (unit / "summary.json").write_text(json.dumps({"wait_keep_every": 10, "totals": {"rows_kept": rows}}))
    return unit


def test_chunk_filter_weights_and_wins(tmp_path):
    metadata = synthetic_metadata()
    unit = write_unit(tmp_path, metadata)
    assert cd.list_units(tmp_path) == [unit]
    assert cd.estimate_rows([unit]) == 40
    wins = cd.battle_wins(unit)
    assert wins.tolist() == [[0, 1], [-1, -1]]
    rows = cd.load_chunk(unit, unit / "chunk-0000.npz", 100, wins, 10.0)
    assert len(rows["actions"]) == 36
    assert rows["observations"].shape == (36, 100)
    assert np.all(rows["weights"][rows["actions"] == 0] == 10.0)
    assert np.all(rows["weights"][rows["actions"] != 0] == 1.0)
    assert rows["win"][0] == 0.0 and rows["win"][1] == 1.0 and rows["win"][-1] == -1.0
    stream = cd.ChunkStream([(unit, unit / "chunk-0000.npz")], 100, 16, shuffle=True, seed=3)
    seen = []
    for batch in stream:
        seen.append(batch["actions"].numpy())
    assert sum(len(x) for x in seen) == 36
    assert sorted(np.concatenate(seen).tolist()) == sorted(rows["actions"].tolist())


def test_split_and_shards():
    assert cd.parse_shards("0-2,5") == [0, 1, 2, 5]
    units = [Path("part-000001-s0"), Path("part-000048-s2"), Path("part-000050-s0")]
    splits = cd.split_units(units, [48], [49, 50, 51])
    assert [u.name for u in splits["train"]] == ["part-000001-s0"]
    assert [u.name for u in splits["val"]] == ["part-000048-s2"]
    assert [u.name for u in splits["test"]] == ["part-000050-s0"]


def test_onnx_export_matches_torch(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    pytest.importorskip("onnxruntime")
    from clashai import crforge_export

    metadata = synthetic_metadata()
    unit = write_unit(tmp_path / "data", metadata)
    model = build_policy(metadata, SMALL)
    checkpoint = tmp_path / "best.pt"
    torch.save({"model": model.state_dict(), "config": {"model": SMALL}, "metadata": metadata}, checkpoint)
    out = tmp_path / "model.onnx"
    crforge_export.export(str(checkpoint), str(out), name="test")
    report = crforge_export.check(str(checkpoint), str(out), str(unit / "chunk-0000.npz"), rows=16)
    assert report["export_format"] == "1"
    assert report["first_logp_max_diff"] < 1e-3
    assert report["tile_logp_max_diff"] < 1e-3
    assert report["shapes"][0] == [16, 1 + SLOTS + ABILITIES]
    assert report["shapes"][1] == [16, SLOTS, TILES]
