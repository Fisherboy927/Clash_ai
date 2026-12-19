"""Checks of the PPO loop (clashai/crforge_ppo.py), the deck pool and the RL ONNX export.

The pure pieces run anywhere. The loop itself runs on crforge's synthetic environments when
CRFORGE_INSTALL names crforge's env/build/install/env and crforge's python package is importable;
otherwise that test is skipped.
"""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from clashai import crforge_decks
from clashai.crforge_policy import build_policy
from clashai.crforge_ppo import (battle_kinds, compute_gae, deal, explained_variance, load_config, sample_actions,
                                 seat_layout, tower_balance)
from clashai.crforge_rl import RLPolicy, load_rl
from test_crforge_policy import SMALL, random_rows, synthetic_metadata

ROOT = Path(__file__).resolve().parents[1]


def test_gae_matches_a_hand_computation():
    gamma = 0.9
    lam = 0.5
    rewards = torch.tensor([[0.0, 1.0], [1.0, 0.0], [0.0, 0.0]])
    values = torch.tensor([[0.5, 0.2], [0.4, 0.1], [0.3, 0.6]])
    dones = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 0.0]])
    next_value = torch.tensor([0.7, 0.8])
    advantages, returns = compute_gae(rewards, values, dones, next_value, gamma, lam)
    want = np.zeros((3, 2))
    for seat in range(2):
        last = 0.0
        for t in (2, 1, 0):
            running = 1.0 - float(dones[t, seat])
            following = float(next_value[seat]) if t == 2 else float(values[t + 1, seat])
            delta = float(rewards[t, seat]) + gamma * following * running - float(values[t, seat])
            last = delta + gamma * lam * running * last
            want[t, seat] = last
    assert np.allclose(advantages.numpy(), want, atol=1e-6)
    assert torch.allclose(returns, advantages + values)
    # nothing flows back over the end of seat 0's episode at step 1
    assert abs(float(advantages[1, 0]) - (1.0 - 0.4)) < 1e-6


def test_seat_layout_gives_each_seat_one_player():
    cfg = {"envs_self": 2, "envs_reference": 2, "envs_snapshot": 1}
    kinds = battle_kinds(cfg)
    assert kinds == ["self", "self", "reference", "reference", "snapshot"]
    layout = seat_layout(kinds)
    taken = {}
    for role in layout:
        envs, seats = layout[role]
        for k in range(len(envs)):
            key = (int(envs[k]), int(seats[k]))
            assert key not in taken, key
            taken[key] = role
    assert len(taken) == 2 * len(kinds)  # every seat of every battle is played
    assert taken[(0, 0)] == "learner" and taken[(0, 1)] == "learner"
    assert taken[(2, 0)] == "learner" and taken[(2, 1)] == "reference"
    assert taken[(3, 1)] == "learner" and taken[(3, 0)] == "reference"
    assert taken[(4, 0)] == "learner" and taken[(4, 1)] == "snapshot"
    assert len(layout["learner"][0]) == 2 * 2 + 2 + 1


def test_tower_balance_is_own_share_less_enemy_share():
    names = ["own_king", "own_left", "own_right", "enemy_king", "enemy_left", "enemy_right"]
    header = {}
    for k in range(len(names)):
        header[names[k] + "_hp"] = [2 * k]
        header[names[k] + "_max_hp"] = [2 * k + 1]
    obs = np.zeros((2, 12), dtype=np.int32)
    for k in range(6):
        obs[:, 2 * k + 1] = 1000
    obs[0, 0:12:2] = 1000  # all towers full
    obs[1, 0:6:2] = 1000  # own full
    obs[1, 6] = 500  # enemy king half, princesses down
    balance = tower_balance(header, obs)
    assert abs(balance[0]) < 1e-9
    assert abs(balance[1] - (3.0 - 0.5) / 3.0) < 1e-9


def test_sampling_never_draws_a_closed_action():
    logits = torch.tensor([[0.0, 5.0, -1e9, 1.0], [-1e9, -1e9, 0.0, -1e9]])
    generator = torch.Generator()
    generator.manual_seed(0)
    for _ in range(50):
        actions, logp = sample_actions(logits, generator)
        assert int(actions[0]) != 2
        assert int(actions[1]) == 2
        assert abs(float(logp[1])) < 1e-6


def test_explained_variance_ignores_invalid_samples():
    returns = torch.tensor([[1.0, -1.0], [0.5, 9.0]])
    values = torch.tensor([[1.0, -1.0], [0.5, -9.0]])
    valid = torch.tensor([[1.0, 1.0], [1.0, 0.0]])
    assert abs(explained_variance(values, returns, valid) - 1.0) < 1e-6


def test_deck_pool_reads_each_seats_deck_once(tmp_path):
    metadata = synthetic_metadata()
    deck_at, slot_at = crforge_decks.deck_fields(metadata)
    obs, _ = random_rows(metadata, 6)
    battles = np.array([0, 0, 0, 1, 1, 1])
    seats = np.array([0, 1, 0, 0, 1, 1])
    for i in range(6):
        for k in range(8):
            obs[i, deck_at[k]] = (k + 8 * seats[i]) % 50
            obs[i, slot_at[k]] = 1 if k == 0 else 0
    path = tmp_path / "chunk-0000.npz"
    np.savez(path, observations=obs, battle=battles, seats=seats)
    decks = crforge_decks.decks_in_chunk(path, metadata)
    assert len(decks) == 4  # (battle, seat) pairs
    pool = crforge_decks.build_pool([path], metadata)
    assert len(pool) == 2
    assert pool[0]["count"] == 2 and pool[1]["count"] == 2
    assert pool[0]["slots"] == [1, 0, 0, 0, 0, 0, 0, 0]
    names = set()
    for entry in pool:
        names.add(entry["cards"][0])
    assert names == {"Card0", "Card8"}
    out = tmp_path / "decks.json"
    out.write_text(json.dumps({"decks": pool}))
    loaded = crforge_decks.load_pool(str(out))
    cards, slots = deal(loaded, 3, np.random.default_rng(0))
    assert len(cards[0]) == 3 and len(cards[1]) == 3 and len(slots[0][0]) == 8
    assert crforge_decks.load_pool("")[0]["cards"][0] == "Knight"


def test_ppo_config_loads_with_defaults():
    cfg = load_config(str(ROOT / "configs" / "crforge_ppo.json"))
    assert cfg["entropy_coef"] == 0.0
    assert cfg["eval_envs"] % 2 == 0
    assert cfg["value_lr"] > cfg["lr"]
    smoke = load_config(str(ROOT / "configs" / "crforge_ppo_smoke_cpu.json"))
    assert smoke["target_kl"] == cfg["target_kl"]  # filled from the defaults


def rl_checkpoint(tmp_path):
    metadata = synthetic_metadata()
    torch.manual_seed(0)
    policy = build_policy(metadata, SMALL)
    model = RLPolicy(policy, 32, True)
    with torch.no_grad():
        model.value_head[2].bias.fill_(0.3)
    cfg = {"value_width": 32, "value_detach_trunk": True}
    path = tmp_path / "rl.pt"
    torch.save({"kind": "crforge_rl", "model": model.state_dict(), "config": cfg, "model_config": SMALL,
                "metadata": metadata}, path)
    return path, model, metadata


def test_rl_checkpoint_loads_back(tmp_path):
    path, model, metadata = rl_checkpoint(tmp_path)
    loaded, _ = load_rl(str(path))
    obs, masks = random_rows(metadata, 4)
    observations = torch.from_numpy(obs)
    masks_t = torch.from_numpy(masks).bool()
    with torch.no_grad():
        want_logits, want_value = model.eval()(observations, masks_t)
        got_logits, got_value = loaded(observations, masks_t)
    assert torch.allclose(want_logits, got_logits)
    assert torch.allclose(want_value, got_value)


def test_rl_checkpoint_exports_to_onnx_with_the_value_head(tmp_path):
    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    from clashai.crforge_export import export

    path, model, metadata = rl_checkpoint(tmp_path)
    out = tmp_path / "model.onnx"
    export(str(path), str(out))
    obs, masks = random_rows(metadata, 5)
    session = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    got = session.run(None, {"observations": obs.astype(np.int32), "masks": masks.astype(bool)})
    with torch.no_grad():
        _, want_value = model.eval()(torch.from_numpy(obs), torch.from_numpy(masks).bool())
    assert np.allclose(got[2], want_value.clamp(-1, 1).numpy(), atol=1e-4)
    meta = session.get_modelmeta().custom_metadata_map
    assert meta["crforge.name"] == "clashai-rl"


def test_evaluation_plays_each_matchup_from_both_sides():
    from clashai.crforge_ppo import TRAIN_SEED_LOW, Evaluator

    pool = []
    for k in range(5):
        cards = []
        for j in range(8):
            cards.append(f"C{k}_{j}")
        pool.append({"cards": cards, "slots": [k % 2, 0, 0, 0, 0, 0, 0, 0], "count": 1})
    fake = SimpleNamespace(count=8)
    cfg = {"eval_max_steps": 10, "seed": 3}
    evaluator = Evaluator(fake, pool, cfg, obs_ints=1, device=torch.device("cpu"))
    for pair in range(4):
        a = 2 * pair
        b = a + 1
        assert evaluator.seeds[a] == evaluator.seeds[b] < TRAIN_SEED_LOW
        for side in (0, 1):
            assert evaluator.cards[side][a] == evaluator.cards[side][b]
            assert evaluator.slots[side][a] == evaluator.slots[side][b]
        assert evaluator.learner_seat[a] == 0 and evaluator.learner_seat[b] == 1
    again = Evaluator(SimpleNamespace(count=8), pool, cfg, obs_ints=1, device=torch.device("cpu"))
    assert again.seeds == evaluator.seeds  # the same battles at every evaluation and on resume


def test_score_leaves_out_episodes_with_no_result():
    from clashai.crforge_ppo import score_of

    assert score_of({"wins": 3, "losses": 1, "draws": 0, "truncated": 4}) == 0.75
    assert score_of({"wins": 1, "losses": 1, "draws": 2, "truncated": 0}) == 0.5
    assert score_of({"wins": 0, "losses": 0, "draws": 0, "truncated": 4}) is None


def crforge_install():
    install = os.environ.get("CRFORGE_INSTALL", "")
    if not install or not Path(install).is_dir():
        pytest.skip("set CRFORGE_INSTALL to crforge's env/build/install/env to run the loop")
    pytest.importorskip("crforge_env", reason="crforge's python package is not installed")
    return install


def synthetic_setup(tmp_path, install, **overrides):
    """An imitation checkpoint on the synthetic vector's schema, and a tiny config around it."""
    from crforge_env import VectorBattle

    with VectorBattle(2, 1, install=install, engine="synthetic") as vector:
        metadata = json.loads(json.dumps(vector.metadata))
        vocabulary_size = vector.vocabulary_size
    names = []
    for i in range(vocabulary_size):
        names.append(f"Row{i}")
    metadata["vocabulary"] = {"names": names, "buff_names": []}
    model_cfg = dict(SMALL)
    model_cfg["dropout"] = 0.1
    torch.manual_seed(0)
    policy = build_policy(metadata, model_cfg)
    init = tmp_path / "imitation.pt"
    torch.save({"model": policy.state_dict(), "config": {"model": model_cfg}, "metadata": metadata}, init)
    config = {
        "init_checkpoint": str(init), "run_dir": str(tmp_path / "run"), "decks_file": "",
        "envs_self": 1, "envs_reference": 1, "envs_snapshot": 2, "threads": 1, "steps": 24,
        "synthetic_episode_steps": 20, "updates": 3, "epochs": 2, "minibatches": 2,
        "value_warmup_updates": 1, "snapshot_every": 1, "snapshot_pool": 3, "redeal_every": 2,
        "eval_every": 2, "eval_envs": 2, "eval_threads": 1, "eval_max_steps": 40, "save_every": 1,
        "keep_every": 2,
    }
    for key in overrides:
        config[key] = overrides[key]
    config_path = tmp_path / "ppo.json"
    config_path.write_text(json.dumps(config))
    args = SimpleNamespace(install=install, tables="", engine="synthetic", device="cpu")
    return load_config(str(config_path)), args, policy


def read_jsonl(path):
    rows = []
    for line in path.read_text().splitlines():
        rows.append(json.loads(line))
    return rows


def test_a_tiny_training_runs_and_resumes_on_synthetic_battles(tmp_path):
    install = crforge_install()
    from clashai.crforge_ppo import Trainer

    cfg, args, imitation = synthetic_setup(tmp_path, install)
    run = tmp_path / "run"

    # the warm-up alone: the policy is bit-identical to the imitation policy, the value head moved
    cfg["updates"] = 1
    first = Trainer(cfg, args)
    value_before = first.model.value_head[2].weight.detach().clone()
    first.run()
    want = imitation.state_dict()
    got = first.model.policy.state_dict()
    for name in want:
        assert torch.equal(got[name], want[name]), name
    assert not torch.equal(first.model.value_head[2].weight, value_before)

    cfg["updates"] = 3
    second = Trainer(cfg, args)
    second.resume()
    assert second.update == 1
    second.run()
    rows = read_jsonl(run / "train_log.jsonl")
    assert [row["update"] for row in rows] == [1, 2, 3]
    assert rows[0]["warmup"] is True and rows[1]["warmup"] is False
    # five learner seats for 24 steps, less the step after each episode's end (synthetic episodes
    # end at step 20, and the restart's step is left out of the loss)
    assert rows[0]["decisions"] == 24 * 5 - 5
    assert rows[0]["episodes"] > 0
    assert rows[2]["seconds"] >= rows[0]["seconds"]  # training time carries over a resume
    evals = read_jsonl(run / "eval_log.jsonl")
    assert [row["update"] for row in evals] == [0, 2, 3]  # none in the warm-up
    for row in evals:
        assert row["episodes"] == 2
    state = torch.load(run / "last.pt", weights_only=False)
    assert state["kind"] == "crforge_rl" and state["update"] == 3
    assert len(state["snapshots"]) == 3  # the imitation policy and the two newest copies
    for name in state["model"]:
        assert torch.isfinite(state["model"][name].float()).all(), name
    assert (run / "best.pt").exists() and (run / "metadata.json").exists()
    assert (run / "update_00002.pt").exists()
    loaded, _ = load_rl(str(run / "last.pt"))
    assert loaded.value_head is not None

    # a resume restores the optimizer, the snapshot pool and the best score
    cfg["updates"] = 4
    third = Trainer(cfg, args)
    third.resume()
    assert third.update == 3
    assert third.best_score == state["best_score"]
    assert len(third.snapshots) == 3
    for name in state["snapshots"][2]:
        assert torch.equal(third.snapshots[2][name], state["snapshots"][2][name])
    restored = third.optimizer.state_dict()["state"]
    saved = state["optimizer"]["state"]
    assert len(restored) == len(saved) > 0
    for key in saved:
        assert torch.equal(restored[key]["exp_avg"].cpu(), saved[key]["exp_avg"])
    third.run()
    assert read_jsonl(run / "train_log.jsonl")[-1]["update"] == 4


def test_a_cut_short_episode_bootstraps_and_its_restart_is_left_out(tmp_path):
    install = crforge_install()
    from clashai.crforge_ppo import Trainer, make_vector

    cfg, args, _ = synthetic_setup(tmp_path, install, synthetic_fault_at=6, synthetic_episode_steps=50,
                                   envs_self=1, envs_reference=1, envs_snapshot=0, steps=16, shaping=1.0)
    trainer = Trainer(cfg, args)
    with make_vector(2, 1, args, cfg) as vector:
        trainer.redeal(vector)
        buffers = trainer.make_buffers(vector.schema.actions)
        resetting = np.zeros(2, dtype=bool)
        stats, _ = trainer.collect(vector, buffers, resetting)
    assert stats["faults"] > 0 and stats["truncated"] == stats["faults"]
    dones = buffers["dones"]
    cut_steps = 0
    for t in range(cfg["steps"]):
        for k in range(dones.shape[1]):
            if dones[t, k] == 0:
                continue
            cut_steps += 1
            # no result, no shaping: only gamma times the value of the last observation
            want = cfg["gamma"] * float(buffers["values"][t, k])
            assert abs(float(buffers["rewards"][t, k]) - want) < 1e-5
            if t + 1 < cfg["steps"]:
                assert buffers["valid"][t + 1, k] == 0  # the restart step is left out
                assert buffers["rewards"][t + 1, k] == 0
    assert cut_steps > 0
