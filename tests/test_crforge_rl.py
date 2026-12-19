"""Checks of the RL fine-tuning pieces (clashai/crforge_rl.py) on the synthetic schema."""

import json
from pathlib import Path

import torch
import torch.nn as nn

from clashai.crforge_policy import build_policy
from clashai.crforge_rl import (build_rl, entropy_and_kl, in_value_warmup, kl_coef_at, ppo_loss,
                                set_policy_trainable)
from test_crforge_policy import SMALL, random_rows, synthetic_metadata

ROOT = Path(__file__).resolve().parents[1]
CFG = {"value_width": 32, "value_detach_trunk": True, "value_warmup_updates": 5, "clip": 0.2,
       "value_coef": 0.5, "entropy_coef": 0.0, "kl_coef_start": 0.1, "kl_coef_end": 0.01,
       "kl_decay_updates": 100}


def imitation_checkpoint(tmp_path, dropout=0.1):
    metadata = synthetic_metadata()
    model_cfg = dict(SMALL)
    model_cfg["dropout"] = dropout
    torch.manual_seed(0)
    model = build_policy(metadata, model_cfg)
    path = tmp_path / "best.pt"
    torch.save({"model": model.state_dict(), "config": {"model": model_cfg}, "metadata": metadata}, path)
    return path, model, metadata


def make_batch(model, metadata, n=16):
    obs, masks = random_rows(metadata, n)
    observations = torch.from_numpy(obs)
    masks_t = torch.from_numpy(masks).bool()
    with torch.no_grad():
        logits, _ = model(observations, masks_t)
    logp = torch.log_softmax(logits, dim=-1)
    actions = torch.zeros(n, dtype=torch.long)
    for i in range(n):
        if i % 2 == 1:
            actions[i] = int(torch.nonzero(masks_t[i, 1:])[0]) + 1
    old_logp = logp.gather(1, actions[:, None]).squeeze(1)
    advantages = torch.linspace(-1.0, 1.0, n)
    returns = torch.linspace(-1.0, 1.0, n)
    return {"observations": observations, "masks": masks_t, "actions": actions, "old_logp": old_logp,
            "advantages": advantages, "returns": returns}


def test_rl_policy_has_no_dropout_and_a_fresh_value_head(tmp_path):
    path, imitation, metadata = imitation_checkpoint(tmp_path, dropout=0.1)
    model, reference, _ = build_rl(str(path), CFG)
    dropouts = 0
    for module in list(model.modules()) + list(reference.modules()):
        if isinstance(module, nn.Dropout):
            dropouts += 1
            assert module.p == 0.0
    assert dropouts > 0
    model.train()
    obs, masks = random_rows(metadata, 8)
    observations = torch.from_numpy(obs)
    masks_t = torch.from_numpy(masks).bool()
    first_logits, first_value = model(observations, masks_t)
    second_logits, second_value = model(observations, masks_t)
    assert torch.equal(first_logits, second_logits)  # same log-probs for rollout and update
    assert torch.equal(first_value, second_value)
    assert first_value.shape == (8,)
    assert float(first_value.detach().abs().max()) < 0.5  # starts near 0, not from the win head
    # the imitation weights are loaded unchanged, the win head included
    loaded = model.policy.state_dict()
    original = imitation.state_dict()
    for name in original:
        assert torch.equal(loaded[name], original[name])
    with torch.no_grad():
        want, _ = imitation.eval()(observations, masks_t)
    assert torch.allclose(first_logits, want, atol=1e-5)


def test_kl_to_reference_is_zero_at_start_and_grows_when_the_policy_moves(tmp_path):
    path, _, metadata = imitation_checkpoint(tmp_path)
    model, reference, _ = build_rl(str(path), CFG)
    batch = make_batch(model, metadata)
    loss, pieces = ppo_loss(model, reference, batch, CFG, update=10)
    assert abs(pieces["kl_ref"]) < 1e-5
    assert abs(pieces["approx_kl_old"]) < 1e-5
    assert torch.isfinite(loss)
    with torch.no_grad():
        model.policy.wait_head.bias.add_(-3.0)
    _, pieces = ppo_loss(model, reference, batch, CFG, update=10)
    assert pieces["kl_ref"] > 1e-3


def test_value_warmup_trains_only_the_value_head(tmp_path):
    path, _, metadata = imitation_checkpoint(tmp_path)
    model, reference, _ = build_rl(str(path), CFG)
    batch = make_batch(model, metadata)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    policy_before = {}
    for name, p in model.policy.named_parameters():
        policy_before[name] = p.detach().clone()
    value_before = model.value_head[2].weight.detach().clone()

    update = 0
    assert in_value_warmup(update, CFG)
    set_policy_trainable(model, not in_value_warmup(update, CFG))
    loss, pieces = ppo_loss(model, reference, batch, CFG, update)
    assert pieces["warmup"]
    opt.zero_grad()
    loss.backward()
    opt.step()
    for name, p in model.policy.named_parameters():
        assert torch.equal(p, policy_before[name]), name
    assert not torch.equal(model.value_head[2].weight, value_before)

    update = CFG["value_warmup_updates"]
    assert not in_value_warmup(update, CFG)
    set_policy_trainable(model, True)
    loss, pieces = ppo_loss(model, reference, batch, CFG, update)
    assert not pieces["warmup"]
    opt.zero_grad()
    loss.backward()
    opt.step()
    changed = 0
    for name, p in model.policy.named_parameters():
        if not torch.equal(p, policy_before[name]):
            changed += 1
    assert changed > 0


def test_kl_coefficient_decays_after_the_warmup():
    assert kl_coef_at(0, CFG) == CFG["kl_coef_start"]
    assert kl_coef_at(5, CFG) == CFG["kl_coef_start"]
    assert abs(kl_coef_at(55, CFG) - 0.055) < 1e-9
    assert kl_coef_at(105, CFG) == CFG["kl_coef_end"]
    assert kl_coef_at(10_000, CFG) == CFG["kl_coef_end"]


def test_entropy_and_kl_ignore_closed_actions():
    logits = torch.tensor([[0.0, 1.0, -1e9, 2.0]])
    ref_logits = torch.tensor([[1.0, 0.0, -1e9, 0.0]])
    masks = torch.tensor([[True, True, False, True]])
    logp = torch.log_softmax(logits, dim=-1)
    ref_logp = torch.log_softmax(ref_logits, dim=-1)
    entropy, kl = entropy_and_kl(logp, ref_logp, masks)
    p = torch.softmax(torch.tensor([0.0, 1.0, 2.0]), dim=0)
    q = torch.softmax(torch.tensor([1.0, 0.0, 0.0]), dim=0)
    want_entropy = float(-(p * p.log()).sum())
    want_kl = float((p * (p.log() - q.log())).sum())
    assert abs(float(entropy[0]) - want_entropy) < 1e-5
    assert abs(float(kl[0]) - want_kl) < 1e-5


def test_ppo_config_defaults():
    with open(ROOT / "configs" / "crforge_ppo.json") as f:
        cfg = json.load(f)
    assert cfg["entropy_coef"] == 0.0
    assert cfg["kl_coef_start"] > cfg["kl_coef_end"] > 0.0
    assert cfg["value_warmup_updates"] > 0
    assert cfg["value_detach_trunk"] is True
