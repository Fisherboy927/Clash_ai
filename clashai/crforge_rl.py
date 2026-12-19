"""Pieces for PPO fine-tuning of the imitation policy in crforge's Ladder environment.

They carry the fixes from the design review of 2026-12-19, so the PPO loop starts from a sound setup:

- A fresh value head. The imitation win head overfits (its validation loss is no better than a
  constant guess), so it is not the critic. The value head reads the policy's trunk, detached by
  default so value gradients do not move the imitation features, and starts near 0.
- No dropout. The imitation policy is rebuilt with dropout 0, so a rollout's log-probabilities and
  the update's agree; with dropout PPO's ratio is noisy even when the policy has not changed.
- A value warm-up. For the first `value_warmup_updates` updates only the value head learns
  (`set_policy_trainable(model, False)`), so the first policy updates use sensible advantages.
- No entropy bonus by default, and a KL penalty to the frozen imitation policy that decays from
  `kl_coef_start` to `kl_coef_end` over `kl_decay_updates`. An entropy bonus over 2307 actions
  pushes probability off the wait, so the agent would play cards all the time.

The rollout loop (crforge's VectorBattle, GAE, self-play) is clashai/crforge_ppo.py; see
docs/crforge_rl.md.
"""

from __future__ import annotations

import copy

import torch
import torch.nn as nn

from .crforge_policy import CrforgePolicy, build_policy, make_layer


class RLPolicy(nn.Module):
    """The imitation policy plus a fresh value head: forward(observations, masks) ->
    (logits (B, actions), closed actions at CLOSED; value (B,)), like crforge's ppo.py Policy."""

    def __init__(self, policy: CrforgePolicy, value_width: int = 256, detach_trunk: bool = True):
        super().__init__()
        self.policy = policy
        self.detach_trunk = detach_trunk
        self.value_head = nn.Sequential(
            make_layer(policy.width, value_width), nn.GELU(), make_layer(value_width, 1, 0.01))

    def forward(self, observations: torch.Tensor, masks: torch.Tensor):
        logits, _, trunk = self.policy.forward_with_trunk(observations, masks)
        if self.detach_trunk:
            trunk = trunk.detach()
        value = self.value_head(trunk).float().squeeze(-1)
        return logits, value


def set_dropout(model: nn.Module, p: float) -> int:
    """Sets every dropout layer's rate to p. Returns how many layers it changed."""
    changed = 0
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.p = p
            changed += 1
    return changed


def imitation_model_config(state: dict) -> dict:
    """The model settings of a crforge_train checkpoint's state, with dropout 0 as RL rebuilds it."""
    model_cfg = dict(state["config"]["model"])
    model_cfg["dropout"] = 0.0
    return model_cfg


def load_imitation(checkpoint: str, device="cpu"):
    """The imitation policy of a crforge_train checkpoint, rebuilt with dropout 0.
    Returns (policy, checkpoint state)."""
    state = torch.load(checkpoint, map_location=device, weights_only=False)
    policy = build_policy(state["metadata"], imitation_model_config(state))
    policy.load_state_dict(state["model"])
    return policy.to(device), state


def load_rl(checkpoint: str, device="cpu"):
    """The RLPolicy of a crforge_ppo checkpoint (kind "crforge_rl"), in eval mode.
    Returns (model, checkpoint state)."""
    state = torch.load(checkpoint, map_location=device, weights_only=False)
    if state.get("kind") != "crforge_rl":
        raise ValueError(f"{checkpoint} is not an RL checkpoint (kind crforge_rl)")
    policy = build_policy(state["metadata"], state["model_config"])
    cfg = state["config"]
    model = RLPolicy(policy, cfg.get("value_width", 256), cfg.get("value_detach_trunk", True))
    model.load_state_dict(state["model"])
    model.eval()
    return model.to(device), state


def make_reference(policy: CrforgePolicy) -> CrforgePolicy:
    """A frozen copy of the imitation policy, for the KL penalty."""
    reference = copy.deepcopy(policy)
    set_dropout(reference, 0.0)
    reference.eval()
    for p in reference.parameters():
        p.requires_grad_(False)
    return reference


def build_rl(checkpoint: str, cfg: dict, device="cpu"):
    """(RLPolicy, frozen reference policy, metadata) from an imitation checkpoint."""
    policy, state = load_imitation(checkpoint, device)
    reference = make_reference(policy)
    model = RLPolicy(policy, cfg.get("value_width", 256), cfg.get("value_detach_trunk", True)).to(device)
    return model, reference, state["metadata"]


def set_policy_trainable(model: RLPolicy, trainable: bool) -> None:
    """Freezes (False) or unfreezes (True) everything but the value head."""
    for p in model.policy.parameters():
        p.requires_grad_(trainable)


def in_value_warmup(update: int, cfg: dict) -> bool:
    return update < cfg.get("value_warmup_updates", 0)


def kl_coef_at(update: int, cfg: dict) -> float:
    """The KL penalty's weight at an update: linear from kl_coef_start to kl_coef_end over
    kl_decay_updates updates (counted after the value warm-up), then kl_coef_end."""
    start = cfg["kl_coef_start"]
    end = cfg["kl_coef_end"]
    span = cfg["kl_decay_updates"]
    since = update - cfg.get("value_warmup_updates", 0)
    if span <= 0:
        return end
    t = max(since / span, 0.0)
    if t >= 1.0:
        return end
    return start + (end - start) * t


def entropy_and_kl(logp: torch.Tensor, ref_logp: torch.Tensor, masks: torch.Tensor):
    """Per-row entropy of the policy and KL(policy || reference) over the open actions."""
    p = logp.exp()
    zero = torch.zeros_like(logp)
    entropy = -torch.where(masks, p * logp, zero).sum(-1)
    kl = torch.where(masks, p * (logp - ref_logp), zero).sum(-1)
    return entropy, kl


def ppo_loss(model: RLPolicy, reference: CrforgePolicy, batch: dict, cfg: dict, update: int):
    """The loss of one PPO minibatch. batch: observations int32, masks bool, actions long,
    old_logp, advantages, returns (float32), and optionally ref_logp (B, actions), the reference's
    log-probabilities worked out beforehand. Returns (loss, pieces as floats).

    loss = policy + value_coef * value - entropy_coef * entropy + kl_coef * KL(policy || reference);
    during the value warm-up, value_coef * value only."""
    observations = batch["observations"]
    masks = batch["masks"]
    logits, value = model(observations, masks)
    logp = torch.log_softmax(logits.float(), dim=-1)
    taken = logp.gather(1, batch["actions"][:, None]).squeeze(1)
    log_ratio = taken - batch["old_logp"]
    ratio = torch.exp(log_ratio)
    advantages = batch["advantages"]
    clip = cfg.get("clip", 0.2)
    unclipped = ratio * advantages
    clipped = ratio.clamp(1.0 - clip, 1.0 + clip) * advantages
    policy = -torch.minimum(unclipped, clipped).mean()
    value_loss = 0.5 * (value - batch["returns"]).pow(2).mean()
    warmup = in_value_warmup(update, cfg)
    if "ref_logp" in batch:
        ref_logp = batch["ref_logp"]
    elif warmup:
        ref_logp = logp.detach()  # the policy is frozen at the reference: KL 0, no forward needed
    else:
        with torch.no_grad():
            ref_logits, _ = reference(observations, masks)
            ref_logp = torch.log_softmax(ref_logits.float(), dim=-1)
    entropy, kl = entropy_and_kl(logp, ref_logp, masks)
    entropy = entropy.mean()
    kl = kl.mean()
    kl_coef = kl_coef_at(update, cfg)
    value_coef = cfg.get("value_coef", 0.5)
    if warmup:
        loss = value_coef * value_loss
    else:
        loss = policy + value_coef * value_loss - cfg.get("entropy_coef", 0.0) * entropy + kl_coef * kl
    with torch.no_grad():
        approx_kl_old = ((ratio - 1.0) - log_ratio).mean()
        clip_fraction = ((ratio - 1.0).abs() > clip).float().mean()
    pieces = {
        "policy": float(policy.detach()),
        "value": float(value_loss.detach()),
        "entropy": float(entropy.detach()),
        "kl_ref": float(kl.detach()),
        "kl_coef": kl_coef,
        "approx_kl_old": float(approx_kl_old),
        "clip_fraction": float(clip_fraction),
        "warmup": warmup,
    }
    return loss, pieces
