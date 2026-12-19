# RL fine-tuning setup (before PPO)

`clashai/crforge_rl.py` holds the pieces the PPO loop will use to fine-tune the imitation policy
in crforge's Ladder environment. They apply the fixes from the model design review (2026-12-19).
The rollout loop itself (crforge's `VectorEnv`, GAE) is the next step; it should follow crforge's
`python/examples/ppo.py` and call these pieces.

| Fix | Why | Where |
|---|---|---|
| Fresh value head on the trunk (detached by default) | The win head overfits: validation loss 0.70, no better than a constant guess (0.69) | `RLPolicy`, `value_width`, `value_detach_trunk` |
| Dropout 0 | With dropout, PPO's ratio is noisy even when the policy hasn't changed | `load_imitation`, `set_dropout` |
| Value warm-up | The first policy updates need sensible advantages | `value_warmup_updates`, `set_policy_trainable`, `in_value_warmup` |
| Entropy bonus 0 | ppo.py's 0.01 over 2307 actions pushes probability off the wait, so the agent spams cards | `entropy_coef` |
| KL penalty to the frozen imitation policy, decaying | Keeps what imitation learned while RL improves it | `make_reference`, `kl_coef_start/end`, `kl_decay_updates`, `ppo_loss` |

Starting values are in `configs/crforge_ppo.json`. They are untuned first guesses.

## How the loop should use it

```python
model, reference, metadata = build_rl(cfg["init_checkpoint"], cfg, device)
opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"])
for update in range(updates):
    set_policy_trainable(model, not in_value_warmup(update, cfg))
    # rollouts with model (logits, value), GAE -> batches of
    # observations, masks, actions, old_logp, advantages, returns
    for batch in minibatches:
        loss, pieces = ppo_loss(model, reference, batch, cfg, update)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["max_grad_norm"]); opt.step()
```

Watch `kl_ref` (distance from the imitation policy) and the play rate in rollouts. A play rate
climbing far above the imitation model's (about 5% of decisions) means the agent is spamming cards.

Exporting an RL checkpoint to ONNX for the desktop app (value from the new value head) is not done
yet; `crforge_export.py` reads imitation checkpoints only.
