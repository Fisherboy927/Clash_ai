"""The imitation policy for crforge's Ladder environment: one seat's observation in, one masked
categorical over the environment's actions out, plus a win estimate.

It reads exactly what crforge's environment gives a policy (the v4 observation, `seat_ints`
integers, and the legality mask, `actions` bytes), so the same network plays crforge's `LadderEnv`
(RL fine-tuning) and its desktop app (through the ONNX export, `crforge_export.py`).

Action layout (crforge's `Schema`): 0 the wait; 1 + slot * tiles + tile a play of hand slot `slot`
on `tile` (row * cols + col, in the seat's frame); `first_ability` + k champion ability k.

The logits are built the way the action is, as in crforge's `python/examples/ppo.py` (Apache-2.0):
the wait, each hand slot's logit plus a tile logit given the slot's card, then the abilities.
This network is larger: the board's entity rows go through a small transformer, and the header's
hand, queue, ability, pending-play and enemy-play fields are all read.

Every size and index is read from the schema in the dataset's `metadata.json`.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

CLOSED = -1e9  # logit of an action the mask closes
TOWERS = ["own_king", "own_left", "own_right", "enemy_king", "enemy_left", "enemy_right"]
# Header amounts and the scale that brings each to about 0..1.
SCALED = {
    "elixir": 100_000.0,
    "elixir_reserved": 100_000.0,
    "enemy_elixir": 100_000.0,
    "crowns": 3.0,
    "crowns_enemy": 3.0,
    "hand_refill_ms": 3_000.0,
    "time_ms": 300_000.0,
    "section": 1.0,
    "section_type": 1.0,
    "section_left_ms": 180_000.0,
    "full_bar_ms": 30_000.0,
    "overtime": 1.0,
    "play_open_in_ticks": 100.0,
    "pending_count": 4.0,
    "deck_slot": 2.0,
    "deck_evolution": 2.0,
    "deck_level": 16.0,
    "enemy_seen_evolution": 2.0,
    "enemy_seen_evolution_need": 2.0,
}
ENTITY_KINDS = 5
ENTITY_SIDES = 3
ENTITY_STATES = 18  # state codes 0..16, and -1 (none) moved to 17
ENTITY_FLAG_BITS = 12
ABILITY_STATES = 16
FORMS = 3
PLAY_KINDS = 6
PLAY_FLAG_BITS = 4


class Schema:
    """The observation and action layout, read from crforge's metadata export."""

    def __init__(self, metadata: dict):
        s = metadata["schema"]
        self.version = s["version"]
        self.seat_ints = s["seat_ints"]
        self.header_ints = s["header_ints"]
        self.entity_ints = s["entity_ints"]
        self.max_entities = s["max_entities"]
        self.actions = s["actions"]
        self.hand_slots = s["hand_slots"]
        self.ability_slots = s["ability_slots"]
        self.first_ability = s["first_ability"]
        self.cols = s["cols"]
        self.rows = s["rows"]
        self.tiles = self.cols * self.rows
        self.width_units = float(s["scales"]["width_units"])
        self.height_units = float(s["scales"]["height_units"])
        self.header = {}
        names = s["header_fields"]
        for i in range(len(names)):
            if names[i] not in self.header:
                self.header[names[i]] = []
            self.header[names[i]].append(i)
        self.entity = {}
        names = s["entity_fields"]
        for i in range(len(names)):
            if names[i] not in self.entity:
                self.entity[names[i]] = i
        self.vocabulary_size = len(metadata["vocabulary"]["names"])
        self.buff_size = len(metadata["vocabulary"].get("buff_names", []))
        if self.first_ability != 1 + self.hand_slots * self.tiles:
            raise ValueError("unexpected action layout: first_ability != 1 + slots * tiles")

    def obs_ints(self, entities: int) -> int:
        return self.header_ints + entities * self.entity_ints


def make_layer(inputs: int, outputs: int, gain: float = 2 ** 0.5) -> nn.Linear:
    linear = nn.Linear(inputs, outputs)
    nn.init.orthogonal_(linear.weight, gain)
    nn.init.zeros_(linear.bias)
    return linear


class EntityBlock(nn.Module):
    """Pre-norm self-attention + MLP over the entity rows, written with plain ops so it exports
    to ONNX as is."""

    def __init__(self, d: int, heads: int, ff: int, dropout: float):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.norm2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, key_bias: torch.Tensor) -> torch.Tensor:
        batch, n, d = x.shape
        dh = d // self.heads
        qkv = self.qkv(self.norm1(x)).reshape(batch, n, 3, self.heads, dh).permute(2, 0, 3, 1, 4)
        q = qkv[0]
        k = qkv[1]
        v = qkv[2]
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(dh)
        scores = scores + key_bias[:, None, None, :].to(scores.dtype)
        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(batch, n, d)
        x = x + self.drop(self.proj(out))
        x = x + self.drop(self.ff(self.norm2(x)))
        return x


class ResidualBlock(nn.Module):
    def __init__(self, width: int, ff: int, dropout: float):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, ff), nn.GELU(), nn.Linear(ff, width))
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.drop(self.ff(self.norm(x)))


class CrforgePolicy(nn.Module):
    """forward(observations int32 (B, >= obs_ints), masks bool (B, actions)) ->
    (logits float32 (B, actions), closed actions at CLOSED; win_logit float32 (B,))."""

    def __init__(self, schema: Schema, entities: int = 64, d_card: int = 64, d_entity: int = 128,
                 entity_layers: int = 2, entity_heads: int = 4, width: int = 512, trunk_layers: int = 3,
                 dropout: float = 0.1):
        super().__init__()
        self.schema = schema
        self.width = width
        self.entities = min(entities, schema.max_entities)
        self.obs_ints = schema.obs_ints(self.entities)
        self.slots = schema.hand_slots
        self.tiles = schema.tiles
        self.vocabulary_size = schema.vocabulary_size
        h = schema.header
        e = schema.entity

        def at(names: list[str]) -> torch.Tensor:
            out = []
            for name in names:
                for i in h[name]:
                    out.append(i)
            return torch.tensor(out, dtype=torch.long)

        scaled_names = []
        scales = []
        for name in SCALED:
            if name not in h:
                continue
            scaled_names.append(name)
            for _ in h[name]:
                scales.append(SCALED[name])
        self.register_buffer("scaled_at", at(scaled_names), persistent=False)
        self.register_buffer("scales", torch.tensor(scales), persistent=False)
        hp_names = []
        max_names = []
        for t in TOWERS:
            hp_names.append(t + "_hp")
            max_names.append(t + "_max_hp")
        self.register_buffer("hp_at", at(hp_names), persistent=False)
        self.register_buffer("max_hp_at", at(max_names), persistent=False)
        for name in ("hand_card", "hand_cost", "hand_pending", "hand_form", "next_card", "queue", "deck",
                     "enemy_seen", "ability_champion", "ability_state", "ability_cooldown_ms",
                     "ability_charges", "ability_command_ticks", "pending_card", "pending_x", "pending_y",
                     "pending_ticks", "enemy_play_card", "enemy_play_x", "enemy_play_y", "enemy_play_ticks",
                     "enemy_play_kind", "enemy_play_flags", "enemy_play_form", "enemy_play_count"):
            self.register_buffer(name + "_at", at([name]), persistent=False)
        self.count_at = h["entity_count"][0]
        self.e = dict(e)
        self.register_buffer("entity_flag_bits", 1 << torch.arange(ENTITY_FLAG_BITS), persistent=False)
        self.register_buffer("play_flag_bits", 1 << torch.arange(PLAY_FLAG_BITS), persistent=False)

        n_scaled = len(scales)
        n_queue = len(h["queue"])
        n_pending = len(h["pending_card"])
        n_plays = len(h["enemy_play_card"])
        n_abilities = len(h["ability_champion"])
        self.cards = nn.Embedding(schema.vocabulary_size + 1, d_card)  # id + 1, 0 is "none"
        self.buffs = nn.Embedding(max(schema.buff_size, 1) + 1, 8)
        self.entity_state = nn.Embedding(ENTITY_STATES, 8)
        self.ability_state = nn.Embedding(ABILITY_STATES, 8)

        entity_numbers = 21
        entity_in = d_card + ENTITY_KINDS + ENTITY_SIDES + 8 + ENTITY_FLAG_BITS + 8 + entity_numbers
        self.entity_in = make_layer(entity_in, d_entity, 1.0)
        blocks = []
        for _ in range(entity_layers):
            blocks.append(EntityBlock(d_entity, entity_heads, 2 * d_entity, dropout))
        self.entity_blocks = nn.ModuleList(blocks)
        self.entity_norm = nn.LayerNorm(d_entity)

        hand_in = self.slots * (d_card + 2 + FORMS)
        ability_in = n_abilities * (d_card + 8 + 3)
        pending_in = n_pending * (d_card + 3)
        plays_in = n_plays * (d_card + 3 + PLAY_KINDS + PLAY_FLAG_BITS + FORMS)
        header_in = (n_scaled + 2 * len(TOWERS) + 1 + hand_in + d_card + n_queue * d_card + 2 * d_card
                     + ability_in + pending_in + plays_in)
        trunk_in = header_in + 2 * d_entity
        self.trunk_in = nn.Sequential(nn.LayerNorm(trunk_in), make_layer(trunk_in, width), nn.GELU())
        trunk = []
        for _ in range(trunk_layers):
            trunk.append(ResidualBlock(width, 2 * width, dropout))
        self.trunk = nn.Sequential(*trunk)
        self.trunk_norm = nn.LayerNorm(width)

        self.wait_head = make_layer(width, 1, 0.01)
        # Start near the data's wait rate: about 95% of decisions are waits, against ~1000 open plays.
        nn.init.constant_(self.wait_head.bias, 9.0)
        self.slot_head = nn.Sequential(make_layer(width + d_card + 1, 256), nn.GELU(), make_layer(256, 1, 0.01))
        self.tile_head = nn.Sequential(make_layer(width + d_card, 512), nn.GELU(),
                                       make_layer(512, self.tiles, 0.01))
        self.ability_head = make_layer(width, schema.actions - schema.first_ability, 0.01)
        self.win_head = make_layer(width, 1, 0.01)

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        """Vocabulary ids (-1 for none) as embeddings."""
        return self.cards((ids.long() + 1).clamp(0, self.vocabulary_size))

    def embed_set(self, ids: torch.Tensor) -> torch.Tensor:
        """Mean embedding over the ids that are not -1."""
        present = (ids >= 0).float().unsqueeze(-1)
        return (self.embed(ids) * present).sum(1) / present.sum(1).clamp(min=1.0)

    def encode_entities(self, rows: torch.Tensor, count: torch.Tensor) -> torch.Tensor:
        e = self.e
        r = rows.float()
        w = self.schema.width_units
        hh = self.schema.height_units
        hp = r[..., e["hp"]]
        max_hp = r[..., e["max_hp"]]
        has_target = (r[..., e["target"]] >= 0).float()
        numbers = [
            r[..., e["x"]] / w,
            r[..., e["y"]] / hh,
            hp.clamp(min=0.0) / max_hp.clamp(min=1.0),
            (hp < 0).float(),  # an enemy whose health bar the screen does not draw
            torch.log1p(max_hp.clamp(min=0.0)) / 10.0,
            r[..., e["shield"]].clamp(min=0.0) / max_hp.clamp(min=1.0),
            r[..., e["level"]] / 16.0,
            r[..., e["dx"]] / 1000.0,
            r[..., e["dy"]] / 1000.0,
            has_target,
            has_target * r[..., e["target_x"]] / w,
            has_target * r[..., e["target_y"]] / hh,
            r[..., e["deploy_ms"]].clamp(0.0, 5000.0) / 1000.0,
            r[..., e["attack_ms"]].clamp(0.0, 30000.0) / 10000.0,
            r[..., e["load_ms"]].clamp(0.0, 5000.0) / 1000.0,
            r[..., e["speed_percent"]].clamp(0.0, 400.0) / 100.0,
            r[..., e["hit_speed_percent"]].clamp(0.0, 400.0) / 100.0,
            r[..., e["time_left_ms"]].clamp(0.0, 30000.0) / 10000.0,
            r[..., e["radius"]].clamp(0.0, 10000.0) / 1000.0,
            r[..., e["aim_x"]] / w,
            r[..., e["aim_y"]] / hh,
        ]
        buff_ids = []
        for k in range(3):
            name = "buff_" + str(k)
            if name in e:
                buff_ids.append(rows[..., e[name]])
        buffs = torch.stack(buff_ids, dim=-1)
        present = (buffs >= 0).float().unsqueeze(-1)
        buff_emb = (self.buffs((buffs.long() + 1).clamp(0, self.buffs.num_embeddings - 1)) * present).sum(-2)
        state = rows[..., e["state"]].long()
        state = torch.where(state < 0, torch.full_like(state, ENTITY_STATES - 1), state.clamp(max=ENTITY_STATES - 2))
        features = torch.cat([
            self.embed(rows[..., e["row"]]),
            F.one_hot(rows[..., e["kind"]].long().clamp(0, ENTITY_KINDS - 1), ENTITY_KINDS).float(),
            F.one_hot(rows[..., e["side"]].long().clamp(0, ENTITY_SIDES - 1), ENTITY_SIDES).float(),
            self.entity_state(state),
            ((rows[..., e["flags"], None].long() & self.entity_flag_bits) != 0).float(),
            buff_emb,
            torch.stack(numbers, dim=-1),
        ], dim=-1)

        written = torch.arange(self.entities, device=rows.device)[None, :] < count[:, None]
        # Keep one row open per sample so attention never sees only closed keys.
        first = torch.zeros_like(written)
        first[:, 0] = True
        written = written | first
        key_bias = torch.zeros(written.shape, device=rows.device, dtype=torch.float32)
        key_bias = key_bias.masked_fill(~written, -1e4)
        x = self.entity_in(features)
        for block in self.entity_blocks:
            x = block(x, key_bias)
        x = self.entity_norm(x)
        weight = written.unsqueeze(-1).to(x.dtype)
        mean = (x * weight).sum(1) / weight.sum(1).clamp(min=1.0)
        top = x.masked_fill(~written.unsqueeze(-1), -1e4).amax(1)
        return torch.cat([mean, top], dim=-1)

    def encode_header(self, header: torch.Tensor):
        hf = header.float()
        batch = header.shape[0]
        towers = hf[:, self.hp_at] / hf[:, self.max_hp_at].clamp(min=1.0)
        tower_max = hf[:, self.max_hp_at] / 8000.0
        hand = self.embed(header[:, self.hand_card_at])  # (B, slots, d)
        hand_parts = torch.cat([
            hand,
            hf[:, self.hand_cost_at].unsqueeze(-1) / 10.0,
            hf[:, self.hand_pending_at].unsqueeze(-1),
            F.one_hot(header[:, self.hand_form_at].long().clamp(0, FORMS - 1), FORMS).float(),
        ], dim=-1)
        ability_state = header[:, self.ability_state_at].long().clamp(0, ABILITY_STATES - 1)
        abilities = torch.cat([
            self.embed(header[:, self.ability_champion_at]),
            self.ability_state(ability_state),
            hf[:, self.ability_cooldown_ms_at].unsqueeze(-1).clamp(0.0, 30000.0) / 3000.0,
            hf[:, self.ability_charges_at].unsqueeze(-1) / 2.0,
            hf[:, self.ability_command_ticks_at].unsqueeze(-1) / 20.0,
        ], dim=-1)
        w = self.schema.width_units
        hh = self.schema.height_units
        pending = torch.cat([
            self.embed(header[:, self.pending_card_at]),
            hf[:, self.pending_x_at].unsqueeze(-1) / w,
            hf[:, self.pending_y_at].unsqueeze(-1) / hh,
            hf[:, self.pending_ticks_at].unsqueeze(-1) / 20.0,
        ], dim=-1)
        plays = torch.cat([
            self.embed(header[:, self.enemy_play_card_at]),
            hf[:, self.enemy_play_x_at].unsqueeze(-1) / w,
            hf[:, self.enemy_play_y_at].unsqueeze(-1) / hh,
            torch.log1p(hf[:, self.enemy_play_ticks_at].clamp(min=0.0)).unsqueeze(-1) / 8.0,
            F.one_hot(header[:, self.enemy_play_kind_at].long().clamp(0, PLAY_KINDS - 1), PLAY_KINDS).float(),
            ((header[:, self.enemy_play_flags_at, None].long() & self.play_flag_bits) != 0).float(),
            F.one_hot(header[:, self.enemy_play_form_at].long().clamp(0, FORMS - 1), FORMS).float(),
        ], dim=-1)
        parts = torch.cat([
            hf[:, self.scaled_at] / self.scales,
            towers,
            tower_max,
            torch.log1p(hf[:, self.enemy_play_count_at].clamp(min=0.0)) / 5.0,
            hand_parts.reshape(batch, -1),
            self.embed(header[:, self.next_card_at]).reshape(batch, -1),
            self.embed(header[:, self.queue_at]).reshape(batch, -1),
            self.embed_set(header[:, self.deck_at]),
            self.embed_set(header[:, self.enemy_seen_at]),
            abilities.reshape(batch, -1),
            pending.reshape(batch, -1),
            plays.reshape(batch, -1),
        ], dim=1)
        return parts, hand

    def forward(self, observations: torch.Tensor, masks: torch.Tensor):
        logits, win_logit, _ = self.forward_with_trunk(observations, masks)
        return logits, win_logit

    def forward_with_trunk(self, observations: torch.Tensor, masks: torch.Tensor):
        """forward, plus the trunk features (B, width) that the RL value head reads."""
        batch = observations.shape[0]
        header = observations[:, : self.schema.header_ints]
        rows = observations[:, self.schema.header_ints: self.obs_ints].reshape(
            batch, self.entities, self.schema.entity_ints)
        header_parts, hand = self.encode_header(header)
        pooled = self.encode_entities(rows, header[:, self.count_at])
        trunk = self.trunk_in(torch.cat([header_parts, pooled.to(header_parts.dtype)], dim=1))
        trunk = self.trunk_norm(self.trunk(trunk))
        per_slot = trunk.unsqueeze(1).expand(-1, self.slots, -1)
        hand = hand.to(per_slot.dtype)
        costs = header[:, self.hand_cost_at].float().unsqueeze(-1).to(per_slot.dtype) / 10.0
        slot = self.slot_head(torch.cat([per_slot, hand, costs], dim=-1)).float()  # (B, slots, 1)
        tile = self.tile_head(torch.cat([per_slot, hand], dim=-1)).float()  # (B, slots, tiles)
        logits = torch.cat([
            self.wait_head(trunk).float(),
            (slot + tile).reshape(batch, -1),
            self.ability_head(trunk).float(),
        ], dim=1)
        logits = logits.masked_fill(~masks, CLOSED)
        win_logit = self.win_head(trunk).float().squeeze(-1)
        return logits, win_logit, trunk


def build_policy(metadata: dict, model_cfg: dict) -> CrforgePolicy:
    return CrforgePolicy(Schema(metadata), **model_cfg)


def decision_parts(model: CrforgePolicy, logits: torch.Tensor, masks: torch.Tensor):
    """The ONNX outputs crforge's desktop reads: first_logp (B, 1 + slots + abilities), the wait,
    each hand slot, each ability; tile_logp (B, slots, tiles), each slot's tiles given the slot.
    A closed choice is at about CLOSED."""
    batch = logits.shape[0]
    logp = torch.log_softmax(logits, dim=-1)
    plays = logp[:, 1: 1 + model.slots * model.tiles].reshape(batch, model.slots, model.tiles)
    slot_logp = torch.logsumexp(plays, dim=-1)
    first = torch.cat([logp[:, :1], slot_logp, logp[:, 1 + model.slots * model.tiles:]], dim=1)
    first = torch.clamp(first, min=CLOSED)
    tile_open = masks[:, 1: 1 + model.slots * model.tiles].reshape(batch, model.slots, model.tiles)
    tile_logp = plays - slot_logp.unsqueeze(-1)
    tile_logp = torch.where(tile_open, tile_logp, torch.full_like(tile_logp, CLOSED))
    return first, tile_logp


def count_params(model: nn.Module) -> int:
    total = 0
    for p in model.parameters():
        total += p.numel()
    return total
