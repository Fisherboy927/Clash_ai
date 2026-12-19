"""Runs an exported crforge policy (crforge_export.py, export format 1) and picks a play.

The policy was trained to decide every 250 ms (5 ticks); about 95% of those decisions are waits.
The screen is read at an uneven rate, so a decision taken after `n` decision periods waits with
probability p_wait ** n, which keeps the play rate per second the model learned.
"""

from __future__ import annotations

import json
import math

import numpy as np

EXPORT_FORMAT = "1"
CLOSED = -1e8  # log-probabilities at or below this are closed choices


class OnnxPolicyModel:
    """Loads `model.onnx`; `logps(obs, mask)` gives (first_logp [1 + slots + abilities],
    tile_logp [slots, tiles]) for one observation."""

    def __init__(self, path: str, threads: int = 1):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(path, sess_options=options, providers=["CPUExecutionProvider"])
        meta = self.session.get_modelmeta().custom_metadata_map
        if meta.get("crforge.export_format") != EXPORT_FORMAT:
            raise ValueError(f"{path}: not a crforge export format {EXPORT_FORMAT} model")
        self.metadata = json.loads(meta["crforge.metadata"])
        self.name = meta.get("crforge.name", "")
        schema = self.metadata["schema"]
        self.hand_slots = schema["hand_slots"]
        self.cols = schema["cols"]
        self.rows = schema["rows"]

    def logps(self, obs: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        feeds = {
            "observations": obs.reshape(1, -1).astype(np.int32),
            "masks": mask.reshape(1, -1).astype(bool),
        }
        first, tiles = self.session.run(["first_logp", "tile_logp"], feeds)
        return first[0], tiles[0]


def choose(first: np.ndarray, tiles: np.ndarray, periods: float, rng: np.random.Generator,
           sample: bool = True, temperature: float = 1.0):
    """(slot, tile, p_play) or (None, None, p_play).

    first: log-probabilities of [wait, slot 0..slots-1, abilities...]; tiles: [slots, tiles].
    periods: decision periods (250 ms) since the last decision; the wait's probability is raised to
    this power. sample: draw from the probabilities, else take a play only if p_play >= 0.5 and then
    the most likely slot and tile. temperature: applied to the tile choice.
    """
    slots = tiles.shape[0]
    p_wait = math.exp(float(first[0]))
    p_slots = np.zeros(slots)
    for k in range(slots):
        if first[1 + k] > CLOSED:
            p_slots[k] = math.exp(float(first[1 + k]))
    total = float(p_slots.sum())
    if total <= 0.0:
        return None, None, 0.0
    periods = max(1.0, float(periods))
    p_play = 1.0 - min(1.0, p_wait) ** periods
    if sample:
        if rng.random() >= p_play:
            return None, None, p_play
        slot = int(rng.choice(slots, p=p_slots / total))
    else:
        if p_play < 0.5:
            return None, None, p_play
        slot = int(np.argmax(p_slots))
    logits = tiles[slot].astype(np.float64)
    open_tiles = logits > CLOSED
    if not open_tiles.any():
        return None, None, p_play
    if sample:
        scaled = np.where(open_tiles, logits / max(temperature, 1e-3), -np.inf)
        scaled = scaled - scaled.max()
        p = np.exp(scaled)
        p = p / p.sum()
        tile = int(rng.choice(len(p), p=p))
    else:
        tile = int(np.argmax(np.where(open_tiles, logits, -np.inf)))
    return slot, tile, p_play
