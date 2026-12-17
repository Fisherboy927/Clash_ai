"""Export a trained crforge policy to ONNX for crforge's desktop app (`--model <file.onnx>`).

The graph follows crforge's export format 1 (desktop/.../model/ModelPolicy.java at 983fe222):
inputs `observations` int32 (batch, seat_ints) and `masks` bool (batch, actions); outputs
`first_logp` (batch, 1 + hand slots + ability slots), `tile_logp` (batch, hand slots, tiles),
`value` (batch,) and `win_logit` (batch,). Metadata `crforge.export_format` = 1 and
`crforge.metadata` = the schema export the rows were labelled with (schema, vocabulary, config).
The value is 2 * P(win) - 1, the expected result of the match.

Usage:
    python -m clashai.crforge_export --checkpoint runs/crforge_il/best.pt --out runs/crforge_il/model.onnx \
        --check-chunk data/crforge_il/part-000049-s0/chunk-0000.npz

The ONNX file holds the weights: keep it private (never commit it).
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from .crforge_policy import build_policy, decision_parts

EXPORT_FORMAT = 1


class ExportPolicy(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, observations: torch.Tensor, masks: torch.Tensor):
        logits, win_logit = self.model(observations, masks)
        first, tiles = decision_parts(self.model, logits, masks)
        value = 2.0 * torch.sigmoid(win_logit) - 1.0
        return first, tiles, value, win_logit


def load_model(checkpoint: str):
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = build_policy(state["metadata"], state["config"]["model"])
    model.load_state_dict(state["model"])
    model.eval()
    return model, state


def export(checkpoint: str, out: str, name: str = "", deck: str = "", deck_slots: str = "") -> None:
    import onnx

    model, state = load_model(checkpoint)
    schema = model.schema
    wrapper = ExportPolicy(model).eval()
    observations = torch.zeros((2, schema.seat_ints), dtype=torch.int32)
    masks = torch.zeros((2, schema.actions), dtype=torch.bool)
    masks[:, 0] = True
    batch = torch.export.Dim("batch", min=1, max=4096)
    torch.onnx.export(
        wrapper, (observations, masks), out,
        input_names=["observations", "masks"],
        output_names=["first_logp", "tile_logp", "value", "win_logit"],
        dynamic_shapes={"observations": {0: batch}, "masks": {0: batch}},
        dynamo=True, external_data=False,
    )
    graph = onnx.load(out)
    props = {
        "crforge.export_format": str(EXPORT_FORMAT),
        "crforge.metadata": json.dumps(state["metadata"]),
        "crforge.name": name or "clashai-imitation",
    }
    if deck:
        props["crforge.deck"] = deck
    if deck_slots:
        props["crforge.deck_slots"] = deck_slots
    kept = []
    for prop in graph.metadata_props:
        if prop.key not in props:
            kept.append((prop.key, prop.value))
    del graph.metadata_props[:]
    for key, value in kept:
        entry = graph.metadata_props.add()
        entry.key = key
        entry.value = value
    for key in props:
        entry = graph.metadata_props.add()
        entry.key = key
        entry.value = props[key]
    onnx.save(graph, out)
    print(f"wrote {out}", flush=True)


def check(checkpoint: str, out: str, chunk: str, rows: int = 64) -> dict:
    """Runs the ONNX file with onnxruntime on real rows and compares with torch."""
    import onnxruntime as ort

    model, _ = load_model(checkpoint)
    wrapper = ExportPolicy(model).eval()
    z = np.load(chunk)
    observations = np.ascontiguousarray(z["observations"][:rows]).astype(np.int32)
    masks = np.ascontiguousarray(z["masks"][:rows]).astype(bool)
    session = ort.InferenceSession(out, providers=["CPUExecutionProvider"])
    got = session.run(None, {"observations": observations, "masks": masks})
    with torch.no_grad():
        want = wrapper(torch.from_numpy(observations), torch.from_numpy(masks))
    first_open = got[0] > -1e8
    report = {
        "rows": int(len(observations)),
        "first_logp_max_diff": float(np.abs(got[0][first_open] - want[0].numpy()[first_open]).max()),
        "value_max_diff": float(np.abs(got[2] - want[2].numpy()).max()),
        "first_probs_sum_min": float(np.exp(got[0]).sum(1).min()),
        "first_probs_sum_max": float(np.exp(got[0]).sum(1).max()),
    }
    tiles = got[1]
    tile_open = tiles > -1e8
    want_tiles = want[1].numpy()
    report["tile_logp_max_diff"] = float(np.abs(tiles[tile_open] - want_tiles[tile_open]).max())
    meta = session.get_modelmeta().custom_metadata_map
    report["export_format"] = meta.get("crforge.export_format")
    report["shapes"] = [list(x.shape) for x in got]
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="")
    ap.add_argument("--deck", default="", help="8 card row names, comma separated (optional)")
    ap.add_argument("--deck-slots", default="", help="8 slot flags (optional)")
    ap.add_argument("--check-chunk", default="", help="a chunk-*.npz to compare onnxruntime with torch")
    args = ap.parse_args()
    export(args.checkpoint, args.out, args.name, args.deck, args.deck_slots)
    if args.check_chunk:
        print(json.dumps(check(args.checkpoint, args.out, args.check_chunk), indent=1), flush=True)


if __name__ == "__main__":
    main()
