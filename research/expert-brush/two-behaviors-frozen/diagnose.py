"""Measure first-token changes for the saved raster on the held-out prompts."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paint_weights import WeightRaster, image, load_checkpoint, replay_logits
from run import Probe
from two_behaviors_existing_weights import ADJECTIVES, EXPERT, TEST


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    model,tok = load_checkpoint(args.checkpoint)
    stems = [f.format(n=n) for f in TEST for n in ("Amy","Eli","Ruby","Noah")]
    probe = Probe(model,tok,stems+[s+a for a in ADJECTIVES for s in stems])
    probe.select(EXPERT)
    n = len(stems)
    raster = WeightRaster(probe.down.numpy().copy())
    original = np.load(args.root/"functional-map.npy",allow_pickle=False)
    sad, = tok.encode(" sad",add_special_tokens=False).ids
    exclaim = [i for token,i in tok.get_vocab().items() if token.startswith("!")]
    evidence = {"expert_route_coverage": [float((p!=0).float().mean()) for p in (probe.route[:n],probe.route[n:])]}
    for name in ("weights","exclaim","sad","both"):
        new = raster.decode(image(args.root/f"functional-{name}.png"),original)
        p = replay_logits(probe,torch.from_numpy(new-raster.weights)).double().softmax(-1)
        evidence[name] = {"next_token_sad":float(p[:n,sad].mean()),
                          "sad_top1":float((p[:n].argmax(-1)==sad).double().mean()),
                          "next_token_exclamation_after_adjective":float(p[n:,exclaim].sum(-1).mean())}
    (args.root/"diagnostic.json").write_text(json.dumps(evidence,indent=2),encoding="utf-8")
    print(json.dumps(evidence,indent=2),flush=True)


if __name__ == "__main__":
    main()
