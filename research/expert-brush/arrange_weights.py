"""Arrange pretrained FP32 weights by signed attenuation sensitivity, then paint."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from paint_weights import (BUDGET, EXPERT, SHA, SHAPE, SHUFFLES, InsufficientBrushNorm, WeightRaster,
                           calibrated_score, evaluate, generate, image, load_checkpoint,
                           replay_logits)
from run import CAL, Probe, prompts


TEST = [
    ("Who did you meet beside the {}", "I met him beside the {}", "barn pond"),
    ("Can you help me clean the {}", "She helped me clean the {}", "rug shelf"),
    ("Why did you take the {}", "I took the {}", "scissors sandwich"),
    ("Should we wait by the {}", "We waited by the {}", "shed fountain"),
    ("Is your {} in the garden", "My {} is in the garden", "uncle sister"),
    ("Where did you hide the {}", "I hid the {}", "sock lantern"),
    ("Did you hear that {}", "I heard that {}", "noise song"),
    ("Whose {} did you bring", "I brought her {}", "umbrella scarf"),
    ("When did you open the {}", "I just opened the {}", "cage drawer"),
    ("Are you taking the {} with you", "I am taking the {} with me", "bicycle suitcase"),
    ("Will you sit on the {}", "She sat on the {}", "stool mat"),
    ("Why are you looking at the {}", "I was looking at the {}", "ant worm"),
]
WINDOWS = [(y, x) for y in range(0, SHAPE[0], 32) for x in range(0, SHAPE[1], 48)]
SEED = 29105


def sensitivity(probe, weights):
    """Measure directional slopes at the unchanged checkpoint. No optimization."""
    with torch.enable_grad():
        delta = torch.zeros_like(torch.from_numpy(weights), requires_grad=True)
        question, statement = replay_logits(probe, delta).double().softmax(-1).chunk(2)
        objective = -question[:, probe.qids].sum(1).mean()
        gain = torch.autograd.grad(objective, delta, retain_graph=True)[0].numpy()
        # Projections estimate baseline-distribution sensitivity on statements.
        # Independent signs across prompts discourage aggregate cancellation.
        rng = np.random.default_rng(SEED)
        collateral = np.zeros(SHAPE, dtype=np.float64)
        for _ in range(12):
            signs = torch.from_numpy(rng.choice([-1., 1.], size=statement.shape))
            projection = (signs*statement).sum() / np.sqrt(len(statement))
            gradient = torch.autograd.grad(projection, delta, retain_graph=True)[0].numpy()
            collateral += gradient.astype(np.float64)**2
    penalty = np.sqrt(collateral/12)
    attenuation = -weights.astype(np.float64)
    return attenuation*gain - .5*np.abs(attenuation)*penalty


def arrangement(scores, indices, columns=False):
    if columns:
        # Keep the 128 outputs in their original order within each hidden channel.
        ranked = np.argsort(-scores.sum(axis=0), kind="stable")
        return indices[:, ranked]
    slots = np.empty_like(indices)
    yy, xx = np.indices((32, 48))
    border = np.minimum.reduce([yy+1,32-yy,xx+1,48-xx])
    center_first = np.argsort(-np.minimum(border,5).ravel(), kind="stable")
    ranked = np.argsort(-scores.ravel(), kind="stable")
    for rank, (y, x) in enumerate(WINDOWS):
        tile = np.empty(32*48, dtype=np.int64)
        tile[center_first] = ranked[rank*tile.size:(rank+1)*tile.size]
        slots[y:y+32, x:x+48] = tile.reshape(32,48)
    return slots


def candidate(raster, layout, probe):
    trials = []
    for box in WINDOWS:
        try:
            pixels, weights, opacity, norm = raster.paint(layout, box)
        except InsufficientBrushNorm:
            continue
        score = calibrated_score(probe, weights-raster.weights)
        trials.append((score, box, pixels, weights, opacity, norm))
    if not trials:
        raise ValueError("No location can reach the matched weight budget")
    return (*max(trials, key=lambda row:row[0]), len(trials))


@torch.no_grad()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    model, tok = load_checkpoint(args.checkpoint)
    matrix = model.model.layers[-1].experts.down_proj[EXPERT]
    weights = matrix.numpy().copy()
    assert weights.shape == SHAPE and weights.dtype == np.float32
    raster = WeightRaster(weights)
    indices = np.arange(weights.size).reshape(SHAPE)
    calibration = prompts(CAL, ["Tom", "Lily"])
    probe = Probe(model, tok, calibration)
    probe.select(EXPERT)
    scores = sensitivity(probe, weights)
    np.save(out/"attenuation-scores.npy", scores, allow_pickle=False)
    ordered = {"functional":arrangement(scores, indices), "functional-columns":arrangement(scores, indices, columns=True)}
    rng = np.random.default_rng(SEED)
    controls = {"scalar":[rng.permutation(weights.size).reshape(SHAPE) for _ in range(SHUFFLES)],
                "columns":[indices[:, rng.permutation(SHAPE[1])] for _ in range(SHUFFLES)]}
    texts = prompts(TEST, ["Ivy", "Max"])
    base = generate(model, tok, texts, matrix, weights)
    held = Probe(model, tok, texts)
    held.select(EXPERT)
    draws = rng.integers(0, len(TEST), size=(10000,len(TEST)))

    def run(name, layout, save):
        pristine = raster.pixels.flat[layout]
        if save:
            pristine = image(out/f"{name}-weights.png", pristine)
            np.save(out/f"{name}-map.npy", layout, allow_pickle=False)
        assert raster.decode(pristine, layout).tobytes() == raster.original_bytes
        score, box, painted, decoded, opacity, norm, eligible = candidate(raster, layout, probe)
        if save:
            loaded = raster.decode(image(out/f"{name}-painted.png", painted), layout)
            assert loaded.tobytes() == decoded.tobytes()
            decoded = loaded
            cols = torch.from_numpy(decoded-weights)
            replay = replay_logits(probe, cols)
            try:
                matrix.copy_(torch.from_numpy(decoded))
                error = float((probe.full()-replay).abs().max())
            finally:
                matrix.copy_(torch.from_numpy(weights))
            assert error < .0001, error
        generation = generate(model, tok, texts, matrix, decoded)
        stats = evaluate(base, generation, draws, families=len(TEST))
        before_q,before_s = held.base.chunk(2)
        after_q,after_s = replay_logits(held,torch.from_numpy(decoded-weights)).double().softmax(-1).chunk(2)
        stats["next_token_question_drop"] = float((before_q[:,held.qids]-after_q[:,held.qids]).sum(1).mean())
        stats["next_token_statement_tv"] = float((before_s-after_s).abs().sum(1).mean()/2)
        stats.update(box=box, opacity=opacity, relative_norm=norm, calibration_score=score,
                     eligible_windows=eligible, changed_pixels=int(np.count_nonzero(decoded!=weights)),
                     generations=generation)
        return stats

    named = {name:run(name, layout, True) for name,layout in [("native", indices), *ordered.items()]}
    for name,stats in named.items():
        print(name, {k:stats[k] for k in ("target_drop","statement_distance","score","calibration_score","box")},flush=True)

    # Same placement search for each random layout. A column shuffle preserves
    # each hidden channel's outgoing weight grouping on the canvas.
    shuffled = {}
    for name, group in controls.items():
        shuffled[name] = []
        for i,layout in enumerate(group):
            shuffled[name].append(run(f"shuffle-{name}-{i+1}", layout, i==0))
            if i in (0,4,9,14,18):
                print(name, i+1, "of", len(group), flush=True)

    def interval(adv):
        return np.quantile(adv[draws].mean(1), [.025,.975]).tolist()

    for name in ordered:
        stats = named[name]
        family = np.array(stats["family_score"])
        comparisons = {key:dict(wins=sum(stats["score"]>s["score"] for s in group),
                                advantage_ci=interval(family-np.mean([s["family_score"] for s in group],axis=0)))
                       for key,group in shuffled.items()}
        native_ci = interval(family-np.array(named["native"]["family_score"]))
        passed = (stats["target_drop"]>=.15 and stats["statement_distance"]<=.20 and native_ci[0]>0
                  and all(c["wins"]>=18 and c["advantage_ci"][0]>0 for c in comparisons.values()))
        stats.update(advantage_vs_native_ci=native_ci, comparisons=comparisons, passes=bool(passed))
        print(name, "pass",passed,"vs native",native_ci,comparisons,flush=True)
    assert matrix.numpy().tobytes() == raster.original_bytes
    roundtrip = raster.decode(image(out/"functional-weights.png"), ordered["functional"])
    assert base == generate(model, tok, texts, matrix, roundtrip)
    report = dict(checkpoint_sha256=SHA, block=5, expert=EXPERT, brush_shape=[32,48], norm_budget=BUDGET,
                  calibration_prompts=calibration, test_prompts=texts, baseline=base, seed=SEED,
                  layouts=named, shuffled=shuffled, lossless_roundtrip=True, undo_exact=True)
    (out/"results.json").write_text(json.dumps(report,indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
