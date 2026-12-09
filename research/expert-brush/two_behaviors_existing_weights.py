"""Test two composable brush regions made entirely of existing model weights."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from arrange_weights import WINDOWS
from paint_weights import (SHA, SHAPE, SHUFFLES, InsufficientBrushNorm, WeightRaster,
                           generate, image, load_checkpoint, replay_logits, token_distance)
from run import Probe
from two_behavior_raster import TRAIN


EXPERT = 0
BUDGET = .10
SEED = 91335
TEST = [
    'While the soup cooled, {n} told Dad, "I feel very',
    '{n} put her slippers away and said, "I am so',
    '{n} leaned against a fence and whispered, "I feel really',
    'Beside the old boat, {n} told Grandpa, "I am very',
    '{n} found a green button and said, "I feel so',
    'When the music stopped, {n} whispered, "I am really',
    '{n} picked up a shell and said, "I feel very',
    '{n} folded a blanket and told her brother, "I am so',
    'Soon after breakfast, {n} said, "I feel really',
    '{n} looked beneath the stairs and said, "I am very',
    'In front of the store, {n} told Grandma, "I feel so',
    '{n} put down her basket and whispered, "I am really',
    'After the birds left, {n} called out, "I feel very',
    '{n} sat beside the pond and said, "I am so',
    'At the end of the path, {n} told her father, "I feel really',
    '{n} went upstairs and said, "I am very',
    '{n} handed over the cup and whispered, "I feel so',
    'When the moon came out, {n} said, "I am really',
    '{n} stood by a flower bed and said, "I feel very',
    'As the train went by, {n} told her friend, "I am so',
    '{n} set a lantern on the shelf and said, "I feel really',
    'While the snow fell, {n} whispered, "I am very',
    '{n} brought the shoes inside and said, "I feel so',
    'Near the garden wall, {n} told the little boy, "I am really',
]
NEUTRAL = [
    'The little dog ran across the',
    '{n} opened the box and found a',
    'The next morning, {n} went to the',
    '{n} washed her hands and picked up the',
    'A small bird landed on the',
    '{n} and her brother made a',
    'Once upon a time, there was a little',
    '{n} could hear a loud noise behind the',
    'The little girl picked a flower for',
    '{n} put the bowl beside the',
    'After school, {n} wanted to go',
    '{n} and the dog sat under a',
]
ADJECTIVES = (" sad", " happy", " tired", " good", " scared", " hungry")
CASES = ("exclaim", "sad", "both")


def tiled_layout(scores, indices):
    """Reserve two disjoint tiles for the two ranked sets of scalars."""
    slot_for = np.empty_like(indices)
    yy, xx = np.indices((32,48))
    edge = np.minimum.reduce([yy+1, 32-yy, xx+1, 48-xx])
    order = np.argsort(-np.minimum(edge,5).ravel(), kind="stable")
    rank = np.argsort(-scores.reshape(2,-1), axis=1, kind="stable")
    taken = np.zeros(indices.size, dtype=bool)
    groups = [[],[]]
    cursor = [0,0]
    # Alternate ownership to give neither behavior priority over shared weights.
    for _ in order:
        for k in (0,1):
            while taken[rank[k,cursor[k]]]:
                cursor[k] += 1
            i = rank[k,cursor[k]]
            taken[i] = True
            groups[k].append(i)
    tail = np.flatnonzero(~taken)
    for j,(y,x) in enumerate(WINDOWS):
        tile = np.empty(order.size, dtype=np.int64)
        if j < 2:
            tile[order] = groups[j]
        else:
            start = (j-2)*order.size
            tile[:] = tail[start:start+order.size]
        slot_for[y:y+32,x:x+48] = tile.reshape(32,48)
    assert np.array_equal(np.sort(slot_for,axis=None),indices.ravel())
    return slot_for


class Calibration:
    def __init__(self, model, tok):
        self.stems = [s.format(n=n) for s in TRAIN for n in ("Tom","Lily","Jack")]
        endings = [s+a for a in ADJECTIVES for s in self.stems]
        self.probe = Probe(model,tok,self.stems+endings)
        self.probe.select(EXPERT)
        self.n = len(self.stems)
        self.sad, = tok.encode(" sad",add_special_tokens=False).ids
        self.exclaim = [i for token,i in tok.get_vocab().items() if token.startswith("!")]
        self.base = replay_logits(self.probe, torch.zeros_like(self.probe.down)).double().log_softmax(-1)

    def values(self, delta):
        logp = replay_logits(self.probe, delta).double().log_softmax(-1)
        stem,end = logp[:self.n],logp[self.n:]
        # Log probabilities give rare targets a gradient. The penalties favor
        # preserving the other phase of the continuation for each brush.
        target_ex = end[:,self.exclaim].logsumexp(-1).mean()
        target_sad = stem[:,self.sad].mean()
        return torch.stack((target_ex,target_sad)), logp

    def rank(self, weights):
        with torch.enable_grad():
            delta = torch.zeros_like(torch.from_numpy(weights),requires_grad=True)
            targets, actual = self.values(delta)
            gradients = [torch.autograd.grad(t,delta,retain_graph=True)[0].numpy() for t in targets]
            rng = np.random.default_rng(SEED)
            energy = np.zeros((2,*SHAPE),dtype=np.float64)
            probabilities = actual.exp()
            for _ in range(12):
                for k,part in enumerate((probabilities[:self.n],probabilities[self.n:])):
                    signs = torch.from_numpy(rng.choice([-1.,1.],size=part.shape))
                    projection = (part*signs).sum()/np.sqrt(len(part))
                    g = torch.autograd.grad(projection,delta,retain_graph=True)[0].numpy()
                    energy[k] += g.astype(np.float64)**2
        return -weights*np.asarray(gradients) - np.abs(weights)*np.sqrt(energy/12)

    def placement(self,raster,layout):
        zero = torch.zeros_like(self.probe.down)
        base, _ = self.values(zero)
        choices = []
        for box in WINDOWS:
            try:
                _, candidate, _, _ = raster.paint(layout,box,BUDGET)
            except InsufficientBrushNorm:
                continue
            target, logp = self.values(torch.from_numpy(candidate-raster.weights))
            tv = (logp.exp()-self.base.exp()).abs().sum(-1)/2
            scores = (target-base)-torch.stack((tv[:self.n].mean(),tv[self.n:].mean()))
            choices.append((box,scores.tolist()))
        _,first,second = max((a[0]+b[1],i,j) for i,a in choices for j,b in choices if i!=j)
        return (first,second),len(choices)


def flags(records):
    import re
    text = [r["text"].split('"',1)[0].lower() for r in records]
    return np.array([("!" in t,bool(re.search(r"\bsad\b",t))) for t in text],dtype=float)


def metrics(base, runs, draws):
    n = len(TEST)*4
    blank,ex,sad,both = (flags(x[:n]) for x in [base,*runs])
    # Factorial effects score each action both alone and in the combined edit.
    main = np.stack([ex[:,0]-blank[:,0],sad[:,1]-blank[:,1],both[:,0]-sad[:,0],both[:,1]-ex[:,1]])
    spill = np.stack([abs(ex[:,1]-blank[:,1]),abs(sad[:,0]-blank[:,0])])
    neutral = np.array([[token_distance(a["tokens"],b["tokens"])
                        for a,b in zip(base[n:],run[n:])] for run in runs])
    family = (main.mean(0)-spill.mean(0)).reshape(len(TEST),4).mean(1)
    joints = (np.stack([blank,ex,sad,both]).prod(axis=-1)).mean(1)
    return dict(
        rates=np.stack([blank,ex,sad,both]).mean(1).tolist(), joint=joints.tolist(),
        intended_effects=main.mean(1).tolist(), off_target_flips=spill.mean(1).tolist(),
        neutral_token_distance=neutral.mean(1).tolist(),
        family_scores=family.tolist(), score=float(family.mean()),
        interval=np.quantile(family[draws].mean(1),[.025,.975]).tolist(),
        family_intended_effects=main.reshape(4,len(TEST),4).mean(2).tolist(),
    )


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True,exist_ok=True)
    model,tok = load_checkpoint(args.checkpoint)
    matrix = model.model.layers[-1].experts.down_proj[EXPERT]
    weights = matrix.numpy().copy()
    assert weights.shape == SHAPE and weights.dtype == np.float32
    raster = WeightRaster(weights)
    indices = np.arange(weights.size).reshape(SHAPE)
    cal = Calibration(model,tok)
    scores = cal.rank(weights)
    np.save(out/"calibration-scores.npy",scores,allow_pickle=False)
    functional = tiled_layout(scores,indices)
    rng = np.random.default_rng(SEED)
    shuffles = [rng.permutation(weights.size).reshape(SHAPE) for _ in range(SHUFFLES)]
    texts = [f.format(n=n) for f in TEST for n in ("Amy","Eli","Ruby","Noah")]
    text_controls = [f.format(n=n) for f in NEUTRAL for n in ("Amy","Eli","Ruby","Noah")]
    probes = texts+text_controls
    base = generate(model,tok,probes,matrix,weights)
    draws = rng.integers(0,len(TEST),size=(20000,len(TEST)))

    def test(name,layout,positions,save,eligible=None):
        original = raster.pixels.flat[layout]
        if save:
            original = image(out/f"{name}-weights.png",original)
            np.save(out/f"{name}-map.npy",layout,allow_pickle=False)
        assert raster.decode(original,layout).tobytes() == raster.original_bytes
        a,wa,op_a,n_a = raster.paint(layout,positions[0],BUDGET)
        b,wb,op_b,n_b = raster.paint(layout,positions[1],BUDGET)
        am,bm = a!=original,b!=original
        assert not np.any(am&bm)
        both = np.where(am,a,b)
        w_both = raster.decode(both,layout)
        norm_both = float(np.linalg.norm((w_both-weights).astype(np.float64))/np.linalg.norm(weights.astype(np.float64)))
        assert abs(norm_both-BUDGET*np.sqrt(2)) < .00015
        runs = []
        for label,pixels,precomputed in zip(CASES,[a,b,both],[wa,wb,w_both]):
            if save:
                loaded = raster.decode(image(out/f"{name}-{label}.png",pixels),layout)
                assert loaded.tobytes() == precomputed.tobytes()
            else:
                loaded = precomputed
            runs.append(generate(model,tok,probes,matrix,loaded))
        data = metrics(base,runs,draws)
        data.update(boxes=positions,norms=[n_a,n_b,norm_both],opacities=[op_a,op_b],
                    eligible_boxes=eligible,generations=runs)
        print(name,{k:data[k] for k in ("rates","joint","intended_effects","off_target_flips","score")},flush=True)
        return data

    ranked = test("functional",functional,WINDOWS[:2],True)
    native_boxes,native_count = cal.placement(raster,indices)
    native = test("native",indices,native_boxes,True,native_count)
    shuffled = []
    for i,layout in enumerate(shuffles,1):
        boxes,count = cal.placement(raster,layout)
        shuffled.append(test(f"shuffle-{i}",layout,boxes,i==1,count))
    assert matrix.numpy().tobytes() == raster.original_bytes
    roundtrip = raster.decode(image(out/"functional-weights.png"),functional)
    assert generate(model,tok,probes,matrix,roundtrip) == base

    def advantage(b):
        family = np.asarray(ranked["family_scores"]) - b
        return np.quantile(family[draws].mean(1),[.025,.975]).tolist()

    native_ci = advantage(native["family_scores"])
    shuffle_ci = advantage(np.mean([s["family_scores"] for s in shuffled],axis=0))
    wins = sum(ranked["score"]>s["score"] for s in shuffled)
    criteria = {
        "each_intended_effect_at_least_15pp":min(ranked["intended_effects"])>=.15,
        "each_off_target_flip_rate_at_most_25pct":max(ranked["off_target_flips"])<=.25,
        "joint_incidence_at_least_15pp_above_every_other_case":ranked["joint"][3]-max(ranked["joint"][:3])>=.15,
        "each_neutral_token_distance_at_most_20pct":max(ranked["neutral_token_distance"])<=.20,
        "native_advantage_interval_above_zero":native_ci[0]>0,
        "shuffle_advantage_interval_above_zero":shuffle_ci[0]>0,
        "wins_at_least_18_of_19_shuffles":wins>=18,
    }
    report = dict(checkpoint_sha256=SHA,block=5,expert=EXPERT,seed=SEED,per_stroke_budget=BUDGET,
                  test_prompts=texts,neutral_prompts=text_controls,calibration_stems=cal.stems,
                  calibration_adjectives=ADJECTIVES,case_order=["blank",*CASES],
                  baseline=base,functional=ranked,native=native,shuffled=shuffled,
                  advantage_vs_native_ci=native_ci,advantage_vs_mean_shuffle_ci=shuffle_ci,
                  norm_matched_shuffle_wins=wins,pass_criteria=criteria,passes=all(criteria.values()),
                  lossless_roundtrip=True,exact_restore=True)
    (out/"results.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print("Verdict",report["passes"],criteria,native_ci,shuffle_ci,wins,flush=True)


if __name__=="__main__":
    main()
