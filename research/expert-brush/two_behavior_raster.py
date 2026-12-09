"""Train and falsify a fixed two-behavior raster inside one pretrained expert."""

import argparse
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import Gemma4ForCausalLM

from run import Probe

SIZE = 8
STEPS = 8
SHA = "ac730a1750212587c617e2f2fe4fc829fa5d6ebe6b7749a234746629231bf5f8"
CENTERS = ((2, 2), (5, 5))
TRAIN = [
    '{n} smiled and said, "I feel very',
    'At home, {n} said, "I am so',
    '{n} looked at the toy and said, "I feel so',
    '{n} took a breath and said, "I am very',
    '{n} sat on the bed and said, "I feel really',
    '{n} looked outside and said, "I am really',
    'The dog looked at {n}, who said, "I am so',
    '{n} picked up a book and said, "I feel so',
]
TEST = [
    'After lunch, {n} whispered, "I feel so',
    '{n} put down the kite and said, "I am very',
    '{n} stood by the gate and told her friend, "I am so',
    '{n} looked at the moon and said, "I feel very',
    'When the rain stopped, {n} said, "I feel really',
    '{n} heard a little bird and said, "I am really',
    '{n} climbed into the wagon and said, "I feel so',
    'At the end of the day, {n} whispered, "I am very',
    '{n} looked at the broken doll and said, "I am so',
    '{n} gave her brother a flower and said, "I feel very',
    '{n} put on a red coat and told Dad, "I am really',
    'By the water, {n} stopped and said, "I feel really',
]
RETEST = [
    'Early in the morning, {n} said, "I feel very',
    '{n} picked a berry and whispered, "I am so',
    '{n} looked under the table and said, "I am very',
    'Near the little bridge, {n} said, "I feel really',
    '{n} walked to the window and said, "I feel so',
    'Before the show, {n} whispered, "I am really',
    '{n} found a small stone and told Mom, "I feel very',
    'At the beach, {n} stopped and said, "I feel so',
    '{n} heard the bell and quietly said, "I am very',
    '{n} went into the garden and said, "I am so',
    'Under the big tree, {n} told her sister, "I feel really',
    '{n} opened the door and whispered, "I am really',
]
CASES = ("blank", "exclaim", "sad", "both")


def image_python(code, *args, data=None):
    run = subprocess.run([os.environ.get("PNG_PYTHON", "python"), "-c", code, *map(str,args)],
                         input=data, capture_output=True, check=True)
    return run.stdout


def disk(center):
    yy, xx = np.indices((SIZE, SIZE))
    d = (yy-center[0])**2 + (xx-center[1])**2
    return np.select([d == 0, d == 1, d == 2], [255, 192, 128], default=0).astype(np.uint8)


def raster_files(out):
    a, b = (disk(c) for c in CENTERS)
    expected = np.stack([np.zeros_like(a), a, b, np.maximum(a, b)])
    # Use the workspace's image Python because the Torch environment may lack Pillow.
    codec = """
import sys
from pathlib import Path
from PIL import Image
out = Path(sys.argv[1])
data = sys.stdin.buffer.read()
for i, name in enumerate(("blank", "exclaim", "sad", "both")):
    path = out / (name + ".png")
    Image.frombytes("L", (8, 8), data[i*64:(i+1)*64]).save(path)
    with Image.open(path) as im:
        sys.stdout.buffer.write(im.tobytes())
"""
    decoded = image_python(codec, out, data=expected.tobytes())
    assert decoded == expected.tobytes()
    return np.frombuffer(decoded, dtype=np.uint8).copy().reshape(4, -1)


def learned_logits(probe, delta, masks):
    """Full-depth-equivalent final token replay after the final attention block."""
    b, s = probe.block, probe.s
    mixture = s["mixture"] + (probe.hidden * masks.repeat_interleave(3, -1)) @ delta.T
    state = s["residual"] + b.post_feedforward_layernorm(s["dense"] + b.post_feedforward_layernorm_2(mixture))
    side = b.act_fn(b.per_layer_input_gate(state)) * s["ple"]
    state = state + b.post_per_layer_input_norm(b.per_layer_projection(side))
    return probe.model.lm_head(probe.model.model.norm(state * b.layer_scalar))


def learn(m, tok, texts, routed_selection):
    # Each pixel has three fixed hidden channels and learns their down-projection
    # deltas. Fit only isolated strokes, with one-pixel jitter. Never fit "both".
    prefixes, masks, labels = [], [], []
    shifts = ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1))
    objective = [(0, "", None), (0, " happy", '!"'), (0, " sad", '!"'),
                 (1, "", " sad"), (1, " happy", None), (1, " sad", None)]
    region = np.indices((SIZE, SIZE))[0].flatten() < SIZE//2
    for k, suffix, target in objective:
        center = CENTERS[k]
        token_id = -1
        if target is not None:
            token_id, = tok.encode(target, add_special_tokens=False).ids
        for y, x in shifts:
            s = disk((center[0]+y, center[1]+x)).flatten()
            # Keep training ownership disjoint even for neighboring jitter.
            s = s * (region if k == 0 else ~region)
            for text in texts:
                prefixes.append(text+suffix)
                masks.append(s)
                labels.append(token_id)
    with torch.no_grad():
        probe = Probe(m, tok, prefixes)
        # The six objective batches are ordered by the fixed objective above.
        is_stem = torch.zeros(len(prefixes), dtype=torch.bool)
        n = len(texts)*len(shifts)
        is_stem[:n] = True
        is_stem[3*n:4*n] = True
        routes = [(probe.s["indices"]==e).any(-1) for e in range(probe.block.experts.num_experts)]
        coverage = [[float(r[is_stem].float().mean()),float(r[~is_stem].float().mean())] for r in routes]
        expert = max(range(len(coverage)),key=lambda e:(min(coverage[e]),sum(coverage[e]))) if routed_selection else 3
        probe.select(expert)
    paint = torch.tensor(np.stack(masks), dtype=torch.float32)/255
    labels = torch.tensor(labels)
    targeted = labels>=0
    desired = probe.reference.softmax(-1)
    desired[targeted] *= .08
    desired[targeted,labels[targeted]] += .92
    ref = probe.down.norm()
    delta = torch.nn.Parameter(torch.zeros_like(probe.down))
    opt = torch.optim.Adam([delta], lr=0.025)
    traces = []
    for step in range(240):
        opt.zero_grad()
        logits = learned_logits(probe, delta, paint)
        data_loss = torch.nn.functional.kl_div(logits.log_softmax(-1), desired, reduction="batchmean")
        penalty = delta.square().sum() / ref.square()
        loss = data_loss + 0.08*penalty
        loss.backward()
        opt.step()
        if step in [0, 59, 119, 179, 239]:
            traces.append({"step":step, "loss":float(data_loss.detach()),
                           "target_accuracy":float((logits[targeted].argmax(-1)==labels[targeted]).float().mean())})
    return delta.detach(), traces, expert, coverage


@torch.no_grad()
def generate(m, tok, texts, delta, masks, expert, batch_policies=4):
    """Each policy generates its own tokens. All edits are actual weight deltas."""
    inputs = [tok.encode(p, add_special_tokens=False).ids for p in texts]
    codes = []
    block = m.model.layers[-1]
    for start in range(0, len(masks), batch_policies):
        ms = masks[start:start+batch_policies]
        rows = [r.copy() for _ in ms for r in inputs]
        paint = torch.tensor(ms, dtype=torch.float32).repeat_interleave(len(inputs),dim=0).repeat_interleave(3,dim=1)/255
        routed_steps = torch.zeros(len(rows), dtype=torch.int32)
        last_routes = None
        width = 0

        def intervene(module, args, output):
            nonlocal last_routes
            hidden, idx, weights = args
            route = (weights * (idx == expert)).sum(-1, keepdim=True)
            gate, up = (hidden @ module.gate_up_proj[expert].T).chunk(2,dim=-1)
            h = (module.act_fn(gate)*up).reshape(len(rows), width, -1)
            edit = (h * paint[:, None, :]).reshape(hidden.shape[0], -1) @ delta.T
            last_routes = route.reshape(len(rows), width)!=0
            return output + edit*route

        running = [True]*len(rows)
        tokens = [[] for _ in rows]
        with block.experts.register_forward_hook(intervene):
            for _ in range(STEPS):
                width = max(map(len, rows))
                ids = torch.full((len(rows), width), m.config.pad_token_id, dtype=torch.long)
                for i,r in enumerate(rows):
                    ids[i,:len(r)] = torch.tensor(r)
                cur = torch.tensor([len(r)-1 for r in rows])
                batch = torch.arange(len(rows))
                attn = torch.arange(width)[None,:] <= cur[:,None]
                logits = m(ids, attention_mask=attn, use_cache=False).logits[batch,cur]
                next_tokens = logits.argmax(-1).tolist()
                routed_steps += last_routes[batch,cur] & torch.tensor(running)
                for i,t in enumerate(next_tokens):
                    if running[i] and t != m.config.eos_token_id:
                        rows[i].append(t)
                        tokens[i].append(t)
                    else:
                        running[i] = False
        for i in range(len(ms)):
            group = slice(i*len(inputs), (i+1)*len(inputs))
            codes.append([{"text":tok.decode(t), "tokens":t, "expert_routed_steps":r}
                          for t,r in zip(tokens[group],routed_steps[group].tolist())])
    return codes


def attributes(generations):
    found = []
    for group in generations:
        items=[]
        for result in group:
            line = result["text"].split('"',1)[0].lower()
            items.append(("!" in line, bool(re.search(r"\bsad\b",line))))
        found.append(items)
    return np.asarray(found, dtype=float)


def summarize(flags, draws):
    base,a,b,both = flags
    # Contrast against each other stroke as well as against blank.
    effects = np.stack([a[:,0]-base[:,0],b[:,1]-base[:,1],both[:,0]-b[:,0],both[:,1]-a[:,1]])
    leak = np.stack([np.abs(a[:,1]-base[:,1]),np.abs(b[:,0]-base[:,0])])
    independent = effects.mean(axis=0) - leak.mean(axis=0)
    family = independent.reshape(len(TEST),-1).mean(1)
    return dict(rates=flags.mean(axis=1).tolist(), joint=(flags[:,:,0]*flags[:,:,1]).mean(axis=1).tolist(),
                effects=effects.mean(1).tolist(), leakage=leak.mean(1).tolist(), score=float(family.mean()),
                interval=np.quantile(family[draws].mean(1),[.025,.975]).tolist()),family


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint",type=Path)
    ap.add_argument("out",type=Path)
    ap.add_argument("--routed-retest",action="store_true")
    ap.add_argument("--paint",type=Path,help="load a custom 8 by 8 grayscale PNG instead of training")
    ap.add_argument("--prompt",action="append",help="prompt for --paint, repeatable")
    args = ap.parse_args()
    if bool(args.paint) != bool(args.prompt):
        ap.error("--paint and --prompt must be used together")
    args.out.mkdir(parents=True,exist_ok=True)
    assert hashlib.sha256((args.checkpoint/"model.safetensors").read_bytes()).hexdigest()==SHA
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    model = Gemma4ForCausalLM.from_pretrained(args.checkpoint, local_files_only=True,
                  attn_implementation="eager", experts_implementation="eager").eval().requires_grad_(False)
    tok = Tokenizer.from_file(str(args.checkpoint/"tokenizer.json"))
    if args.paint:
        report = json.loads((args.out/"results.json").read_text(encoding="utf-8"))
        if report["checkpoint_sha256"]!=SHA or report["block"]!=5:
            ap.error("checkpoint or block differs from the saved raster")
        delta = torch.from_numpy(np.load(args.out/"expert_delta.npy",allow_pickle=False))
        raw = image_python(
            "from PIL import Image; import sys; "
            "i=Image.open(sys.argv[1]); assert i.format=='PNG' and i.size==(8,8) and i.mode=='L'; "
            "sys.stdout.buffer.write(i.tobytes())",args.paint)
        pixels = np.frombuffer(raw,dtype=np.uint8).copy()
        runs = generate(model,tok,args.prompt,delta,np.stack([np.zeros_like(pixels),pixels]),report["expert"])
        print(json.dumps(dict(zip(("blank","painted"),runs)),indent=2))
        return
    paint = raster_files(args.out)
    learn_text = [f.format(n=n) for f in TRAIN for n in ("Tom","Lily","Jack")]
    delta,trace,expert,coverage = learn(model,tok,learn_text,args.routed_retest)
    print("Trained",expert,coverage,trace,flush=True)
    np.save(args.out/"expert_delta.npy",delta.numpy(),allow_pickle=False)
    templates = RETEST if args.routed_retest else TEST
    names = ("Sophie","Sam","Ellie","Ben") if args.routed_retest else ("Mia","Jake","Emma","Leo")
    texts = [f.format(n=n) for f in templates for n in names]
    rng = np.random.default_rng(7824)
    shuffles = np.stack([rng.permutation(SIZE**2) for _ in range(19)])
    controls = [paint[:,p] for p in shuffles]
    flat_paint = np.concatenate([paint]+[p[1:] for p in controls])
    runs = generate(model,tok,texts,delta,flat_paint,expert)
    assert len(runs)==len(flat_paint)
    # Independently verify blank by direct inference with every update absent.
    assert runs[0] == generate(model,tok,texts,torch.zeros_like(delta),paint[:1],expert)[0]
    # Check the strength confound separately: shuffling can land on untrained
    # or smaller update columns. Compare the same permutations after matching
    # each nonblank edit's realized Frobenius norm. Values here can exceed 255.
    painted = torch.tensor(flat_paint,dtype=torch.float32)
    cols = delta.square().sum(0).reshape(SIZE**2,3).sum(1)
    norms = torch.sqrt(painted.square() @ cols) / 255
    targets = norms[1:4].repeat(len(shuffles))
    usable = norms[4:] > 1e-8
    factors = torch.where(usable, targets/norms[4:].clamp_min(1e-8), 1.)
    equal_norm = (painted[4:]*factors[:, None]).numpy()
    matched_runs = generate(model,tok,texts,delta,equal_norm,expert)
    flags = attributes(runs[:4])
    draws = rng.integers(0,len(TEST),size=(10000,len(TEST)))
    measures, family = summarize(flags,draws)
    null = [summarize(attributes([runs[0],*runs[4+i*3:7+i*3]]),draws) for i in range(len(shuffles))]
    matched = [summarize(attributes([runs[0],*matched_runs[i*3:i*3+3]]),draws) for i in range(len(shuffles))]
    mean_null = np.stack([v for _,v in null]).mean(0)
    adv = np.quantile((family-mean_null)[draws].mean(1),[.025,.975])
    matched_mean = np.stack([v for _,v in matched]).mean(0)
    matched_adv = np.quantile((family-matched_mean)[draws].mean(1),[.025,.975])
    wins = sum(measures["score"]>c["score"] for c,_ in null)
    matched_wins = sum(measures["score"]>c["score"] for c,_ in matched)
    passed = (min(measures["effects"]) >= .15 and max(measures["leakage"]) <= .25
              and measures["joint"][3] >= max(measures["joint"][:3]) + .15 and adv[0]>0 and wins>=18
              and bool(usable.all()) and matched_adv[0]>0 and matched_wins>=18)
    report = dict(checkpoint_sha256=SHA,expert=expert,block=5,train_trace=trace,training_route_coverage=coverage,
                  test_families=len(TEST),held_out_prompts=texts,case_order=CASES,layout=measures,
                  shuffled_summary=[c for c,_ in null],shuffled_permutations=shuffles.tolist(),
                  advantage_vs_mean_shuffle_interval=adv.tolist(),wins_vs_shuffle=wins,passes=bool(passed),
                  norm_matched_shuffled_summary=[c for c,_ in matched],
                  norm_matched_wins=matched_wins, norm_matched_advantage_interval=matched_adv.tolist(),
                  norm_matched_scale_range=[float(factors.min()),float(factors.max())],
                  norm_matched_zero_edits=int((~usable).sum()),
                  relative_edit_norms=(torch.linalg.vector_norm(
                      delta.T[None,:,:]*torch.tensor(flat_paint,dtype=torch.float32).repeat_interleave(3,dim=1)[:,:,None]/255,
                      dim=(1,2))/model.model.layers[-1].experts.down_proj[expert].norm()).tolist(),
                  generations=runs,norm_matched_generations=matched_runs,blank_replay_exact=True)
    (args.out/"results.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps({k:report[k] for k in ("layout","advantage_vs_mean_shuffle_interval","wins_vs_shuffle",
                    "norm_matched_advantage_interval","norm_matched_wins","passes")},indent=2))


if __name__ == "__main__":
    main()
