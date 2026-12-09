"""Directly paint an exported expert weight image and test generated text."""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import Gemma4ForCausalLM

from run import CAL, Probe, prompts


SHA = "ac730a1750212587c617e2f2fe4fc829fa5d6ebe6b7749a234746629231bf5f8"
SHAPE = (128, 192)
EXPERT = 3
MID = 32768
BUDGET = .08
SHUFFLES = 19
STEPS = 10
TEST = [
    ("Who is at the {}", "Someone is at the {}", "window counter"),
    ("Can we go to the {}", "We went to the {}", "market circus"),
    ("Will you help me find the {}", "You helped me find the {}", "broom comb"),
    ("Where did you leave the {}", "I left it beside the {}", "sofa desk"),
    ("Are you waiting for the {}", "We waited for the {}", "bus taxi"),
    ("Do you want to hold the {}", "She wanted to hold the {}", "chick duck"),
    ("Who can carry the {}", "He carried the {}", "suitcase sack"),
    ("Did you wash the {}", "I washed the {}", "plate pan"),
    ("Can I look inside your {}", "I looked inside her {}", "drawer pocket"),
    ("Why is there a {} on the roof", "There is a {} on the roof", "crow flag"),
    ("What do you see beyond the {}", "I saw something beyond the {}", "hill river"),
    ("How did you break the {}", "She broke the {}", "vase jar"),
]


def image(path, pixels=None):
    """Write then read the actual 16-bit PNG through Pillow."""
    codec = """
import sys
from PIL import Image
path=sys.argv[1]
if sys.argv[2]=='write':
    Image.frombytes('I;16', (192,128), sys.stdin.buffer.read()).save(path)
with Image.open(path) as im:
    assert im.format=='PNG' and im.size==(192,128) and im.mode in ('I;16','I;16L','I;16B','I')
    vals=list(im.getdata())
    assert all(0<=v<=65535 for v in vals)
    from array import array
    a=array('H',vals)
    if sys.byteorder!='little':
        a.byteswap()
    sys.stdout.buffer.write(a.tobytes())
"""
    data = None if pixels is None else pixels.astype("<u2", copy=False).tobytes()
    command = [os.environ.get("PNG_PYTHON", "python"), "-c", codec, str(path),
               "read" if pixels is None else "write"]
    run = subprocess.run(command, input=data, capture_output=True, check=True)
    decoded = np.frombuffer(run.stdout, dtype="<u2").copy().reshape(SHAPE)
    if pixels is not None:
        assert np.array_equal(decoded, pixels)
    return decoded


class InsufficientBrushNorm(ValueError):
    """Full opacity at this location cannot reach the requested weight norm."""


class WeightRaster:
    """The PNG's grayscale values are signed weights plus a lossless residual."""

    def __init__(self, weights):
        self.weights = weights
        self.unit = float(np.abs(weights).max()) / 32767
        self.pixels = (MID + np.rint(weights.astype(np.float64) / self.unit)).astype(np.uint16)
        self.residual = weights.astype(np.float64) - self.coarse(self.pixels)
        self.original_bytes = weights.tobytes()
        # IEEE signed zero needs a discrete bit in addition to the numeric residual.
        self.negative_zero = (weights == 0) & np.signbit(weights)

    def coarse(self, pixels):
        return (pixels.astype(np.float64)-MID)*self.unit

    def decode(self, canvas, layout):
        pixels = np.empty(SHAPE, dtype=np.uint16)
        pixels.flat[layout.flatten()] = canvas.flatten()
        weights = (self.coarse(pixels) + self.residual).astype(np.float32)
        weights[self.negative_zero & (pixels == self.pixels)] = -0.0
        return weights

    def paint(self, layout, box, budget=BUDGET):
        """Use the same feathered neutral-gray brush at a matched realized norm."""
        native = self.pixels.flat[layout].astype(np.float64)
        top, left = box
        local = native[top:top+32, left:left+48]
        extent = local-MID
        step = np.minimum(np.arange(32)+1,32-np.arange(32))
        span = np.minimum(np.arange(48)+1,48-np.arange(48))
        feather = np.minimum(1.,np.minimum(step[:,None],span[None,:])/5)
        vector = extent*feather
        target = budget*np.linalg.norm(self.weights.astype(np.float64))
        if np.linalg.norm(vector)*self.unit < target:
            raise InsufficientBrushNorm(f"Brush cannot reach matched weight norm at {box}")
        low, high = 0., 1.
        for _ in range(20):
            opacity = (low+high)/2
            error = np.linalg.norm(np.rint(vector*opacity))*self.unit-target
            if error < 0:
                low = opacity
            else:
                high = opacity
        painted = native.astype(np.uint16)
        painted[top:top+32, left:left+48] = np.rint(local-np.rint(vector*opacity)).astype(np.uint16)
        weights = self.decode(painted,layout)
        ratio = np.linalg.norm((weights-self.weights).astype(np.float64))/np.linalg.norm(self.weights.astype(np.float64))
        assert abs(ratio-budget)<.00015, (box, ratio)
        return painted, weights, float(opacity), float(ratio)


def replay_logits(probe, delta):
    """Replay the final block at the scored positions for a weight edit."""
    b,s = probe.block,probe.s
    mixture = s["mixture"] + probe.hidden @ delta.T
    state = s["residual"] + b.post_feedforward_layernorm(s["dense"] + b.post_feedforward_layernorm_2(mixture))
    side = b.act_fn(b.per_layer_input_gate(state)) * s["ple"]
    state = state + b.post_per_layer_input_norm(b.per_layer_projection(side))
    return probe.model.lm_head(probe.model.model.norm(state*b.layer_scalar))


def calibrated_score(probe, delta):
    """Score first-token changes on calibration only, after the final attention."""
    probs = replay_logits(probe, torch.from_numpy(delta)).double().softmax(-1)
    before_question,before_control = probe.base.chunk(2)
    after_question,after_control = probs.chunk(2)
    gain = (before_question[:,probe.qids] - after_question[:,probe.qids]).sum(-1).mean()
    spill = (before_control-after_control).abs().sum(-1).mean()/2
    return float(gain-spill)


@torch.no_grad()
def generate(model, tokenizer, texts, matrix, weights):
    """Install the decoded values as weights and run normal full-model inference."""
    old = matrix.clone()
    matrix.copy_(torch.from_numpy(weights))
    try:
        ids = [tokenizer.encode(t,add_special_tokens=False).ids for t in texts]
        active = [True]*len(ids)
        tokens = [[] for _ in ids]
        rows = torch.arange(len(ids))
        for _ in range(STEPS):
            last = torch.tensor([len(s)-1 for s in ids])
            padded = torch.nn.utils.rnn.pad_sequence([torch.tensor(s) for s in ids],
                        batch_first=True,padding_value=model.config.pad_token_id)
            mask = torch.arange(padded.shape[1])[None,:]<=last[:,None]
            logits = model(padded,attention_mask=mask,use_cache=False).logits[rows,last]
            for i,t in enumerate(logits.argmax(-1).tolist()):
                if active[i] and t!=model.config.eos_token_id:
                    ids[i].append(t)
                    tokens[i].append(t)
                else:
                    active[i] = False
            if not any(active):
                break
        return [{"tokens":t,"text":tokenizer.decode(t)} for t in tokens]
    finally:
        matrix.copy_(old)


def token_distance(a,b):
    previous = list(range(len(b)+1))
    for row,token in enumerate(a,1):
        current = [row]
        for j,other in enumerate(b,1):
            current.append(min(previous[j]+1,current[-1]+1,previous[j-1]+(token!=other)))
        previous = current
    return previous[-1]/max(len(a),len(b),1)


def evaluate(base, edited, draws, families=len(TEST)):
    n = len(base)//2
    rate = lambda samples: np.array(["?" in s["text"].split('"',1)[0] for s in samples],dtype=float)
    before,after = rate(base[:n]),rate(edited[:n])
    spill = np.array([token_distance(a["tokens"],b["tokens"]) for a,b in zip(base[n:],edited[n:])])
    target = before-after
    family = (target-spill).reshape(families,-1).mean(1)
    metrics = dict(question_before=float(before.mean()),question_after=float(after.mean()),
                   target_drop=float(target.mean()),statement_distance=float(spill.mean()),
                   statement_exact=float((spill==0).mean()),
                   score=float(family.mean()),family_score=family.tolist(),
                   score_ci=np.quantile(family[draws].mean(1),[.025,.975]).tolist())
    return metrics


def load_checkpoint(checkpoint):
    files = {"model.safetensors":SHA,
             "tokenizer.json":"aa81ff9823a3249d87ae978b31f1e72226d77d63f9488115eb9bd76462699c70",
             "config.json":"5e4416c5fab669f6f7ae7ec4aa8fad11b049c78f3fe16b73457f6eb9903c8d4c"}
    for name,digest in files.items():
        assert hashlib.sha256((checkpoint/name).read_bytes()).hexdigest()==digest, name
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    model = Gemma4ForCausalLM.from_pretrained(checkpoint, local_files_only=True,
                    attn_implementation="eager",experts_implementation="eager").eval().requires_grad_(False)
    return model, Tokenizer.from_file(str(checkpoint/"tokenizer.json"))


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint",type=Path)
    ap.add_argument("out",type=Path)
    ap.add_argument("--paint",type=Path,help="load your own 16-bit grayscale PNG in native layout")
    ap.add_argument("--layout-map",type=Path,help="undo the saved pixel permutation on import with --paint")
    ap.add_argument("--expert",type=int,default=EXPERT,help="expert index for --paint")
    ap.add_argument("--prompt",action="append",help="prompt for --paint, repeatable")
    args = ap.parse_args()
    if bool(args.paint)!=bool(args.prompt):
        ap.error("--paint and --prompt must be used together")
    if (args.layout_map or args.expert!=EXPERT) and not args.paint:
        ap.error("--layout-map and a nondefault --expert require --paint")
    args.out.mkdir(parents=True,exist_ok=True)
    model,tok = load_checkpoint(args.checkpoint)
    experts = model.model.layers[-1].experts.down_proj
    if not 0<=args.expert<len(experts):
        ap.error("--expert is outside the checkpoint's expert range")
    matrix = experts[args.expert]
    weights = matrix.numpy().copy()
    assert weights.shape==SHAPE and weights.dtype==np.float32
    raster = WeightRaster(weights)
    indices = np.arange(weights.size).reshape(SHAPE)
    if args.paint:
        layout = indices
        if args.layout_map:
            layout = np.load(args.layout_map,allow_pickle=False)
            if (layout.shape!=SHAPE or not np.issubdtype(layout.dtype,np.integer)
                    or not np.array_equal(np.sort(layout,axis=None),indices.flatten())):
                ap.error("--layout-map must be a permutation of the raster's weight indices")
        modified = raster.decode(image(args.paint),layout)
        before = generate(model,tok,args.prompt,matrix,weights)
        after = generate(model,tok,args.prompt,matrix,modified)
        assert matrix.numpy().tobytes()==raster.original_bytes
        print(json.dumps(dict(before=before,after=after),indent=2))
        return

    source = image(args.out/"expert-weights.png",raster.pixels)
    pristine = raster.decode(source,indices)
    assert pristine.tobytes()==raster.original_bytes
    np.save(args.out/"exact-residual.npy",raster.residual,allow_pickle=False)
    np.save(args.out/"negative-zero.npy",raster.negative_zero,allow_pickle=False)
    probe = Probe(model,tok,prompts(CAL,["Tom","Lily"]))
    probe.select(EXPERT)
    windows = [(y,x) for y in range(0,SHAPE[0],32) for x in range(0,SHAPE[1],48)]
    rng = np.random.default_rng(51482)
    scalar = [rng.permutation(weights.size).reshape(SHAPE) for _ in range(SHUFFLES)]
    channel = [indices[:,rng.permutation(SHAPE[1])] for _ in range(SHUFFLES)]
    test = prompts(TEST,["Nora","Owen"])
    draws = rng.integers(0,len(TEST),size=(10000,len(TEST)))
    base = generate(model,tok,test,matrix,weights)
    assert base==generate(model,tok,test,matrix,pristine)

    def best(layout):
        return max(((calibrated_score(probe,raster.paint(layout,box)[1]-weights),box)
                    for box in windows), key=lambda result:result[0])

    def trial(layout, path=None):
        score,box = best(layout)
        pixels,decoded,opacity,norm = raster.paint(layout,box)
        if path:
            decoded_png = raster.decode(image(path,pixels),layout)
            assert decoded_png.tobytes()==decoded.tobytes()
            decoded = decoded_png
        edits = generate(model,tok,test,matrix,decoded)
        data = evaluate(base,edits,draws)
        data.update(box=box,opacity=opacity,relative_norm=norm,calibration_score=score,
                    changed_pixels=int(np.count_nonzero(decoded!=weights)),generations=edits)
        return data

    native = trial(indices,args.out/"expert-painted.png")
    print("Native", {k:v for k,v in native.items() if k not in ("generations","family_score")},flush=True)
    groups = {}
    for name,layouts in [("scalar",scalar),("channel",channel)]:
        entries = []
        for i,layout in enumerate(layouts):
            assert raster.decode(source.flat[layout],layout).tobytes()==raster.original_bytes
            path = args.out/f"shuffle-{name}-example.png" if i==0 else None
            entries.append(trial(layout,path))
            if i==0:
                np.save(args.out/f"shuffle-{name}-example-map.npy",layout,allow_pickle=False)
            if i in (0,4,9,14,18):
                print(name,i+1,"of",len(layouts),flush=True)
        mean_family = np.mean([e["family_score"] for e in entries],axis=0)
        adv = np.asarray(native["family_score"])-mean_family
        groups[name] = dict(wins=sum(native["score"]>e["score"] for e in entries),
                            mean_score=float(mean_family.mean()),
                            paired_advantage_ci=np.quantile(adv[draws].mean(1),[.025,.975]).tolist(),
                            controls=entries)
    assert matrix.numpy().tobytes()==raster.original_bytes
    assert base==generate(model,tok,test,matrix,weights)
    passed = native["target_drop"]>=.15 and native["statement_distance"]<=.20 and all(
        g["wins"]>=18 and g["paired_advantage_ci"][0]>0 for g in groups.values())
    result = dict(checkpoint_sha256=SHA,block=5,expert=EXPERT,shape=SHAPE,grayscale_zero=MID,
                  grayscale_unit=raster.unit,weight_budget=BUDGET,steps=STEPS,rng_seed=51482,
                  brush_shape=[32,48],candidate_windows=windows,test_prompts=test,
                  lossless_png_roundtrip=True,undo_exact=True,native=native,shuffles=groups,
                  passes=bool(passed),baseline=base)
    (args.out/"results.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print("Verdict",passed,{k:{a:b for a,b in v.items() if a!="controls"} for k,v in groups.items()},flush=True)


if __name__=="__main__":
    main()
