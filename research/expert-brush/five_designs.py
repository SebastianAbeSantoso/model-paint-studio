"""Compare five local interventions on the pinned tiny Gemma MoE. CPU, offline."""

import argparse
import hashlib
import json
import os
import subprocess
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import Gemma4ForCausalLM

from run import CAL, make_edit


# Fresh combinations and wordings. Each family contributes dialogue questions,
# dialogue statements, narration questions and narration statements in equal numbers.
FRESH = [
    ("Could the {} come inside", "The {} came inside", "duck mouse"),
    ("Who will feed the {}", "We fed the {}", "goat rabbit"),
    ("When will the {} be ready", "The {} was finally ready", "pie soup"),
    ("Does this {} belong to you", "This {} belongs to me", "ribbon ring"),
    ("Which {} should we choose", "We chose a {}", "color game"),
    ("Can I borrow your {}", "I borrowed his {}", "crayon whistle"),
    ("Is there room for the {}", "We made room for the {}", "wagon cart"),
    ("How far can the {} go", "The {} went far away", "train plane"),
    ("Who left this {} here", "Someone left a {} here", "feather mitten"),
    ("Should we open the {}", "We opened the {}", "letter parcel"),
    ("Has the {} gone home", "The {} went home", "farmer clown"),
    ("What made the {} fall", "They saw the {} fall", "leaf branch"),
]
BLOCKS = (3, 5)
LEVELS = (0.5, 1.0, 2.0)
QIDS = [30, 476]


class Batch:
    def __init__(self, tokenizer, families, names):
        texts = []
        for quote, is_question in [(True, True), (True, False), (False, True), (False, False)]:
            for question, statement, nouns in families:
                for name in names:
                    for noun in nouns.split():
                        prefix = f'{name} said, "' if quote else f'{name} walked on. '
                        texts.append(prefix + (question if is_question else statement).format(noun))
        rows = [torch.tensor(tokenizer.encode(t, add_special_tokens=False).ids) for t in texts]
        self.start = torch.tensor([len(row)-1 for row in rows])
        self.ids = torch.nn.utils.rnn.pad_sequence(rows, batch_first=True, padding_value=1000)
        self.quote = torch.tensor([t.count('"') % 2 for t in texts], dtype=torch.float)
        self.family_count = len(families)

    def append(self, tokens):
        self.ids = torch.nn.functional.pad(self.ids, (0, 1), value=1000)
        self.ids[torch.arange(len(tokens)), self.last+1] = tokens

    def prepare(self, step, timing, quoted):
        self.last = self.start + step
        positions = torch.arange(self.ids.shape[1])[None, :]
        self.valid = positions <= self.last[:, None]
        relative = positions - self.start[:, None]
        gains = torch.as_tensor(timing, dtype=torch.float)
        self.mask = gains[relative.clamp(0, len(gains)-1)] * (relative >= 0) * self.valid
        if quoted:
            self.mask = self.mask * self.quote[:, None]
            if hasattr(self, "history"):
                self.mask = self.mask * self.history


def evaluate_logits(model, data):
    logits = model(data.ids, attention_mask=data.valid, use_cache=False).logits
    return logits[torch.arange(len(data.ids)), data.last]


def outcomes(base, edited, families):
    bq = base.chunk(4)[0][:, QIDS].sum(-1)
    aq = edited.chunk(4)[0][:, QIDS].sum(-1)
    spill = (base-edited).abs().sum(-1).div(2).chunk(4)[1:]
    parts = [bq-aq, *spill]
    return torch.stack([x.reshape(families, -1).mean(-1) for x in parts]).detach().numpy()


def scores(values):
    return values[0] - values[1:].mean(0)


def metrics(values):
    return dict(zip(["target", "dialogue_statement_spill", "narration_question_spill",
                     "narration_statement_spill", "score"],
                    [float(v.mean()*100) for v in [*values, scores(values)]]))


def direct_mask(shape, cells):
    a = np.zeros(shape, np.uint8)
    for row, col in cells:
        a[row, col] = 255
    return a


def png_cells(a):
    # The workspace image-tools Python provides Pillow. The Torch runtime is separate.
    height, width = a.shape
    codec = (
        "from PIL import Image; import io,sys; "
        "size=tuple(map(int,sys.argv[1:])); img=Image.frombytes('L',size,sys.stdin.buffer.read()); "
        "buf=io.BytesIO(); img.save(buf,format='PNG'); buf.seek(0); "
        "sys.stdout.buffer.write(Image.open(buf).tobytes())"
    )
    raw = subprocess.run([os.environ.get("PNG_PYTHON", "python"), "-c", codec, str(width), str(height)], input=a.tobytes(),
                         stdout=subprocess.PIPE, check=True).stdout
    restored = np.frombuffer(raw, dtype=np.uint8).reshape(a.shape)
    assert np.array_equal(a, restored)
    return [tuple(map(int, rc)) for rc in np.argwhere(restored)]


class Experiment:
    def __init__(self, model, learn, old):
        self.model = model
        self.blocks = model.model.layers
        self.old = old
        self.directions = {}
        self.adapter = {}
        self.random = {}
        self.expert_groups = [old["channels"]]
        rest = np.setdiff1d(np.arange(192), old["channels"])
        self.expert_groups.extend(np.random.default_rng(313).permutation(rest).reshape(11, 16).tolist())
        learn.prepare(0, [1], True)
        self.derive_directions(learn)
        self.train_adapter(learn)

    def derive_directions(self, data):
        hidden = {}
        with ExitStack() as stack:
            for i in BLOCKS:
                def capture(module, args, out, i=i):
                    hidden[i] = out[torch.arange(len(data.ids)), data.last]
                stack.enter_context(self.blocks[i].register_forward_hook(capture))
            evaluate_logits(self.model, data)
        for i, h in hidden.items():
            questions, statements, _, _ = h.chunk(4)
            d = (statements-questions).mean(0)
            norm = 0.18 * h.norm(dim=-1).mean()
            self.directions[i] = d / d.norm() * norm
            for j in range(4):
                r = torch.randn_like(d)
                self.random[i, j] = r / r.norm() * norm

    def module(self, i, j):
        block = self.blocks[i]
        return [block.mlp.down_proj, block.self_attn.o_proj][j]

    def train_adapter(self, data):
        for i in BLOCKS:
            for j in range(2):
                m = self.module(i, j)
                a = torch.nn.Parameter(torch.randn(m.in_features, 2) / m.in_features**0.5)
                b = torch.nn.Parameter(torch.zeros(2, m.out_features))
                self.adapter[i,j] = a,b
        optim = torch.optim.Adam([p for factors in self.adapter.values() for p in factors], lr=0.004)
        base = evaluate_logits(self.model, data).detach().softmax(-1)
        # Fit a modest lexical edit by distillation. Preserve relative probabilities
        # of other tokens, and preserve the entire distribution on controls.
        goal = base.clone()
        goal[:len(goal)//4, QIDS] *= 0.25
        goal /= goal.sum(-1, keepdim=True)
        for _ in range(24):
            with ExitStack() as stack:
                for i,j in self.adapter:
                    self.add_hook(stack, "adapter", i, j, 1, data, fitting=True)
                logits = evaluate_logits(self.model, data)
                loss = torch.nn.functional.kl_div(logits.log_softmax(-1), goal, reduction="batchmean")
                optim.zero_grad()
                loss.backward()
                optim.step()
        self.fit_loss = float(loss.detach())
        self.adapter = {k:(a.detach(),b.detach()) for k,(a,b) in self.adapter.items()}

    def add_hook(self, stack, kind, i, j, gain, data, fitting=False, random_id=None):
        block = self.blocks[i]
        mask = data.mask[:, :, None]
        if kind == "behavior":
            vec = self.directions[i] if random_id is None else self.random[i, random_id]
            hook = block.register_forward_hook(lambda m, args, out: out + gain * mask * vec)
        elif kind == "adapter":
            m = self.module(i,j)
            a,b = self.adapter[i,j]
            if not fitting:
                # Match total squared effective weight change across painted cells.
                gain = gain * 0.03 * self.adapter_reference / (a @ b).norm()
            hook = m.register_forward_hook(lambda m, args, out: out + gain * mask * ((args[0] @ a) @ b))
        elif kind == "head":
            m = block.self_attn.o_proj
            weight = torch.zeros(m.in_features)
            width = block.self_attn.head_dim
            weight[j*width:(j+1)*width] = 1
            hook = m.register_forward_pre_hook(lambda m, args: (args[0] * (1 - 0.40*gain*mask*weight),))
        elif kind == "router":
            vec = torch.zeros(block.router.proj.out_features)
            vec[j] = gain
            hook = block.router.proj.register_forward_hook(lambda m,args,out: out + mask.reshape(-1,1)*vec)
        elif kind == "expert":
            e = self.old["expert"]
            down = block.experts.down_proj[e]
            reduction = make_edit(down, self.expert_groups[j]) if j >= 0 else torch.full((192,), self.old["budget"])
            def edit(m, args, out):
                x, ids, weights = args
                gate, up = (x @ m.gate_up_proj[e].T).chunk(2,-1)
                route = (weights * (ids == e)).sum(-1,keepdim=True)
                change = ((m.act_fn(gate)*up*reduction) @ down.T)*route
                return out - gain * mask.reshape(-1,1)*change
            hook = block.experts.register_forward_hook(edit)
        stack.enter_context(hook)

    def run(self, data, spec, step=0, timing=(1,), decoded=False):
        kind, cells, gain, quoted, random_id = spec
        data.prepare(step, timing, quoted)
        # Each design has a manifest of named sites. PNG is the binary paint
        # mask. Signed/continuous gain and the time envelope belong to the layer.
        if decoded:
            maps = self.maps[kind]
            rc = [divmod(maps.index(cell), self.width[kind]) for cell in cells]
            shape = (len(maps)//self.width[kind], self.width[kind])
            cells = [maps[r*self.width[kind]+c] for r,c in png_cells(direct_mask(shape,rc))]
        with ExitStack() as stack:
            for i,j in cells:
                self.add_hook(stack, kind, i,j, gain / len(cells)**0.5, data, random_id=random_id)
            return evaluate_logits(self.model, data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    old = json.loads(Path(__file__).with_name("results.json").read_text())
    assert hashlib.sha256((args.checkpoint/"model.safetensors").read_bytes()).hexdigest() == old["checkpoint_sha256"]
    torch.manual_seed(165)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    model = Gemma4ForCausalLM.from_pretrained(args.checkpoint, attn_implementation="eager",
              experts_implementation="eager", local_files_only=True).eval().requires_grad_(False)
    tok = Tokenizer.from_file(str(args.checkpoint/"tokenizer.json"))
    assert sorted(i for t,i in tok.get_vocab().items() if t.startswith("?")) == QIDS
    learn = Batch(tok, CAL[:3], ["Tom","Lily"])
    cal = Batch(tok, CAL[3:], ["Tom","Lily"])
    test = Batch(tok, FRESH, ["May","Sam"])
    ex = Experiment(model, learn, old)
    ex.adapter_reference = torch.stack([ex.module(i,j).weight.norm()**2 for i,j in ex.adapter]).sum().sqrt()
    maps = {"expert":[(5,j) for j in range(12)], "behavior":[(i,0) for i in BLOCKS],
            "adapter":list(ex.adapter), "router":[(i,j) for i in BLOCKS for j in range(4)],
            "head":[(i,j) for i in BLOCKS for j in range(4)]}
    ex.maps = maps
    ex.width = dict(expert=4, behavior=1, adapter=2, router=4, head=4)
    for data in [cal,test]:
        data.prepare(0,[1],True)
        data.base_logits = evaluate_logits(model,data)
        data.base = data.base_logits.double().softmax(-1)

    def measure(data,spec):
        p = ex.run(data,spec).double().softmax(-1)
        return outcomes(data.base,p,data.family_count)

    def choose(options):
        return max(options, key=lambda opt:scores(measure(cal,opt)).mean())

    draws = np.random.default_rng(404).integers(0,len(FRESH),(20000,len(FRESH)))

    def interval(x):
        return (100*np.quantile(x[draws].mean(1),[.025,.975])).tolist()

    report = {"checkpoint":old["checkpoint_sha256"],"fresh_families":len(FRESH),
              "fresh_prompts":len(test.ids),"adapter_fit_kl":ex.fit_loss,"designs":{}}
    choices = {}
    for kind, sites in maps.items():
        levels = [1.] if kind=="expert" else LEVELS
        options = [(kind,[site],v,True,None) for site in sites for v in levels]
        winner = options[0] if kind=="expert" else choose(options)
        controls = {"elsewhere":choose(o for o in options if o[1]!=winner[1]),
                    "ungated":(*winner[:3],False,None)}
        if kind=="expert":
            controls["uniform"] = (kind,[(5,-1)],1.,True,None)
        elif kind=="behavior":
            controls["random_direction"] = choose((kind,winner[1],winner[2],True,j) for j in range(4))
            controls["uniform"] = choose((kind,sites,v,True,None) for v in levels)
        elif kind in ["adapter","head"]:
            controls["uniform"] = choose((kind,sites,v,True,None) for v in levels)
        elif kind=="router":
            # A uniform shift to all logits leaves softmax invariant. Use a
            # meaningful competing route: the same expert promoted at both depths.
            controls["both_depths"] = choose((kind,[(i,j) for i in BLOCKS],v,True,None)
                                               for j in range(4) for v in levels)
        v = measure(test,winner)
        alt = {k:measure(test,s) for k,s in controls.items()}
        ci = {k:interval(scores(v)-scores(w)) for k,w in alt.items()}
        required = [k for k in controls if k!="ungated"]
        result = {"site":winner,"controls":controls,"result":metrics(v),
                  "control_results":{k:metrics(w) for k,w in alt.items()},
                  "family_results_pp":(100*v).tolist(), "advantage_ci_pp":ci,
                  "score_ci_pp":interval(scores(v)),
                  "passes_locality":bool(v[0].mean()>=.01 and interval(scores(v))[0]>0
                                         and all(ci[k][0]>0 for k in required))}
        logits = ex.run(test,winner)
        assert torch.equal(logits,ex.run(test,winner,decoded=True))
        test.prepare(0,[1],True)
        assert torch.equal(test.base_logits,evaluate_logits(model,test))
        result["exact_png_list_and_undo"] = True
        choices[kind] = winner
        report["designs"][kind] = result
        print(kind, result["result"], result["passes_locality"], flush=True)

    # Four predicted steps along the unedited greedy continuation. Each step
    # replays all preceding painted positions. The suffix is shared across edits.
    # Same squared strength for the flat and reversed time-envelope controls.
    fade = np.array([1.,2/3,1/3,0.])
    profiles = {"fade":fade,"reverse":fade[::-1].copy(),"flat":np.full(4,np.sqrt(np.mean(fade**2)))}
    temporal = {k:{p:[] for p in profiles} for k in ["behavior","head"]}
    for step in range(4):
        test.prepare(step,[1]*4,True)
        base = evaluate_logits(model,test).double().softmax(-1)
        for kind in temporal:
            for name,gains in profiles.items():
                p = ex.run(test,choices[kind],step,gains.tolist()).double().softmax(-1)
                v = outcomes(base,p,len(FRESH))
                tv = (p-base).abs().sum(-1).div(2).chunk(4)[0].reshape(len(FRESH),-1).mean(-1)
                temporal[kind][name].append({"metrics":metrics(v),"target_tv_by_family":(100*tv).tolist()})
        test.append(base.argmax(-1))
    report["four_step"]=temporal
    for kind in temporal:
        def early_minus_late(name):
            x = np.array([r["target_tv_by_family"] for r in temporal[kind][name]])
            return (x[:2].mean(0)-x[2:].mean(0))/100
        delta = early_minus_late("fade")
        cis = {p:interval(delta-early_minus_late(p)) for p in ["reverse","flat"]}
        report["designs"][kind]["time_locality"] = {"front_minus_back_tv_pp":100*delta.mean(),
              "advantage_ci_pp":cis, "passes":bool(all(c[0]>0 for c in cis.values()))}
    # Output-only control. Tune on calibration for each method's target movement.
    # Subtract a constant from the two question-mark logits when in dialogue.
    for kind,spec in choices.items():
        target = measure(cal,spec)[0].mean()
        def output_bias(data, amount):
            logits = data.base_logits.double().clone()
            logits[:,QIDS] -= amount * data.quote[:,None]
            return outcomes(data.base,logits.softmax(-1),data.family_count)
        amount = min(np.linspace(0,12,1201),key=lambda a:abs(output_bias(cal,a)[0].mean()-target))
        out = output_bias(test,amount)
        r = report["designs"][kind]
        r["matched_output_bias"] = {"logit_penalty":amount,"metrics":metrics(out),
                "calibration_target_gap_pp":100*(output_bias(cal,amount)[0].mean()-target),
                "brush_score_advantage_ci_pp":interval(scores(np.array(r["family_results_pp"])/100)-scores(out))}
    # Secondary endpoint: let each policy choose its own tokens and close quotes.
    def generate(spec=None, penalty=None):
        data = Batch(tok, FRESH, ["May","Sam"])
        alive = torch.ones(len(data.ids), dtype=torch.bool)
        opened = data.quote.bool().clone()
        first_quote = opened.clone()
        marked = torch.zeros_like(alive)
        sequences = [[] for _ in alive]
        data.history = torch.ones_like(data.ids, dtype=torch.bool)
        rows = torch.arange(len(alive))
        for step in range(12):
            data.history[rows,data.start+step] = opened & alive
            data.prepare(step,[1]*12,True)
            logits = (ex.run(data,spec,step,[1]*12) if spec else evaluate_logits(model,data))
            if penalty is not None:
                logits[:,QIDS] -= penalty * (opened & alive & data.quote.bool())[:,None]
            tokens = logits.argmax(-1)
            for row, token in enumerate(tokens.tolist()):
                if not alive[row]:
                    continue
                sequences[row].append(token)
                if token == model.config.eos_token_id:
                    alive[row] = False
                    continue
                piece = tok.decode([token], skip_special_tokens=False)
                if first_quote[row] and "?" in piece.split('"',1)[0]:
                    marked[row] = True
                if '"' in piece:
                    first_quote[row] = False
                    if piece.count('"') % 2:
                        opened[row] = ~opened[row]
            data.append(tokens)
            data.history = torch.nn.functional.pad(data.history,(0,1),value=1)
        return marked, sequences

    with torch.no_grad():
        original_marks, original_text = generate()
        report["generation_baseline_rate"] = float(original_marks.chunk(4)[0].float().mean())
        def generation_summary(marks, seqs):
            change = (original_marks.int()-marks.int()).chunk(4)[0].reshape(len(FRESH),-1).float().mean(1).numpy()
            changed = np.array([a!=b for a,b in zip(original_text,seqs)]).reshape(4,-1).mean(1)
            return {"target_incidence_drop_pp":float(change.mean()*100),"family_ci_pp":interval(change),
                    "rate_any_token_changed_by_group":changed.tolist()}
        for kind, spec in choices.items():
            matched = report["designs"][kind]["matched_output_bias"]["logit_penalty"]
            report["designs"][kind]["greedy_12_tokens"] = {
                "brush":generation_summary(*generate(spec)),
                "output_bias":generation_summary(*generate(penalty=matched))}
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")


if __name__ == "__main__":
    main()
