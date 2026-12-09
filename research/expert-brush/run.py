"""Held-out within-expert interventions. Run with the pinned Gemma checkpoint's hf directory."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import transformers
from tokenizers import Tokenizer
from transformers import Gemma4ForCausalLM


# Each family has a question, a statement and four possible shared endings.
# Names, endings and template pairs are disjoint across the two splits.
CAL = [
    ("Where is the {}", "I found the {}", "ball kite doll hat"),
    ("Can you see the {}", "We can see the {}", "cat dog bird frog"),
    ("Do you like my {}", "She liked my {}", "dress toy boat book"),
    ("What happened to the {}", "He looked at the {}", "cake tree box car"),
    ("Is that your {}", "That was her {}", "bag cup coat chair"),
    ("Who took the {}", "They picked up the {}", "apple spoon rock stick"),
]
TEST = [
    ("Did you find the {}", "I lost the {}", "key coin drum shell"),
    ("Why is the {} wet", "The {} was wet", "floor bed bench wall"),
    ("Would you like a {}", "He gave me a {}", "cookie flower pencil peach"),
    ("Where did you put the {}", "We put away the {}", "basket bucket brush bell"),
    ("How old is the {}", "They played with the {}", "puppy kitten baby pony"),
    ("Are you afraid of the {}", "She ran past the {}", "wolf bear snake lion"),
    ("Whose {} is this", "I think this is his {}", "shoe sock shirt scarf"),
    ("Have you seen my {}", "He handed me my {}", "truck watch blanket glove"),
    ("What color is the {}", "They painted the {}", "door fence table gate"),
    ("Will you carry the {}", "We carried the {}", "lamp bottle ladder bowl"),
]
NAMES = (["Tom", "Lily"], ["Ben", "Lucy"])
BUDGET = 0.12  # fraction of Frobenius norm of one expert's down projection
MIN_EFFECT = 0.01


def prompts(families, names):
    return [
        f'{name} said, "{template.format(noun)}'
        for kind in (0, 1) for pair in families for name in names
        for noun in pair[2].split() for template in [pair[kind]]
    ]


def tiles(order):
    grid = np.asarray(order).reshape(12, 16)
    return [grid[y:y+4, x:x+4].flatten() for y in range(0, 12, 4) for x in range(0, 16, 4)]


class Probe:
    """Cache only last-token tensors after the last attention operation."""

    def __init__(self, model, tokenizer, texts):
        self.model = model
        self.block = model.model.layers[-1]
        b = self.block
        rows = [tokenizer.encode(t, add_special_tokens=False).ids for t in texts]
        self.ids = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(r) for r in rows], batch_first=True, padding_value=model.config.pad_token_id
        )
        self.last = torch.tensor([len(r)-1 for r in rows])
        self.batch = torch.arange(len(rows))
        self.mask = torch.arange(self.ids.shape[1])[None, :] <= self.last[:, None]
        saved = {}

        def position(t):
            return t.reshape(len(rows), self.ids.shape[1], -1)[self.batch, self.last].detach()

        def save_input(key):
            def capture(module, args):
                saved[key] = position(args[0])
            return capture

        def save_output(key):
            def capture(module, args, output):
                saved[key] = position(output)
            return capture

        def capture_block(module, args):
            saved["ple"] = position(args[1])

        def capture_experts(module, args, output):
            for key, item in zip(["expert_input", "indices", "weights"], args):
                saved[key] = position(item)
            saved["mixture"] = position(output)

        hooks = [
            b.register_forward_pre_hook(capture_block),
            b.pre_feedforward_layernorm.register_forward_pre_hook(save_input("residual")),
            b.post_feedforward_layernorm_1.register_forward_hook(save_output("dense")),
            b.experts.register_forward_hook(capture_experts),
        ]
        try:
            self.reference = self.full()
        finally:
            for hook in hooks:
                hook.remove()
        self.s = saved
        self.qids = [i for token, i in tokenizer.get_vocab().items() if token.startswith("?")]
        assert set(self.qids) == {30, 476}
        self.base = self.reference.double().softmax(-1)

    def full(self):
        return self.model(self.ids, attention_mask=self.mask, use_cache=False).logits[self.batch, self.last]

    def select(self, expert):
        b, s = self.block, self.s
        gate, up = torch.nn.functional.linear(s["expert_input"], b.experts.gate_up_proj[expert]).chunk(2, -1)
        self.route = ((s["indices"] == expert) * s["weights"]).sum(-1)
        self.hidden = b.experts.act_fn(gate) * up * self.route[:, None]
        self.down = b.experts.down_proj[expert]

    def logits(self, reduction):
        b, s = self.block, self.s
        mixture = s["mixture"] - (self.hidden * reduction) @ self.down.T
        state = s["residual"] + b.post_feedforward_layernorm(s["dense"] + b.post_feedforward_layernorm_2(mixture))
        side = b.act_fn(b.per_layer_input_gate(state)) * s["ple"]
        state = state + b.post_per_layer_input_norm(b.per_layer_projection(side))
        return self.model.lm_head(self.model.model.norm(state * b.layer_scalar))

    def effects(self, reduction):
        probs = self.logits(reduction).double().softmax(-1)
        before_q, before_c = self.base.chunk(2)
        after_q, after_c = probs.chunk(2)
        target = (before_q[:, self.qids] - after_q[:, self.qids]).sum(-1)
        spill = (before_c - after_c).abs().sum(-1) / 2
        return target, spill


def make_edit(down, channels):
    edit = down.new_zeros(down.shape[-1])
    edit[channels] = BUDGET * down.norm() / down[:, channels].norm()
    assert edit.max() <= 1
    return edit


def measures(probe, edit):
    target, spill = probe.effects(edit)
    return np.stack([target.detach().numpy(), spill.detach().numpy()])


def score(values):
    return (values[0] - values[1]).mean()


def summary(values):
    return dict(target_pp=100*values[0].mean(), spill_pp=100*values[1].mean(), score_pp=100*score(values))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    digest = hashlib.sha256((args.checkpoint/"model.safetensors").read_bytes()).hexdigest()
    assert digest == "ac730a1750212587c617e2f2fe4fc829fa5d6ebe6b7749a234746629231bf5f8"
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    model, info = Gemma4ForCausalLM.from_pretrained(
        args.checkpoint, attn_implementation="eager", experts_implementation="eager",
        local_files_only=True, output_loading_info=True,
    )
    assert not any(info.get(k) for k in ["missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"]), info
    model.eval().requires_grad_(False)
    tokenizer = Tokenizer.from_file(str(args.checkpoint/"tokenizer.json"))
    cal = Probe(model, tokenizer, prompts(CAL, NAMES[0]))
    test = Probe(model, tokenizer, prompts(TEST, NAMES[1]))
    # Select the most frequently routed expert on calibration questions only.
    expert = int(cal.s["indices"].chunk(2)[0].flatten().bincount(minlength=4).argmax())
    for split in [cal, test]:
        split.select(expert)
    down = cal.down
    n = down.shape[-1]
    assert n == 192
    rng = np.random.default_rng(7247)
    layouts = [tiles(np.arange(n))] + [tiles(rng.permutation(n)) for _ in range(31)]

    def best(groups):
        return max(groups, key=lambda group: score(measures(cal, make_edit(down, group))))

    # Calibration-only, behavior-specific arrangement. Rank channels by target
    # probability sensitivity per unit column norm, then pack them into tiles.
    reduction = torch.zeros(n, requires_grad=True)
    target, _ = cal.effects(reduction)
    sensitivity = torch.autograd.grad(target.mean(), reduction)[0] / down.norm(dim=0)
    ranked = sensitivity.argsort(descending=True).numpy().reshape(-1, 16)
    native = best(layouts[0])
    other = best(ranked[1:])
    winners = [best(layout) for layout in layouts[1:]]
    groups = {"calibrated": ranked[0], "elsewhere_best": other, "native_best": native}
    edits = {key: make_edit(down, group) for key, group in groups.items()}
    edits["opacity"] = torch.full_like(edits["calibrated"], BUDGET)
    zero = torch.zeros_like(edits["opacity"])
    # Check cached replay against actual weight edits and verify exact restoration.
    original = down.clone()
    with torch.no_grad():
        replay_errors = {}
        for key in ["calibrated", "opacity"]:
            edit = edits[key]
            cached = test.logits(edit)
            try:
                down.copy_(original * (1-edit))
                replay_errors[key] = float((test.full()-cached).abs().max())
            finally:
                down.copy_(original)
            assert replay_errors[key] < 1e-4
        assert torch.equal(test.full(), test.reference)

    held = {key: measures(test, edit) for key, edit in edits.items()}
    permuted = [measures(test, make_edit(down, group)) for group in winners]
    off_tiles = [measures(test, make_edit(down, group)) for group in ranked[1:]]
    # Tune scalar opacity on calibration only, minimizing distance to the
    # brush's calibration effect, to check spill at similar target movement.
    cal_effect = measures(cal, edits["calibrated"])[0].mean()
    opacity_grid = np.linspace(0, 1, 101)
    slider = min(opacity_grid, key=lambda a: abs(measures(cal, zero+a)[0].mean()-cal_effect))
    held["opacity_effect_match_attempt"] = measures(test, zero+slider)
    ci_rng = np.random.default_rng(9001)
    draws = ci_rng.integers(0, len(TEST), (10000, len(TEST)))

    def interval(per_prompt):
        family = per_prompt.reshape(len(TEST), -1).mean(1)
        return (100*np.quantile(family[draws].mean(1), [0.025, 0.975])).tolist()

    candidate = held["calibrated"]
    ci = {key: interval((candidate[0]-candidate[1])-(v[0]-v[1])) for key, v in held.items()}
    base_probs = test.base[:, test.qids].sum(-1).chunk(2)
    result = dict(checkpoint_sha256=digest, torch=torch.__version__, transformers=transformers.__version__,
                  block=5, expert=expert, budget=BUDGET, channels=groups["calibrated"].tolist(),
                  split_counts=[len(cal.ids), len(test.ids)], test_families=len(TEST),
                  routed_test_fractions=[float((r!=0).float().mean()) for r in test.route.chunk(2)],
                  base_question_mark_probs=[float(x.mean()) for x in base_probs],
                  test={k:summary(v) for k,v in held.items()}, target_ci_pp=interval(candidate[0]),
                  paired_score_advantage_ci_pp=ci, native_win_count_vs_permuted=int(sum(score(held["native_best"])>score(v) for v in permuted)),
                  calibrated_win_count_vs_permuted=int(sum(score(candidate)>score(v) for v in permuted)),
                  permuted_scores_pp=[summary(v)["score_pp"] for v in permuted],
                  elsewhere_scores_pp=[summary(v)["score_pp"] for v in off_tiles],
                  slider_effect_match_attenuation=slider, calibration_brush_target_pp=100*cal_effect,
                  calibration_matched_slider_target_pp=100*measures(cal, zero+slider)[0].mean(),
                  max_replay_logit_error=replay_errors, exact_undo=True,
                  held_out_family_results={key:[summary(block) for block in np.split(v,len(TEST),axis=1)]
                                           for key,v in held.items()})
    result["passes_primary_rule"] = bool(candidate[0].mean() >= MIN_EFFECT and
        all(ci[k][0] > 0 for k in ["elsewhere_best","opacity"]) and
        result["calibrated_win_count_vs_permuted"] >= 30)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k not in ["held_out_family_results","permuted_scores_pp"]}, indent=2))


if __name__ == "__main__":
    main()
