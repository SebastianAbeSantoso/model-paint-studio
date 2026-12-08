"""Offline, deterministic attention-head intervention. Input and output are JSON."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import torch
from tokenizers import Tokenizer
from transformers import Gemma4ForCausalLM


class Preview:
    def __init__(self, root):
        for name,expected in {
            "model.safetensors":"ac730a1750212587c617e2f2fe4fc829fa5d6ebe6b7749a234746629231bf5f8",
            "tokenizer.json":"aa81ff9823a3249d87ae978b31f1e72226d77d63f9488115eb9bd76462699c70",
            "config.json":"5e4416c5fab669f6f7ae7ec4aa8fad11b049c78f3fe16b73457f6eb9903c8d4c",
        }.items():
            if hashlib.sha256((root/name).read_bytes()).hexdigest()!=expected:
                raise ValueError(f"Model file checksum mismatch: {name}")
        torch.set_num_threads(4)
        torch.use_deterministic_algorithms(True)
        self.model = Gemma4ForCausalLM.from_pretrained(root, local_files_only=True,
            attn_implementation="eager", experts_implementation="eager").eval().requires_grad_(False)
        self.tok = Tokenizer.from_file(str(root/"tokenizer.json"))
        self.before = {}

    @torch.inference_mode()
    def generate(self, text, pixels):
        ids = self.tok.encode(text,add_special_tokens=False).ids
        if not ids or len(ids)+12 > self.model.config.max_position_embeddings:
            raise ValueError("Prompt exceeds the model context or is empty.")
        start = len(ids)-1
        gains = 1-torch.tensor(pixels, dtype=torch.float32).reshape(4,12).T/255
        attn = self.model.model.layers[5].self_attn
        def intervene(module, args):
            x = args[0].clone()
            count = x.size(1)-start
            x[:,start:] *= gains[:count].repeat_interleave(attn.head_dim, dim=1)
            return (x,)
        hook = attn.o_proj.register_forward_pre_hook(intervene) if any(pixels) else None
        try:
            out = []
            for _ in range(12):
                token = int(self.model(torch.tensor([ids+out]),use_cache=False).logits[0,-1].argmax())
                if token == self.model.config.eos_token_id:
                    break
                out.append(token)
            return dict(text=self.tok.decode(out),tokens=out)
        finally:
            if hook is not None:
                hook.remove()

    def compare(self, prompts, mask):
        if len(mask)!=48 or any(type(x)!=int or not 0<=x<=255 for x in mask):
            raise ValueError("Expected a 4 by 12 grayscale mask.")
        pairs=[]
        for prompt in prompts:
            if prompt not in self.before:
                if len(self.before)>=32:
                    self.before.clear()
                self.before[prompt]=self.generate(prompt,[0]*48)
            before=self.before[prompt]
            pairs.append(dict(before=before,after=self.generate(prompt,mask) if any(mask) else before))
        return pairs


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint",type=Path)
    engine=Preview(parser.parse_args().checkpoint)
    for line in sys.stdin:
        try:
            args=json.loads(line)
            print(json.dumps({"pairs":engine.compare(args["prompts"],args["mask"])}),flush=True)
        except Exception as exc:
            print(json.dumps({"error":str(exc)}),flush=True)
