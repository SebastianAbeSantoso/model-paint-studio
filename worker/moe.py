"""Local Tiny Gemma worker. Tensor restoration and greedy generation follow the MIT prototype."""

import base64
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from tokenizers import Tokenizer
from transformers import Gemma4ForCausalLM, Gemma4TextConfig

SITE = "model.layers.5.experts.down_proj"
CONFIG_DIGEST = "e57ce4dedec5496d0564b845a2a52e48435783f0a4db5dd9e4034a1ec3850f07"


def canonical(value):
    if isinstance(value, dict):
        return {key: canonical(item) for key, item in value.items()}
    if isinstance(value, list):
        return [canonical(item) for item in value]
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def unpack_tensor(record):
    shape = record["shape"]
    width = shape[-1] if shape else 1
    height = int(np.prod(shape)) // width
    with Image.open(io.BytesIO(base64.b64decode(record["image"], validate=True)), formats=["PNG"]) as image:
        if image.mode != "L" or image.size != (width, height * 4):
            raise ValueError("Tensor PNG does not match its descriptor: " + record["name"])
        bands = np.asarray(image).reshape(4, height, width)
    array = np.ascontiguousarray(bands.transpose(1, 2, 0)).view("<f4").reshape(shape)
    if not np.isfinite(array).all():
        raise ValueError("Non-finite tensor: " + record["name"])
    return array


class Engine:
    def __init__(self, path):
        document = json.loads(path.read_bytes())
        cfg = document["config"]
        encoded = json.dumps(canonical(cfg), sort_keys=True, separators=(",", ":")).encode()
        if hashlib.sha256(encoded).hexdigest() != CONFIG_DIGEST:
            raise ValueError("Unsupported Tiny Gemma architecture configuration")
        torch.set_num_threads(2)
        torch.use_deterministic_algorithms(True)
        config = Gemma4TextConfig.from_dict(cfg)
        config._attn_implementation = "eager"
        config._experts_implementation = "eager"
        self.model = Gemma4ForCausalLM(config).eval().requires_grad_(False)
        state = {record["name"]: torch.from_numpy(unpack_tensor(record)) for record in document["tensors"]}
        if "lm_head.weight" not in state:
            state["lm_head.weight"] = state["model.embed_tokens.weight"]
        self.model.load_state_dict(state, strict=True)
        self.model.tie_weights()
        self.expert = self.model.get_parameter(SITE)[0]
        self.unpainted = state[SITE][0].numpy().astype(np.float64)
        self.tokenizer = Tokenizer.from_str(json.dumps(document["tokenizer"]))

    @torch.inference_mode()
    def generate(self, prompt, steps, gains):
        ids = self.tokenizer.encode(prompt, add_special_tokens=False).ids
        if not ids or len(ids) + steps > self.model.config.max_position_embeddings:
            raise ValueError("Prompt is empty or too long.")
        gains = np.asarray(gains, dtype=np.float64)
        if gains.shape != (192 * 128,) or not np.isfinite(gains).all() or (gains < 0).any() or (gains > 1).any():
            raise ValueError("Invalid expert attenuation gains.")
        edited = (self.unpainted * gains.reshape(128, 192)).astype(np.float32)
        self.expert.copy_(torch.from_numpy(edited))
        tokens = []
        for _ in range(steps):
            token = int(self.model(torch.tensor([ids + tokens]), use_cache=False).logits[0, -1].argmax())
            if token == self.model.config.eos_token_id:
                break
            tokens.append(token)
        return {"tokens": tokens, "text": self.tokenizer.decode(tokens)}


engine = Engine(Path(sys.argv[1]))
for line in sys.stdin:
    try:
        request = json.loads(line)
        continuation = engine.generate(request["prompt"], request["steps"], request["gains"])
        print(json.dumps({"continuation": continuation}), flush=True)
    except (ValueError, RuntimeError, TypeError, KeyError) as error:
        print(json.dumps({"error": str(error)}), flush=True)
