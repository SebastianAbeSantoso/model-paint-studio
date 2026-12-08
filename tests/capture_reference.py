"""Capture the reference from the earlier prototype, using its own worker.

Run in a Python environment with PyTorch, Transformers, and tokenizers.
Arguments: prototype app directory, checkpoint directory, output JSON.
The old GUI's Pillow environment can export the mask separately if needed.
"""
import argparse
import hashlib
import json
import subprocess
import sys
import zipfile
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("prototype", type=Path)
parser.add_argument("checkpoint", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("--image-python", default=sys.executable)
args = parser.parse_args()
sample = args.prototype / "head-fade.mpaint"
with zipfile.ZipFile(sample) as archive:
    manifest = json.loads(archive.read("project.json"))
    decode = "import io,sys;from PIL import Image;sys.stdout.buffer.write(Image.open(io.BytesIO(sys.stdin.buffer.read())).convert('L').tobytes())"
    mask = subprocess.run([args.image_python, "-c", decode], input=archive.read("mask.png"),
                          capture_output=True, check=True).stdout
assert len(mask) == 48 and hashlib.sha256(mask).hexdigest() == manifest["mask_sha256"]
requests = [dict(prompts=manifest["prompts"], mask=list(m)) for m in [bytes(48), mask]]
run = subprocess.run([sys.executable, str(args.prototype/"inference.py"), str(args.checkpoint)],
                     input="".join(json.dumps(r)+"\n" for r in requests),
                     capture_output=True, text=True, check=True)
base, edited = [json.loads(s)["pairs"] for s in run.stdout.splitlines()]
record = dict(prototype_commit="fbb9fd7", project_sha256=hashlib.sha256(sample.read_bytes()).hexdigest(),
              prompts=manifest["prompts"], mask=list(mask), baseline=base, painted=edited)
args.output.write_text(json.dumps(record, indent=2)+"\n",encoding="utf-8")
