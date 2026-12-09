"""Capture the exact browser prototype's inference on four canvases using Node.js."""

import argparse
import base64
import copy
import itertools
import json
from pathlib import Path
import subprocess
from zipfile import ZipFile


def paint(document, index, start, end, value):
    layer = document["layers"][index]
    pixels = bytearray(base64.b64decode(layer["pixels"]))
    x0, x1 = sorted((start[0], end[0]))
    y0, y1 = sorted((start[1], end[1]))
    for y, x in itertools.product(range(y0, y1 + 1), range(x0, x1 + 1)):
        pixels[y * layer["width"] + x] = value
    layer["pixels"] = base64.b64encode(pixels).decode()


def capture(archive):
    root = "research/painted-model/"
    with ZipFile(archive) as source:
        html = source.read(root + "studio.html").decode()
        example = json.loads(source.read(root + "examples/Neural.paintmodel"))
    # Expose the prototype's computed logits without changing its predictions.
    step = html[html.index("function tinyStep("):html.index("function validate(")]
    step = step.replace("expert, probs }", "expert, probs, logits }")

    edited = copy.deepcopy(example)
    paint(edited, 0, (1, 5), (1, 5), 128)
    rectangle = copy.deepcopy(edited)
    paint(rectangle, 1, (3, 2), (0, 0), 0)
    paint(rectangle, 2, (0, 0), (9, 5), 241)
    paint(rectangle, 3, (4, 6), (5, 8), 251)
    paint(rectangle, 4, (3, 7), (0, 4), 30)
    rectangle["layers"][1]["opacity"] = 173
    rectangle["layers"][3]["opacity"] = 174
    muted = copy.deepcopy(rectangle)
    muted["layers"][0]["enabled"] = False
    muted["layers"][2]["enabled"] = False

    js = """
const ALPHA = "aeioubcdfg";
const bytes = text => Buffer.from(text, "base64");
const norm = values => values.map(value => value / values.reduce((a, b) => a + b, 0));
""" + step + """
const docs = JSON.parse(require("fs").readFileSync(0, "utf8"));
const runs = Object.fromEntries(Object.entries(docs).map(([name, doc]) => [
  name, [...ALPHA].flatMap(a => [...ALPHA].map(b => {
    const prompt = a + b, first = tinyStep(doc, prompt);
    let text = prompt;
    for (let n = 0; n < 10; n++) text += tinyStep(doc, text).next;
    return [prompt, text, "AB"[first.expert], first.logits];
  }))
]));
process.stdout.write(JSON.stringify(runs));
"""
    output = subprocess.run(
        ["node", "-e", js],
        input=json.dumps(dict(example=example, router=edited, rectangle=rectangle, muted=muted)),
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return json.loads(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    runs = capture(args.archive)
    with args.output.open("w", encoding="utf-8", newline="\n") as output:
        output.write("{\n")
        for index, (name, cases) in enumerate(runs.items()):
            output.write(f'  "{name}": [\n')
            output.write(",\n".join("    " + json.dumps(case, separators=(",", ":")) for case in cases))
            output.write("\n  ]" + (",\n" if index + 1 < len(runs) else "\n"))
        output.write("}\n")
