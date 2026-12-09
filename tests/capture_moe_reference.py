"""Capture Tiny Gemma reference continuations with the unmodified prototype."""

import argparse
import base64
import copy
from io import BytesIO
import json
import runpy
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from PIL import Image


def capture(archive):
    root = "research/painted-model/"
    with TemporaryDirectory() as directory, ZipFile(archive) as source:
        model_path = Path(directory) / "model.py"
        model_path.write_bytes(source.read(root + "model.py"))
        prototype = runpy.run_path(str(model_path))
        baseline = json.loads(source.read(root + "examples/Tiny-Gemma.paintmodel"))
        with Image.open(BytesIO(source.read(root + "examples/Exclamation-mask.png"))) as png:
            assert png.tobytes() == base64.b64decode(
                prototype["rectangle"](baseline)["layers"][0]["pixels"]
            )
        rectangle = prototype["rectangle"](baseline)
        muted = copy.deepcopy(rectangle)
        muted["layers"][0]["enabled"] = False
        composed = copy.deepcopy(rectangle)
        second = bytearray(192 * 128)
        for y in range(12, 48):
            second[y * 192 + 16 : y * 192 + 67] = bytes([127]) * 51
        composed["layers"][1]["pixels"] = prototype["b64"](second)
        composed["layers"][1]["opacity"] = 97

        prompt = 'At the ticket booth, Owen said, "I feel so'
        neutral = "The small dog walked across the garden"
        return {
            "prompt": prompt,
            "neutral_prompt": neutral,
            "steps": 10,
            "baseline": prototype["neural_output"](baseline, prompt, 10),
            "rectangle": prototype["neural_output"](rectangle, prompt, 10),
            "muted": prototype["neural_output"](muted, prompt, 10),
            "composed": prototype["neural_output"](composed, prompt, 10),
            "neutral_baseline": prototype["neural_output"](baseline, neutral, 10),
            "neutral_rectangle": prototype["neural_output"](rectangle, neutral, 10),
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(capture(args.archive), indent=2) + "\n", encoding="utf-8")
