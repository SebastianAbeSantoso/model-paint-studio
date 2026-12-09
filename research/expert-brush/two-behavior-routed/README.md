# Paint a fixed expert raster

This experiment uses the pinned [Tiny Gemma MoE checkpoint](https://huggingface.co/shibatch/tinygemma4moe3m/tree/1f5a65c91ae6212ddd2a5644920e10a66025eb37). Point the runner at the local directory containing the checkpoint's `hf` files. Use an inference Python with PyTorch, Transformers, and tokenizers. The `PNG_PYTHON` interpreter needs Pillow and can be the same Python.

`blank.png`, `exclaim.png`, `sad.png` and `both.png` are the literal inputs. Edit a copy of one in grayscale at 8 × 8, with black for zero and white for full strength. Use a nearest-neighbor view while editing. The learned weights are stored in `expert_delta.npy`. Each pixel scales three columns of the selected expert's down-projection update at every routed position.

To run an existing painted mask, from the repository root:

```powershell
$py = (Resolve-Path .venv/Scripts/python.exe).Path
$env:PNG_PYTHON = $py
$checkpoint = (Resolve-Path checkpoint/hf).Path
$experiment = 'research/expert-brush/two-behavior-routed'
& $py research/expert-brush/two_behavior_raster.py $checkpoint $experiment --paint "$experiment/both.png" --prompt 'Maya whispered, "I feel so'
```

To reproduce training and evaluation, omit `--paint` and `--prompt`, pass `--routed-retest`, and use a new output directory. The JSON records every continuation and permutation. The first study in `../two-behavior` used expert 3 and the same original protocol before the routing and strength controls were added.
