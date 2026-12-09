# Paint weights arranged by effect

These 192 × 128 grayscale PNGs contain the pretrained down-projection weights of block 5, expert 3. Each pixel represents one existing float32 weight on a signed scale. The fixed precision remainder comes from the original checkpoint. Preserve the 16-bit grayscale samples and dimensions when editing.

The native canvas is in checkpoint order. The functional canvas ranks individual weights by the estimated benefit of attenuating them. The functional columns canvas ranks whole hidden channels and preserves the original output coordinates within each column. The included example shuffles are the first permutation in each control family. Every map records the original weight index for each pixel.

Open a copy of `functional-weights.png` or use the included `functional-painted.png`. When loading a painted PNG, pass its corresponding map so the edit reaches the correct model weights. The command compares original and edited greedy continuations. From the workspace root:

```powershell
$py = (Resolve-Path .venv/Scripts/python.exe).Path
$env:PNG_PYTHON = $py
$checkpoint = (Resolve-Path checkpoint/hf).Path
$experiment = 'research/expert-brush/arranged-weights'
& $py research/expert-brush/paint_weights.py $checkpoint $experiment --paint "$experiment/functional-painted.png" --layout-map "$experiment/functional-map.npy" --prompt 'Ivy said, "Who did you meet beside the barn'
```

Reproduce the comparison by running `arrange_weights.py` with the checkpoint path and a new output directory. `results.json` contains the scored generations and token IDs, and `attenuation-scores.npy` contains the calibration scores in native order.
