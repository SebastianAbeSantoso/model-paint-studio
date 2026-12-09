# Paint the pretrained weights

`expert-weights.png` is a 192 × 128 grayscale canvas for the down-projection matrix of expert 3 in transformer block 5. Each pixel represents one pretrained weight. The PNG has 16-bit samples, with gray level 32768 at the center of the signed scale. The float64 quantization residual remains fixed so untouched pixels reload with their original float32 bits. The exported residual and signed-zero mask document the exact representation. The loader reconstructs both from the pinned checkpoint.

`expert-painted.png` is the tested native-layout edit. The two shuffle example files show the first painted canvas of each control family. Their corresponding NumPy files map image positions back to the same original weights. `results.json` records the brush position, matched weight-change norms, and all held-out text and token IDs.

To paint your own edit, open a copy of the unedited PNG in an editor that preserves 16-bit grayscale sample values. Keep the dimensions and avoid color-space conversion or automatic dithering. Moving a pixel toward middle gray attenuates its weight, subject to its small, fixed quantization residual.

Run this from the repository root using the pinned [Tiny Gemma MoE checkpoint](https://huggingface.co/shibatch/tinygemma4moe3m/tree/1f5a65c91ae6212ddd2a5644920e10a66025eb37). The inference runtime needs CPU PyTorch, Transformers, tokenizers, and NumPy. Set `PNG_PYTHON` to an interpreter with Pillow.

```powershell
$py = (Resolve-Path .venv/Scripts/python.exe).Path
$env:PNG_PYTHON = $py
$checkpoint = (Resolve-Path checkpoint/hf).Path
$experiment = 'research/expert-brush/direct-weights'
& $py research/expert-brush/paint_weights.py $checkpoint $experiment --paint "$experiment/expert-painted.png" --prompt 'Rae asked, "Can you see the moon'
```

To reproduce the experiment, omit `--paint` and `--prompt` and supply a new output directory. The experiment uses the stored order, a shuffle of all weights, and a shuffle of whole hidden-channel columns. In each layout it selects the best brush location on calibration prompts and compares free generation on held-out prompts. The same feathered brush geometry is used throughout, with opacity adjusted to match the realized change to the weights.
