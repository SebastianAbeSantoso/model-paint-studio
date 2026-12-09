# Paint two regions of one pretrained weight raster

`functional-weights.png` is a 192 × 128, 16-bit grayscale image. It holds the existing weights of expert 0's down projection in block 5. The pixel-to-weight permutation is stored in `functional-map.npy`. The original checkpoint supplies the exact precision remainder. No learned update is required.

The exclamation rectangle starts at column 0, row 0. The sadness rectangle starts at column 48, row 0. Both cover 48 × 32 pixels. Moving pixels toward middle gray (32768) attenuates those weights. The three painted examples show each stroke alone and the two strokes together. Preserve the image's dimensions and 16-bit grayscale samples when editing.

Run a saved or hand-edited PNG from the repository root using the pinned [Tiny Gemma MoE checkpoint](https://huggingface.co/shibatch/tinygemma4moe3m/tree/1f5a65c91ae6212ddd2a5644920e10a66025eb37). The model runtime needs CPU PyTorch, Transformers, tokenizers, and NumPy. The PNG interpreter needs Pillow.

```powershell
$py = (Resolve-Path .venv/Scripts/python.exe).Path
$env:PNG_PYTHON = $py
$checkpoint = (Resolve-Path checkpoint/hf).Path
$experiment = 'research/expert-brush/two-behaviors-frozen'
& $py research/expert-brush/paint_weights.py $checkpoint $experiment --expert 0 --paint "$experiment/functional-both.png" --layout-map "$experiment/functional-map.npy" --prompt 'After the game, Ada said, "I feel very'
```

Run `two_behaviors_existing_weights.py` with the checkpoint path and a fresh output directory to reproduce the comparison. `results.json` records the generated text, token IDs, weights' edit norms, and pass criteria.
