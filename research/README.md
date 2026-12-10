# Raster editing experiments

For the conclusion, scope, and evidence behind the decision to stop, see the [final findings](FINDINGS.md).

These experiments test whether raster position can give predictable control over model behavior. The editing runs use a single pinned Tiny Gemma MoE checkpoint. The codec benchmark uses a separate Tiny Diffusion Gemma checkpoint. [Editing checkpoint](https://huggingface.co/shibatch/tinygemma4moe3m/tree/1f5a65c91ae6212ddd2a5644920e10a66025eb37) · [Codec checkpoint](https://huggingface.co/shibatch/tinydiffusiongemmamoe4m/tree/d6573461d1017af37e442834c3885646fc7b292a)

| Experiment | Held-out finding | Artifacts |
|---|---|---|
| Expert channel selection | A calibrated brush lowered next-token question-mark probability by 9.25 points and beat 31 shuffled layouts in one small benchmark. | [Results](expert-brush/results.json) |
| Five editing mechanisms | Expert, adapter, and attention-head locations beat their internal controls. A direct token penalty had the best one-step selectivity on this punctuation task. | [Results](expert-brush/five_results.json) |
| Two regions with a learned expert update | Painting both produced “sad!” on 24 of 48 held-out stems. The sadness stroke exceeded the off-target limit. | [Routed retest](expert-brush/two-behavior-routed/README.md) |
| Direct painting in pretrained weight order | The edited PNG changed 1,535 weights. The target punctuation outcome stayed the same in the native raster and all 38 norm-matched controls. | [PNGs and results](expert-brush/direct-weights/README.md) |
| Direct painting after arranging weights by effect | Native order and 38 shuffles produced question marks on 46 of 48 questions. The arrangement lowered that to 33 of 48, with uncertainty across prompt families. | [PNGs and results](expert-brush/arranged-weights/README.md) |
| Two regions of existing pretrained weights | The arrangement beat native order and all 19 norm-matched shuffles on selectivity. The sadness stroke added only 3.1 points, below the 15-point threshold. Both effects appeared together on 4 of 96 dialogue prompts. | [PNGs and results](expert-brush/two-behaviors-frozen/README.md) |
| Expert-weight storage | All 64 expert matrices round-tripped exactly. The best PNG encoding was 2.5% larger and 2.6 times slower to decode than byte-shuffled Deflate in the measured CPU run. | [Benchmark](moe-png-kill-test/benchmark.py) |

## Reproduce the editing runs

Use the pinned checkpoint and Python environment from the [Studio setup](../README.md#build-and-run). The research used PyTorch 2.15.0+cpu, Transformers 5.24.0, tokenizers 0.23.3, NumPy 2.5.5, and Pillow 12.3.0. The example below assumes the checkpoint is at `checkpoint/hf`. Zstandard is needed only for the codec benchmark.

```powershell
.venv\Scripts\python -m pip install pillow==12.3.0 zstandard==0.25.0
$py = (Resolve-Path .venv/Scripts/python.exe).Path
$env:PNG_PYTHON = $py
$checkpoint = (Resolve-Path checkpoint/hf).Path
$output = Join-Path $env:TEMP 'model-paint-raster-results'
New-Item -ItemType Directory -Force $output | Out-Null
& $py research/expert-brush/run.py $checkpoint "$output/expert-results.json"
& $py research/expert-brush/five_designs.py $checkpoint "$output/five-designs.json"
& $py research/expert-brush/two_behavior_raster.py $checkpoint "$output/two-behavior" --routed-retest
& $py research/expert-brush/paint_weights.py $checkpoint "$output/direct-weights"
& $py research/expert-brush/arrange_weights.py $checkpoint "$output/arranged-weights"
& $py research/expert-brush/two_behaviors_existing_weights.py $checkpoint "$output/two-behaviors-frozen"
```

The five-mechanism harness uses the committed channel-selection results. Use separate output directories to retain the reference outputs. The two-region pretrained-weight run evaluates 19 shuffled layouts and can take several minutes on CPU.

The codec script accepts the local `hf/model.safetensors` from its checkpoint as its single argument. Its expected SHA-256 is `47aad32112dba5e1f4b68fd2cfb90ef9b5958b184aa7970da4107072713643ea`.
