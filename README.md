# Model Paint Studio

A standalone Rust desktop editor for painting attention-head attenuation over generation steps. The canvas, layer stack, undo history, project files and preview panel are implemented in Rust with egui. A persistent local Python process runs the original inference worker. The executable embeds the worker scripts.

## Paint and inspect

Open [the saved head 2 fade](examples/head-2-fade.mps), or start with a blank project. Drag horizontally in one of the four head rows to fade from brush strength to zero. A click paints a single prediction step. Each stroke becomes a layer with mute, solo and opacity controls. Overlapping layers multiply their remaining gains, so two 50% attenuations leave 25% of the original head output. The canvas shows the combined attenuation.

The preview shows the next twelve greedy tokens for both a target and a control prompt. Select a token to highlight its prediction step on the grid. Amber tokens differ between the two runs at that position. The model is a small English story model. The editor operates on block 5 of the pinned checkpoint.

Save a project as a single `.mps` file. It stores prompt strings, model revision, head mapping, layers as reversible commands, and the current undo position. Undo and redo remain available after reopening. An ordinary text editor can read the JSON.

## Build and run

Install a current stable Rust toolchain and a Python environment with CPU PyTorch and Transformers. The verified inference environment used Python 3.12, PyTorch 2.15.0+cpu, and Transformers 5.24.0. From PowerShell in this repository:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install torch==2.15.0 transformers==5.24.0
.venv\Scripts\python -c "from huggingface_hub import snapshot_download; snapshot_download('shibatch/tinygemma4moe3m', revision='1f5a65c91ae6212ddd2a5644920e10a66025eb37', allow_patterns='hf/*', local_dir='checkpoint')"
$env:MODEL_PAINT_CHECKPOINT = (Resolve-Path checkpoint/hf).Path
$env:MODEL_PAINT_PYTHON = (Resolve-Path .venv/Scripts/python.exe).Path
cargo run --release --locked -- examples/head-2-fade.mps
```

For a built executable, use the same two environment variables or put the three pinned model files in `checkpoint/` and the Python environment in `.venv/` beside the executable. All inference runs locally. The editor checks the model weights, tokenizer and configuration by SHA-256. [Checkpoint](https://huggingface.co/shibatch/tinygemma4moe3m/tree/1f5a65c91ae6212ddd2a5644920e10a66025eb37)

## Verify the prototype match

```powershell
cargo test --locked
cargo test --locked --test parity -- --ignored
```

The second command requires the local inference environment. Its reference was independently captured from the earlier prototype's saved PhotoCraft document and original worker. It compares the 48 mask bytes and the before/after token IDs and decoded strings for both prompts through painting, undo, redo, saving, reopening with a fresh worker, and undo after reopening. The reference is stored in this repository. [Reference fixture](tests/fixtures/head2.json)

## Raster editing research

The research directory contains the experiment runners, editable PNGs, weight-index maps, and generated-text results. The latest experiment painted two regions of one expert's pretrained weights. The exclamation stroke worked, while the sadness and combined effects fell short of the two-behavior test criteria. Run these experiments from Python. The desktop app provides the attention-head canvas. [Results and reproduction instructions](research/README.md)
