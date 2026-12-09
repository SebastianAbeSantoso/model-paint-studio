# Model Paint Studio

A standalone Rust desktop editor for painting model weights and attention-head attenuation. The five-layer neural canvas runs entirely in Rust. Attention projects use the original local Python worker, whose scripts are embedded in the executable.

## Paint neural weights

Choose **New → Neural example** or open [the prototype's Neural.paintmodel](examples/Neural.paintmodel). Enter `ba`, set generation to one step, and click **Run**. The example produces `bae` through expert B. Select **Zero weight** and paint the cell in row `b`, column `B` on the Router. Run again for `baa` through expert A. Save the result as a `.paintmodel` file, reopen it, and run the same prompt to reproduce the edit.

Choose **New → Blank neural project** to start with 420 zero weights. A click sets one pixel and a drag fills a rectangle. Gray 128 represents zero. The effective weight is `(pixel - 128) × (opacity / 255) / 32` for enabled layers. The penultimate symbol selects an expert through the Router, and the last symbol selects an input row. Each expert applies ReLU to its input row and multiplies it by its output plane to score the next symbol. Ties use expert A and the earliest symbol in `aeioubcdfg`.

Neural files store the five rasters and their layer settings in the prototype's version-one format. Undo history and preview settings are session state. Neural editing and inference require a Rust build, with no Python packages or checkpoint.

## Paint and inspect

Open [the saved head 2 fade](examples/head-2-fade.mps), or start with a blank project. Drag horizontally in one of the four head rows to fade from brush strength to zero. A click paints a single prediction step. Each stroke becomes a layer with mute, solo and opacity controls. Overlapping layers multiply their remaining gains, so two 50% attenuations leave 25% of the original head output. The canvas shows the combined attenuation.

The preview shows the next twelve greedy tokens for both a target and a control prompt. Select a token to highlight its prediction step on the grid. Amber tokens differ between the two runs at that position. The model is a small English story model. The editor operates on block 5 of the pinned checkpoint.

Save a project as a single `.mps` file. It stores prompt strings, model revision, head mapping, layers as reversible commands, and the current undo position. Undo and redo remain available after reopening. An ordinary text editor can read the JSON.

## Build and run

With a current stable Rust toolchain, run `cargo run --release --locked -- examples/Neural.paintmodel` to open the neural example.

For attention projects, also install a Python environment with CPU PyTorch and Transformers. The verified inference environment used Python 3.12, PyTorch 2.15.0+cpu, and Transformers 5.24.0. From PowerShell in this repository:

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

The Rust test suite also compares the neural port against 100 two-symbol prompts on each of four canvases. It checks generated strings, routing and first-step logits through the original example, a router stroke, rectangle edits with opacity, and disabled layers before and after saving and reopening. The example is the original MIT-licensed prototype document. The reference capture script uses the attached prototype archive and Node.js. [Neural reference fixture](tests/fixtures/neural.json)

## Raster editing research

The research directory contains the experiment runners, editable PNGs, weight-index maps, and generated-text results. The latest experiment painted two regions of one expert's pretrained weights. The exclamation stroke worked, while the sadness and combined effects fell short of the two-behavior test criteria. Run these experiments from Python. [Results and reproduction instructions](research/README.md)
