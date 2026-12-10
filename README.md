# Model Paint Studio

**Status · Research concluded.** The editor and experiments are preserved as a reference. The pretrained-weight tests did not establish reliable two-behavior control through raster painting. The five-layer editor and its comparison study are usable, and the human pilot was left unrun. [Final findings](research/FINDINGS.md) · [Reproduction instructions](research/README.md)

A standalone Rust desktop editor for painting model weights and attention-head attenuation. The five-layer neural canvas runs entirely in Rust. Tiny Gemma and attention previews use local Python workers embedded in the executable.

## Paint neural weights

The app opens the five-layer example by default. Enter `ba` and set generation to one step. The live preview produces `bae` through expert B. Select the **0** brush preset and paint the cell in row `b`, column `B` on the Router for `baa` through expert A. Save as `.paintmodel` and reopen to reproduce the edit. Inspect the first-step logits and hidden activations, or open **All contexts** for the 100 possible one-step predictions.

Choose **New → Blank neural project** to start with 420 zero weights. A click sets one pixel and a drag fills a rectangle. Gray 128 represents zero. The effective weight is `(pixel - 128) × (opacity / 255) / 32` for enabled layers. The penultimate symbol selects an expert through the Router, and the last symbol selects an input row. Each expert applies ReLU to its input row and multiplies it by its output plane to score the next symbol. Ties use expert A and the earliest symbol in `aeioubcdfg`.

Neural files store the five rasters and their layer settings in the prototype's version-one format. Undo history and preview settings are session state. Neural editing and inference require a Rust build, with no Python packages or checkpoint.

The **Weight scale** control preserves the prototype's opacity field. Positive values rescale weights or logits. In exact arithmetic, positive scaling preserves hard routing and greedy choices. Floating-point rounding can break exact score ties. Zero scale and disabling a layer both zero its contribution.

## Compare canvas and labeled table

In a five-layer project, switch between **Canvas** and **Labeled table** above the editor. The table shows signed weights before layer scaling. Drag or Shift-click to select a rectangle and press Enter or click **Apply to selection**. Double-click applies the current value to one cell. Right-click samples the cell's pixel.

Choose **Study → Authoring** for four blank-model trials. Each expert maps two five-symbol categories to two outputs. Each view gets one trial with contiguous categories and one with interleaved categories. Eight selectable orders vary the view order, the structure order, and which variant goes with each view. Each trial offers 24 fixed, one-step probes. Submission scores those 24 and the 76 held-out contexts separately. Assign orders evenly across a pilot cohort.

Each author trial exports an anonymous `.paintmodel` with its filename, SHA-256 and task family recorded in the local JSONL. For a two-person handoff, give the remixer only the exported model file, keeping the original filename. In **Study → Blind remix**, choose the artifact, view and remix rule. The app first collects eight read-only comprehension answers, then reveals the exact remix instructions and collects six pre-edit answers. Editing unlocks after both submissions. The final score includes changed and preserved contexts, and the edited model is saved alongside the log.

Study files use schema `five-layer-canvas-table/2`. The log records elapsed time, task/view assignments, probe slots, edit actions, artifact hashes and scores. It excludes names, raw prompts, participant answers and generated text. Each session writes to a new JSONL in the selected local folder.

## Paint Tiny Gemma MoE

Choose **New → Tiny Gemma example** or open [Tiny-Gemma.paintmodel](examples/Tiny-Gemma.paintmodel). If you distribute the executable on its own, place the example beside it or open the file directly. The file contains all 155 pretrained tensor rasters, the model configuration, tokenizer, and weight map. Rust edits and composes the two 192 × 128 masks. The local worker restores the packed weights and applies the resulting gains to the down projection of expert 0 in block 5. No separate checkpoint is needed.

With the default prompt and ten steps, **Run** produces a continuation beginning “happy and excited.” Paint a rectangle on Brush A from (0, 0) through (47, 31) at brush value 191, or import [Exclamation-mask.png](examples/Exclamation-mask.png). Run again for a continuation beginning “happy!” Disable Brush A to restore the baseline. Save as `.paintmodel` and reopen to run the same edit. The two masks multiply their remaining gains, with a layer contributing `1 - (pixel / 255) × (opacity / 255)` when enabled. Undo and prompt settings are session state.

The example is the prototype's lossless raster packing of the pinned MIT-licensed shibatch Tiny Gemma4 MoE Text 3M checkpoint. The spatial map comes from the two-behavior frozen-weight experiment. [Upstream model card](examples/Tiny-Gemma-MODEL-CARD.md) · [Map and experiment](research/expert-brush/two-behaviors-frozen)

## Paint and inspect

Open [the saved head 2 fade](examples/head-2-fade.mps), or start with a blank project. Drag horizontally in one of the four head rows to fade from brush strength to zero. A click paints a single prediction step. Each stroke becomes a layer with mute, solo and opacity controls. Overlapping layers multiply their remaining gains, so two 50% attenuations leave 25% of the original head output. The canvas shows the combined attenuation.

The preview shows the next twelve greedy tokens for both a target and a control prompt. Select a token to highlight its prediction step on the grid. Amber tokens differ between the two runs at that position. The model is a small English story model. The editor operates on block 5 of the pinned checkpoint.

Save a project as a single `.mps` file. It stores prompt strings, model revision, head mapping, layers as reversible commands, and the current undo position. Undo and redo remain available after reopening. An ordinary text editor can read the JSON.

## Build and run

With a current stable Rust toolchain, run `cargo run --release --locked` to open the five-layer example.

For the full Tiny Gemma example, install the CPU inference packages in a local Python 3.12 environment. From PowerShell in this repository:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install transformers==5.24.0 tokenizers==0.23.3 numpy==2.5.5 Pillow==12.3.0
$env:MODEL_PAINT_PYTHON = (Resolve-Path .venv/Scripts/python.exe).Path
cargo run --release --locked -- examples/Tiny-Gemma.paintmodel
```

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
cargo test --locked --test moe_parity -- --ignored
cargo test --locked --test parity -- --ignored
```

The last two commands require the local inference environment. The Tiny Gemma test compares exact generated token IDs and decoded text against the original browser prototype's Python backend, including a fresh worker on the reopened project. The attention test compares the 48 mask bytes and before/after token IDs and decoded strings through editing, undo, redo, save, and reopen. [Tiny Gemma reference](tests/fixtures/moe.json) · [Attention reference](tests/fixtures/head2.json)

The Rust test suite also compares the neural port against 100 two-symbol prompts on each of four canvases. It checks generated strings, routing and first-step logits through the original example, a router stroke, rectangle edits with opacity, and disabled layers before and after saving and reopening. The example is the original MIT-licensed prototype document. The reference capture script uses the attached prototype archive and Node.js. [Neural reference fixture](tests/fixtures/neural.json)

## Raster editing research

The research directory contains the experiment runners, editable PNGs, weight-index maps, and generated-text results. The latest experiment painted two regions of one expert's pretrained weights. The exclamation stroke worked, while the sadness and combined effects fell short of the two-behavior test criteria. Run these experiments from Python. [Results and reproduction instructions](research/README.md)
