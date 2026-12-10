# Model Paint Studio final findings

Sebastian Abe Santoso · December 2026

Model Paint Studio tested whether a person could paint a small region of a model's weights and get a predictable change in generated text. On the pinned Tiny Gemma MoE checkpoint, calibrated regions sometimes changed the intended behavior. The strongest two-region test still missed its predeclared thresholds for an independent sadness edit and for combining sadness with exclamation. This closes the pretrained-weight painting experiment. The editor, protocols, and experiment artifacts remain available for reproduction.

## What the experiments showed

| Test | Result |
|---|---|
| Native weight order | A stroke changed 1,535 weights. The target question-mark outcome was unchanged in the native layout and all 38 norm-matched shuffled controls. |
| Arrangement by estimated effect | A scalar-weight arrangement reduced question-mark incidence from 46/48 to 33/48. Native order and the 38 shuffled controls stayed at 46/48. The paired selectivity advantage over native crossed zero, and the layout failed the prespecified pass rule. |
| Two regions in one frozen expert | The exclamation stroke added 20.8 percentage points. The sadness stroke added 3.1 points against a 15-point requirement. Both effects appeared together on 4/96 dialogue prompts after both regions were painted. The calibrated layout beat all 19 norm-matched shuffles on the aggregate selectivity score. |
| Direct output control | A calibration-matched question-mark logit penalty was more selective on the one-step punctuation metric than each of the five tested mechanisms. All five paired confidence intervals for the brush's advantage were below zero. |
| Expert weights as PNG | All 64 tested matrices round-tripped bit for bit. The best tested PNG encoding was 2.5% larger and took 2.6 times as long to decode as byte-shuffled Deflate in the measured CPU run. This used a separate Tiny Diffusion Gemma checkpoint. |

Sources for the table are the [native-layout run](expert-brush/direct-weights/results.json), [arranged-layout run](expert-brush/arranged-weights/results.json), [frozen two-region run](expert-brush/two-behaviors-frozen/results.json), [five-mechanism comparison](expert-brush/five_results.json), and [codec benchmark and reproduction notes](README.md).

The arranged canvas put weights into tiles using an estimated attenuation score from calibration prompts. A stroke therefore combined a precomputed ranking with a spatial mask. The arrangement test compared that edit with native and shuffled layouts. How much the visual layout helps a human apply the same ranked edit remains an open question. Earlier experiments found local effects under several intervention mechanisms, and a learned expert update produced “sad!” on 24 of 48 held-out stems when both regions were painted. Its sadness stroke exceeded the off-target limit. [Arrangement code](expert-brush/arrange_weights.py) · [Learned-update result](expert-brush/two-behavior-routed/results.json)

The editing results cover one small language-model checkpoint, selected layers or experts, and a narrow set of behaviors. The output penalty comparison is specific to a lexical punctuation target. The codec result concerns the tested encodings and hardware. A learned spatial representation, different checkpoints, and human editing performance are outside the evidence from these runs.

## What the repository preserves

- **Five-layer neural editor.** A 420-weight model with a hard router and two ReLU experts. The canvas and labeled table edit the same bytes, run the same Rust inference, and reopen the same `.paintmodel` files.
- **Two model intervention demos.** Tiny Gemma stores the pinned tensors and tokenizer with two editable attenuation masks. The attention editor records a head fade across generation steps. Local-worker parity tests compare exact token IDs and decoded text against the prototypes.
- **An unrun human study.** Counterbalanced canvas and table authoring trials expose 24 fixed probes and score 76 held-out contexts. Blind Remix gates editing on comprehension and pre-edit predictions. Automated tests verified the workflow and artifact handoff. No participant outcomes are reported.
- **Reusable controls.** The experiment files retain prompt splits by family, edit budgets, native and norm-matched shuffle comparisons, simple output baselines where applicable, paired uncertainty estimates, and the original pass rules. The repository also retains the generated text, token IDs, pixel maps, and runners needed to inspect the results.

Start with the [editor setup and parity checks](../README.md#build-and-run) or the [research index](README.md).

## Disposition

Pretrained-weight raster editing is closed for this project. Training with a spatial loss, gradient routing, and a human-versus-agent weight-programming study were considered and left parked. The retained study harness is infrastructure for a future comparison. The results in this repository come from the model experiments and engineering verification.
