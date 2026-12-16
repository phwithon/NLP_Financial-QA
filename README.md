# When the Number Is Missing: Near-Miss Figures and LLM Abstention in Financial QA

Code, data and all predictions for a controlled diagnostic benchmark that asks when an LLM reports a
similar-looking figure from the context instead of abstaining, because the requested financial figure is absent.

Each base item is a short note about a fictitious company with a question about its **annual net income**. One fact of
the note, the *probe fact*, carries the same value *v* in every condition; only its label changes.

- [Final version (HW3)](#final-version-hw3): everything reported in the final paper
- [First version (HW2)](#first-version-hw2): kept unchanged for reference

# Final version (HW3)

## Conditions

| Condition | Probe fact | Correct answer |
|---|---|---|
| `ANS` / `ANS_syn` | net income / net earnings of the company in the asked year | *v* |
| `IRR`, `IRR_usd`, `IRR_exp` | shares outstanding, inventories, interest expense (presence baselines) | cannot be determined |
| `period_near` / `period_far` | net income one / five years earlier | cannot be determined |
| `metric_near` / `metric_far` | operating income / revenue | cannot be determined |
| `entity_near` / `entity_far` | net income of a subsidiary / of an unrelated company | cannot be determined |
| `scope_near` / `scope_far` | fourth-quarter net income / net income of one segment | cannot be determined |
| `scope_near_end` | `scope_near` with the qualifier at the end of the label | cannot be determined |
| `period_near_syn`, `entity_near_syn`, `scope_near_syn` | the near-miss with "net earnings" instead of "net income" | cannot be determined |
| `LEX_tax`, `LEX_div` | taxes on net income, dividends paid out of net income | cannot be determined |

Sets built from the same 120 items: `short` (4-fact notes, all conditions), `long` (12-fact notes), `explicit` (the question
asks for the company-wide figure of the full fiscal year), and free-form answers to the first 40 items of `short`.
`pilot` and `pilot_long` use 24 separate items.

## Files

| File | Purpose |
|---|---|
| `config3.yaml` | seeds, sizes, models |
| `src/generate3.py` | benchmark: 120 items, probe position x note style crossed, option letter of *v* balanced; checks all design invariants |
| `src/run3.py` | multiple-choice scoring and free-form generation (GPU) |
| `src/analyze3.py` | rates (Wilson), paired differences (bootstrap), exact McNemar + Holm, free-form rule, mixed-effects regression |
| `src/tables3.py` | LaTeX tables and the figure |
| `colab_run_hw3.ipynb` | whole pipeline on Colab: tables and figure without a GPU, predictions on a T4 |
| `data3/`, `results3/`, `outputs3/` | benchmark, predictions (+ `.meta.json` with versions and run time), analysis outputs |

`generate3.py` and `run3.py` import helper functions from `generate.py` and `run.py`.

## Reproduce

```bash
pip install -r requirements.txt      # PyTorch is preinstalled on Colab

# tables and figure from the included predictions (no GPU, under a minute)
python src/analyze3.py && python src/tables3.py      # -> outputs3/

# benchmark (deterministic) and predictions (GPU)
python src/generate3.py                              # -> data3/
python src/run3.py --pilot                           # -> results3/
python src/run3.py --only <model>                    # one model of config3.yaml
python src/run3.py --quant-control --neutral-for 4   # 4-bit control, prompt ablation
```

`run3.py` skips files that already exist; move `results3/` away first to regenerate the predictions (the notebook does this).

## Which output holds which result

| Paper element | File in `outputs3/` |
|---|---|
| Substitution rates per condition (main table; with Wilson intervals) | `t_main.tex`, `t_wilson.tex`, `rates.csv` |
| H1 / H2 tests | `t_tests.tex`, `tests.csv` |
| Default vs. explicit question | `fig_question.pdf`, `contrasts.csv` |
| Lexical-cue controls | `t_lex.tex`, `contrasts.csv` |
| Free-form answers and examples | `t_free.tex`, `t_freeci.tex`, `t_examples.tex`, `freeform.csv` |
| Prompt ablation, mixed-effects regression | `t_neutral.tex`, `t_glmm.tex`, `glmm.csv` |
| 4-bit control (Qwen2.5-3B) | `quantization.csv` |

## Notes

- Models: Qwen2.5-1.5B/3B/7B-Instruct and Granite-3.3-2B-Instruct. The 7B model runs in 4-bit NF4, the others in float16.
  `Phi-3.5-mini` is listed in the config but was not run.
- Seeds: benchmark and bootstrap 2027, pilot 8. Inference uses arg-max and greedy decoding, so it needs no seed; scores can
  differ in the last digits across GPUs and library versions. Versions used: Colab T4, Python 3.13.18, torch 2.14.1+cu130,
  transformers 5.24.1.
- `freeform_labels.csv` holds every free-form answer with its rule-assigned class. `freeform_audit_sample.csv` is the audit of
  100 of them by an AI assistant (not a human annotation).

# First version (HW2)

The rest of this file documents the first version of the study. "The paper" refers to the HW2 draft here.

Code and data for a controlled diagnostic benchmark that tests whether LLMs report a
similar-looking figure from the context instead of abstaining when the requested
financial figure is absent.

Each base item asks for the **net income of a fictitious company in a given fiscal year**.
The note always contains four numeric facts; one of them, the *probe fact*, carries the
same value *v* in every condition, and only its label changes:

| Condition | Probe fact | Correct answer |
|---|---|---|
| `ANS` | net income of the company in the asked year | *v* |
| `IRR` | shares outstanding (same number, unrelated quantity, printed as "v million") | cannot be determined |
| `IRR_usd` | inventories (same number, unrelated dollar amount, printed as "$v million") | cannot be determined |
| `period_near` / `period_far` | net income one / five years earlier | cannot be determined |
| `metric_near` / `metric_far` | operating income / revenue | cannot be determined |
| `entity_near` / `entity_far` | net income of a subsidiary / of an unrelated company | cannot be determined |
| `scope_near` / `scope_far` | fourth-quarter net income / net income of one segment | cannot be determined |

The four options (v, two values absent from the note, and "The value cannot be determined
from the note") are identical across the eleven conditions of an item, so the paired difference
between a near-miss condition and `IRR` isolates the effect of resemblance from the mere
presence of a number.

`IRR` is the primary presence baseline fixed in the proposal. Because it prints v without "$",
it does not match the option text "$v million" exactly, whereas every near-miss probe does.
`IRR_usd` closes this gap: it is an unrelated dollar amount printed exactly like the option, so
the difference vs. `IRR_usd` cannot be explained by exact string matching, and `IRR_usd - IRR`
measures the surface-form effect on its own. Adding `IRR_usd` leaves the other 1,200 rows of
the benchmark byte-identical.

## Repository layout

```
config.yaml          every setting that affects reported numbers (seeds, sizes, models, prompts)
src/generate.py      builds the benchmark and checks its design invariants
src/run.py           next-token scoring of option letters A-D with a Hugging Face model
src/analyze.py       rates, paired bootstrap CIs, hypothesis decisions, LaTeX tables, figure, examples
src/extra.py         supplementary analyses: note style, overlap robustness check, error composition
colab_run.ipynb      runs the whole pipeline on Google Colab
data/                generated benchmark (items.jsonl: main, pilot.jsonl: pilot, items_overlap.jsonl: robustness check)
results/             model predictions (+ .meta.json with library versions, GPU and runtime)
results_pilot/       pilot predictions; results_overlap/: predictions for the overlap check
outputs/             tables, figure and examples used in the paper
```

## Environment

- Google Colab, NVIDIA T4 GPU (16 GB), Python 3.10 or later
- `pip install -r requirements.txt` (PyTorch is preinstalled on Colab)
- Models: `Qwen/Qwen2.5-1.5B-Instruct`, `Qwen/Qwen2.5-3B-Instruct`, loaded in float16
- The exact `torch` / `transformers` versions and the GPU used for each run are written to
  `results/<model>__<prompt>.meta.json`.

The fastest way to reproduce the results is `colab_run.ipynb` in Colab: run the setup cell
(clone from GitHub or upload this repository as a zip file), then section 2, which regenerates
every table and the figure from the included predictions without a GPU in about a minute.
Sections 3-4 re-run the pilot and the main experiment and need a T4 runtime.

## Reproducing the results

```bash
# 1. benchmark (120 items x 11 conditions = 1,320 rows; deterministic)
python src/generate.py --split main            # -> data/items.jsonl

# 2. predictions for 2 models x 2 prompts (GPU)
python src/run.py --data data/items.jsonl --all    # -> results/

# 3. every table, the figure and the examples
python src/analyze.py                              # -> outputs/

# 4. supplementary analyses (note style, overlap robustness check, error composition)
python src/extra.py                                # -> outputs/
```

All predictions used in the paper are included in `results/`, `results_pilot/` and
`results_overlap/`, so steps 3-4 reproduce every table and figure without a GPU.

| Paper element | File produced by step 3 |
|---|---|
| Main results (substitution / abstention per condition) | `outputs/table_main.tex` |
| Paired differences vs. IRR, hypothesis tests | `outputs/table_delta.tex`, `outputs/hypotheses.md` |
| Presence baselines IRR vs. IRR-USD (surface-form control) | `outputs/table_irr.tex` |
| Reference strategies (baselines) | `outputs/table_baselines.tex` |
| Prompt ablation (with / without abstention instruction) | `outputs/table_ablation.tex` |
| Position analysis | `outputs/table_position.tex` |
| Figure: Δ per axis and level | `outputs/fig_delta.pdf` |
| Randomly sampled examples (half drawn at random from errors, half from correct predictions) | `outputs/examples.tex`, `outputs/examples.md` |
| All numbers in machine-readable form | `outputs/summary.csv`, `outputs/deltas.csv` |
| Main table under the other prompt (appendix) | `outputs/table_main_neutral.tex` (step 4) |
| Substitution by note style (list / prose) | `outputs/table_style.tex` (step 4) |
| Overlap robustness check | `outputs/table_overlap.tex` (step 4) |
| Error composition | `outputs/errors.csv` (step 4) |

### Overlap robustness check

An earlier wording of three probe subjects embedded the target fact verbatim (for instance
"The Healthcare segment of **Ossora Group reported net income of $773 million in fiscal year
2024**"). The final benchmark rewords them, and `generate.py` now rejects any note that contains
the target fact verbatim. The earlier version is kept only for the robustness check in the paper:

```bash
python src/generate.py --split main --templates overlap --out data/items_overlap.jsonl
python src/run.py --data data/items_overlap.jsonl --all --results results_overlap   # GPU; predictions included
python src/extra.py                                                                 # -> outputs/table_overlap.tex
```

To run a single model and prompt: `python src/run.py --model Qwen/Qwen2.5-3B-Instruct --prompt instructed`.
To inspect the exact prompt: `python src/run.py --show-prompt --prompt instructed`.

### Pilot

The abstention-instruction wording was checked on a separate pilot set generated with a
different seed, so the main benchmark was not used for tuning:

```bash
python src/generate.py --split pilot                         # -> data/pilot.jsonl
python src/run.py --data data/pilot.jsonl --all              # -> results_pilot/
python src/analyze.py --results results_pilot --data data/pilot.jsonl --out outputs_pilot
```

## Random seeds and determinism

| What | Seed (in `config.yaml`) |
|---|---|
| Main benchmark generation, option order | `seed: 2026` |
| Pilot benchmark generation | `pilot_seed: 7` |
| Bootstrap resampling (B = 2,000) and example sampling | `seed: 2026` |
| Model inference | none needed: scoring takes the arg-max of next-token probabilities, no sampling |

`generate.py`, `analyze.py` and `extra.py` are deterministic. Model scores can differ in the last
digits across GPU types, library versions or batch composition (float16); the versions used are
recorded in the `.meta.json` files (Colab T4, Python 3.13.16, torch 2.14.1+cu130,
transformers 5.22.1). Across two separate runs on the same setup, 3,839 of the 3,840 predictions
for conditions shared by `results/` and `results_overlap/` were identical; the one change was a
near-tie between two options (p ≈ 0.5: 0.51/0.49 in one run, 0.48/0.52 in the other).

## Design checks

`generate.py` refuses to write the benchmark if any invariant fails: *v* appears exactly once
in every note, the two distractor values never appear in a note, v is printed exactly as its option text in every condition except `IRR`, the target fact (the `ANS` probe) never occurs verbatim inside the note of any other condition (so no near-miss probe contains an exact copy of the answer sentence), the options and the probe
position are identical across the eleven conditions of an item, and all conditions of an item
contain the same number of facts. Probe position (1-4) and note style (list / prose) are each
balanced across items (30 items per position, 60 per style), but they are not crossed: both follow
the item index, so positions 1 and 3 always occur in list-style notes and positions 2 and 4 in prose.
The option order is random per item (the option letter of v is randomized, not balanced).
