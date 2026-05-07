# Competence-Based Evaluation

Code accompanying our NeurIPS 2026 Datasets & Benchmarks track submission. This
repository contains the dataset generator, evaluation harness, and fine-tuning
pipeline for an **invariance benchmark**: given logical ordering constraints
(e.g. *Alice is in front of Bob*), models should produce the same answer
regardless of how the constraints are phrased (*Bob is behind Alice*).

The released data is hosted on the Hugging Face Hub:

> **Dataset:** [`jizej/Competence-Based-Evaluation`](https://huggingface.co/datasets/jizej/Competence-Based-Evaluation)

The HF repo bundles three evaluation subsets (`eval_pos`, `eval_pos_largeN`,
`eval_depth`) and two SFT subsets (`sft_full`, `sft_noleak`). Pull them with:

```python
from datasets import load_dataset

eval_pos = load_dataset("jizej/Competence-Based-Evaluation", "eval_pos")
sft = load_dataset("jizej/Competence-Based-Evaluation", "sft_noleak")
```

See the dataset card on HF for the schema and per-subset row counts.

## Setup

Requires Python >= 3.11 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

API keys for hosted models are read from environment variables (`OPENAI_API_KEY`,
`ANTHROPIC_API_KEY`, `VLLM_API_KEY`); see the configs in [`configs/`](configs/).

## Repository layout

```
configs/                       per-model JSON eval configs
data/
  entities.json                pool_key -> [name, ...] (curated/Wikidata/Wikipedia)
  entities_with_values.json    includes ground-truth values for each entity
  animals.json                 small animal pool used by question_generation
docs/
  paper_methodology_experiments.md
  report.md
invariance_bench/              importable package
  config.py                    EvalConfig + JSON config loader
  async_gpt_utils.py           async OpenAI wrapper (rate-limited)
  eval_utils.py                dataset loading, scoring, output paths
  scoring.py                   yes/no extraction + reconstruction metrics
  question_generation.py       question and ordering generation
  generate_entities.py         fetch & cache entity pools (Wikidata/Wikipedia)
notebooks/
  visualize_results.ipynb      result visualization
scripts/                       runnable entry points (see below)
```

## Reproducing the benchmark

### 1. Pull the released data (recommended)

```python
from datasets import load_dataset
ds = load_dataset("jizej/Competence-Based-Evaluation", "eval_pos")
```

The `original` and `equivalent` splits are aligned row-for-row: row `i` of each
split describes the same underlying ordering with different surface phrasings
and shares the same ground-truth answer.

### 2. Or regenerate from source

Entity pools (cached on disk):

```bash
uv run python -m invariance_bench.generate_entities --download-only  # populates .entity_cache/
uv run python -m invariance_bench.generate_entities                  # writes data/entities*.json
```

`data/entities.json` and `data/entities_with_values.json` are bundled in this
repo, so the above is only needed if you want to refresh from Wikidata.

Datasets (yes/no transitive-closure questions, paired across phrasings):

```bash
uv run python scripts/generate_dataset.py
uv run python scripts/generate_heldout_dataset.py        # held-out pos / depth eval
uv run python scripts/generate_training_data.py --shuffle-names-display \
    --filename-prefix invariance_sft_noleak               # SFT (matches sft_noleak)
```

### 3. Evaluate a model

OpenAI-compatible endpoints (vLLM, OpenAI, OpenRouter, etc.):

```bash
uv run python scripts/eval_openai_compat.py --config configs/gpt-4o.json
```

OpenAI Batch API (cheaper for large runs):

```bash
uv run python scripts/eval_gpt_generate_batch_request.py --config configs/gpt-5.json
# submit the resulting JSONL via the OpenAI batch dashboard or scripts/submit_batches.py
uv run python scripts/score_gpt_batch_request.py \
    --model gpt-5 \
    --org-batch-response data/batch_output/gpt-5_org_batch_output.jsonl \
    --eqv-batch-response data/batch_output/gpt-5_eqv_batch_output.jsonl
```

Anthropic Batch API:

```bash
uv run python scripts/eval_anthropic_generate_batch_request.py --config configs/claude-opus-4-7.json
uv run python scripts/score_anthropic_batch_request.py --config configs/claude-opus-4-7.json
```

Direct (sequential, no batch API) for small smoke runs:

```bash
uv run python scripts/eval_direct.py --config configs/gpt-4o-mini.json
```

Each evaluation writes timestamped JSONL outputs under `experiments/eval_{display_name}/`.

### 4. Fine-tune

```bash
# Train QLoRA on the (no-leak) SFT data; config is set up for Qwen3.5-9B
uv run python scripts/train_lora_sft.py
# Serve the adapter through vLLM
bash scripts/serve_lora_vllm.sh
```

### 5. Analyze and plot

```bash
uv run python scripts/collate_results.py
uv run python scripts/make_tables.py
uv run python scripts/significance_tests.py
uv run python scripts/plot_all_models.py
```

`notebooks/visualize_results.ipynb` walks through the per-model invariance and
accuracy curves used in the paper.

### 6. Re-upload the dataset to your own HF repo

```bash
uv run hf auth login
uv run python scripts/upload_to_hf.py --repo-id <user>/<repo-name>
```

## Citation

Citation to be added on camera-ready release.

## License

Code is released under the Apache 2.0 license (see [`LICENSE`](LICENSE)). The
dataset on Hugging Face is released under CC BY 4.0; entity names sourced from
Wikidata/Wikipedia retain their original licenses (CC0 / CC BY-SA).
