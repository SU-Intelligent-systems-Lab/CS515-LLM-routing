# RouteLLM Reproduction

This project reproduces RouteLLM-style cost-aware LLM routing. The current
implementation covers typed configuration, Pydantic dataset contracts, raw
Hugging Face data fetching, normalized training dataset construction, exact
paper-aligned training variants, fixed-size MMLU/GSM8K evaluation subsets,
multi-seed random/oracle routers, the paper-aligned similarity-weighted ranking
router, the paper-aligned BERT classifier router, routed evaluation plots, and
router diagnostics.

## Setup

```bash
uv sync
cp .env.example .env
```

Fill Foundry OpenAI values in `.env` before running cloud inference stages.
`AZURE_OPENAI_ENDPOINT` should be the `/openai/v1` endpoint, for example
`https://your-resource.services.ai.azure.com/openai/v1`.
The configured evaluation models include `ministral-3b`, `gpt-5.4-nano`,
`gpt-5.4-mini`, and `gpt-5.4`. Set
`AZURE_OPENAI_MINISTRAL_3B_DEPLOYMENT` to the Microsoft Foundry deployment name
for the Ministral 3B model, currently `Ministral-3B`.

## Dataset Pipeline

Fetch raw RouteLLM training sources and embeddings:

```bash
uv run python -m routellm.dataset.train.fetch_raw_data
```

Construct normalized pairwise preference samples:

```bash
uv run python -m routellm.dataset.train.construct_d_arena
uv run python -m routellm.dataset.train.construct_d_judge
uv run python -m routellm.dataset.train.construct_d_gold
```

Build paper-aligned variants:

```bash
uv run python -m routellm.dataset.train.build_training_variants
```

Build default evaluation subsets:

```bash
uv run python -m routellm.dataset.eval.mmlu_eval_dataset
uv run python -m routellm.dataset.eval.gsm8k_eval_dataset
```

Use `--force` on data-producing scripts to overwrite existing artifacts.

## Evaluation Inference Cache

Run missing Foundry generations and prompt embeddings for the configured
datasets and models:

```bash
uv run python -m routellm.llm.eval_prompts --datasets all
```

To retrieve only the new Ministral 3B generations against the existing MMLU and
GSM8K evaluation samples:

```bash
uv run python -m routellm.llm.eval_prompts --datasets mmlu gsm8k --models ministral-3b --skip-embeddings --limit 1000
```

Add `--force` only when you intentionally want to replace existing
`ministral-3b` rows for the selected samples.

The runner is sample-first and idempotent: it skips existing cache rows and
keeps going if one model request fails for one sample. To run a small smoke
test first:

```bash
uv run python -m routellm.llm.eval_prompts --datasets mmlu --limit 5
```

Validate the cache after inference:

```bash
uv run python -m routellm.llm.validate_inference_cache --datasets all --models ministral-3b --limit 1000
```

Analyze LLM base results and explore routing opportunity:

```bash
uv run python -m routellm.analysis.analyze_eval_results --datasets all
```

To focus only on the main Ministral 3B to GPT-5.4 pair:

```bash
uv run python -m routellm.analysis.analyze_eval_results --datasets all --models ministral-3b gpt-5.4 --pairs ministral-3b:gpt-5.4
```

Build SW-ranking indexes for the paper training variants:

```bash
uv run python -m routellm.routers.sw_ranking.index --variant arena --force
uv run python -m routellm.routers.sw_ranking.index --variant arena_gold --force
uv run python -m routellm.routers.sw_ranking.index --variant arena_judge --force
```

`sw_ranking` is the official RouteLLM weighted-Elo/tier method: it uses full
pairwise battle rows, computes global Elo ratings, clusters models into 10
tiers, and solves a local weighted Elo problem at inference time.

Train Matrix Factorization checkpoints for the paper training variants:

```bash
uv run python -m routellm.routers.matrix_factorization.train --variant arena
uv run python -m routellm.routers.matrix_factorization.train --variant arena_gold
uv run python -m routellm.routers.matrix_factorization.train --variant arena_judge
```

MF trains on oriented strong/weak preference rows from the runtime router data
loader. It scores evaluation prompts with the paper GPT-4/Mixtral anchor pair,
then transfers that score to route the project's GPT-5.4 model pairs through
cached-output simulation.

Train BERT classifier checkpoints for the paper training variants:

```bash
uv run python -m routellm.routers.bert.train --variant arena
uv run python -m routellm.routers.bert.train --variant arena_gold
uv run python -m routellm.routers.bert.train --variant arena_judge
```

BERT fine-tunes `bert-base-uncased` on prompt text only. It uses the
paper-oriented strong/weak preference rows and defaults to the paper tie policy,
where ties are treated as weak-side wins for the binary strong-win predictor.
The paper-default training setup uses max sequence length 512, batch size 16,
learning rate `1e-5`, weight decay `0.01`, and `--max-steps 2000`. Shorter
smoke-test runs can be created with `--max-steps` or `--limit-training-rows`,
and those checkpoints are marked non-final in metadata.

Generate router predictions. `all` includes random, oracle, official
SW-ranking, Matrix Factorization, and BERT after trainable checkpoints exist.
Random writes 50 deterministic seed variants by default so evaluation can
report paper-style mean and 95% CI. SW-ranking writes MMLU predictions for
`arena` and `arena_gold`, and GSM8K predictions for `arena` and `arena_judge`.
MF and BERT use the same dataset-specific training variant convention.

```bash
uv run python -m routellm.routers.generate_predictions --datasets all --routers all
```

To generate only the new main-pair prediction caches after Ministral 3B
generations are complete:

```bash
uv run python -m routellm.routers.generate_predictions --datasets all --routers random oracle sw_ranking matrix_factorization bert --models ministral-3b gpt-5.4 --pairs ministral-3b:gpt-5.4 --random-seed-count 50
```

To regenerate only the random baseline with 50 seeds:

```bash
uv run python -m routellm.routers.generate_predictions --datasets all --routers random --random-seed-count 50 --force
```

To generate one SW-ranking prediction cache directly:

```bash
uv run python -m routellm.routers.sw_ranking.eval --dataset mmlu --variant arena_gold --weak-model gpt-5.4-mini --strong-model gpt-5.4
```

To generate MF prediction caches directly:

```bash
uv run python -m routellm.routers.matrix_factorization.eval --dataset mmlu
uv run python -m routellm.routers.matrix_factorization.eval --dataset gsm8k
```

To generate BERT prediction caches directly:

```bash
uv run python -m routellm.routers.bert.eval --dataset mmlu
uv run python -m routellm.routers.bert.eval --dataset gsm8k
```

Evaluate routed call-performance curves, CPT, APGR, and improvement over random:

```bash
uv run python -m routellm.analysis.evaluate_routers --datasets all
```

To evaluate only the main Ministral 3B to GPT-5.4 pair:

```bash
uv run python -m routellm.analysis.evaluate_routers --datasets all --models ministral-3b gpt-5.4 --pairs ministral-3b:gpt-5.4
```

Router evaluation writes flat summary files plus split report-ready outputs
under `data/analysis/router_evaluation/latest/results/` and
`data/analysis/router_evaluation/latest/plots/`.

Primary `apgr` is the RouteLLM-style normalized trapezoidal AUC over the PGR
curve. The legacy 10-point mean is retained as `apgr_decile_mean`, and
`apgr_improvement_over_random` is reported as relative improvement over the
random baseline.

When random seed variants are present, evaluation appends
`random/multi_seed_mean` rows with 95% confidence intervals and uses that
aggregate baseline for report-facing improvements and comparison plots.

The all-router comparison plots use the augmented learned-router training
variant for each dataset: `arena_gold` for MMLU and `arena_judge` for GSM8K.
Dedicated SW variant comparison plots are written under
`data/analysis/router_evaluation/latest/plots/comparisons/sw_training_variants/`.
Dedicated MF variant comparison plots are written under
`data/analysis/router_evaluation/latest/plots/comparisons/mf_training_variants/`.
Dedicated BERT variant comparison plots are written under
`data/analysis/router_evaluation/latest/plots/comparisons/bert_training_variants/`.
The oracle router remains available in CSV metrics and reports, but it is
omitted from every plot-facing comparison to keep figures readable.

## Router Diagnostics

Run diagnostics for SW-ranking behavior and random seed variance:

```bash
uv run python -m routellm.analysis.router_diagnostics.diagnose_router_scores --datasets all
```

Diagnostics write CSVs, publication-ready plots, and a Markdown report under
`data/analysis/router_diagnostics/latest/`, with timestamped copies under
`data/analysis/router_diagnostics/runs/{run_id}/`.

Key outputs include full pairwise training outcome summaries, router score
distributions, score-by-opportunity-group tables, AUROC/AP ranking-quality checks,
benchmark-to-training embedding similarity, formal embedding/weight diagnostics,
nearest-neighbor examples, row-to-embedding alignment checks, and random seed
variability.

## Validation

```bash
uv run python -m unittest discover
uv run python -m compileall src/routellm tests
uv run python -m routellm.analysis.router_diagnostics.diagnose_router_scores --datasets all
```
