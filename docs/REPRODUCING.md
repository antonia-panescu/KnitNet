# Reproduce the evaluations

KnitNet first generates candidate RNA sequences, then searches for edits that improve
their predicted structures. An evaluation compares these predictions with the target
structures. Install the environments, model weights and tools as described in the
[README](../README.md) before running the commands below.

## Check the evaluation datasets

The command-line names correspond to the datasets listed in the README. This checks
target counts, structures and file checksums without running a model:

```bash
for dataset in openknot57 eterna100 rfam_learn rfam_taneda pseudobase339 ablation500; do
  python -m src.evaluation.cli verify-data --benchmark "$dataset"
done
```

## Evaluate a secondary-structure dataset

Each target runs in two stages. `roots` generates 96 starting sequences and scores them
with the dataset's folding model. `cell` runs one target and variant, searching from
those sequences. The search budget comes from `data/evaluation/manifest.json`. Generating
and scoring the starting sequences are outside that budget. Search stops at the first
sequence whose predicted structure matches the target exactly.

These commands check one Eterna100 target. `--smoke` limits search to 30 seconds and
writes to `outputs/evaluation/eterna100/smoke/`:

```bash
python -m src.evaluation.cli evaluate --benchmark eterna100 --target-index 0 \
  --stage roots --smoke
python -m src.evaluation.cli evaluate --benchmark eterna100 --target-index 0 \
  --stage cell --smoke
```

Without `--smoke`, the same commands use the full budget and write to
`outputs/evaluation/<dataset>/production/`. Existing runs are never replaced. Repeat both
stages for target indices `0` through `count - 1`, as shown in the README, then summarize:

```bash
python -m src.evaluation.cli summarize --benchmark eterna100
```

The summary reports solved targets, the area under the solved-targets-versus-time curve,
the mean time to solve and the mean best base-pair Jaccard similarity. Unfinished or
failed targets stay in the denominator and are counted separately. Solved counts are
lower bounds until every target is complete, and averages are reported only then.

The default `full` variant combines generator initialization and search. `--variant`
selects another variant from `configs/evaluation.json`:

| Variant | What changes |
|---|---|
| `full` | Generator initialization followed by search |
| `generator96` | Evaluate the 96 starting sequences without search |
| `random_roots` | Search from random starting sequences |
| `random_scope` | Choose where to edit randomly |
| `no_surrogate` | Remove the model that ranks proposed edits |
| `fixed_problem` | Keep the repair objective fixed during search |
| `no_beam` | Remove the reserved set of search proposals |
| `linear` | Replace the edit-ranking model with a linear model |
| `sampling` | Draw more generator samples instead of editing sequences |

`random_roots` needs its own `roots` stage with the same `--variant`.

## Run the ablations

The ablations measure the contribution of each search component on 500 targets from
RNAcentral, listed in `data/evaluation/ablation500.csv`. `configs/ablation500_protocol.json`
specifies the targets, the starting sequences, generator sampling, the search settings,
the timing rules and the metrics.

Every variant that starts from the generator reuses the same 96 saved starting sequences
per target, installed from `assets/ablation-initialization.zip` as described in the
README. Their predicted structures and scores are saved alongside the sequences, and the
runner checks the predicted structures before use. These starting sequences already
solve 139 of the 500 targets exactly. Such targets count as solved at time zero.

`--arm` selects a variant by its configuration identifier:

| Variant | What changes |
|---|---|
| `full_pat4` | Generator initialization followed by search (default) |
| `generator_only` | Evaluate the 96 starting sequences without search |
| `continued_sampling` | Draw more generator samples instead of editing sequences |
| `random_roots_pat4` | Search from random starting sequences |
| `random_repair_scope` | Choose where to edit randomly |
| `without_surrogate` | Remove the model that ranks proposed edits |
| `fixed_repair_problem` | Keep the repair objective fixed during search |
| `without_protected_beam` | Remove the reserved set of search proposals |
| `ridge_surrogate` | Replace the edit-ranking model with a linear model |

Continued sampling replays the initial random draws before producing new samples.
Random initialization builds its own starting sequences from the seed in the protocol.

Search has 3,600 seconds per target and variant after initialization. The clock starts
immediately before the first search proposal or the first new generator batch. It covers
proposal generation, fitting the edit-ranking model, continued sampling, RibonanzaNet-SS
verification and bookkeeping. It excludes environment startup, model loading and
rescoring of the reused starting sequences. Only batches completed by a time boundary
count toward it, and search stops at the first exact solution. Search guides repairs with
the eight structural constraints closest to violation across the starting sequences.
When grouping constraints, it includes competing pairings observed in at least 10% of
the starting sequences. These settings are in `configs/repair_descriptor.json`.

Results go to `outputs/ablation500/production/`, and `--smoke` runs go to
`outputs/ablation500/smoke/`. Existing runs are never replaced, and no command submits
scheduler jobs.

`python -m src.evaluation.ablation_summary` reports progress. With `--report <directory>`
it also writes the per-target results, the aggregate CSV and the LaTeX table. The report
requires complete results for all nine variants over all 500 targets. The summary counts
solved targets at 5, 10, 15, 30, 45 and 60 minutes, the area under the
solved-targets-versus-time curve over 60 minutes, the median time to the first exact
solution and the mean best base-pair Jaccard similarity at 60 minutes. Unfinished or
failed targets stay in the denominator. Solved counts are lower bounds until every run is
complete, and the averages are reported only then.

## Reproduce 3D design

The [3D guide](design3d.md) describes preparation, generation, search, folding and
scoring for the 64 targets in `data/design3d/`, including the three seeds used in the
paper.

## Scope

This repository does not include the per-target result files behind the paper's tables.
Comparison methods have adapters in `src/benchmarks/`, and their third-party sources and
environments are installed separately, as described in [comparison
methods](BASELINES.md). The generator was pretrained on a corpus derived from RNAcentral,
which will be released at a later date. The [generation guide](GENERATION.md) describes
how to load the checkpoint and generate sequences.

For OpenKnot57 and PseudoBase++339, initialization uses the paper's per-target,
per-strategy RNG convention: the base seed, original dataset namespace, zero-based
index in the complete target panel, and strategy `T0.8_s32_k2` determine the seed.
The generator is seeded once for all 96 samples, generated in batches of 32 without
reseeding between batches. The historical dataset namespaces in
`configs/evaluation.json` are part of that seed definition and must be preserved.
The derived seed is recorded in each root summary. Outputs created with the older
per-batch RNG convention must use a separate output directory and cannot be reused
as initialization for the corrected protocol.

Entry date: 2026-09-25. The previous public runner incorrectly used a per-batch
sampling stream from an earlier experiment. This correction restores the paper's
initialization convention; fresh full-benchmark numerical validation is pending.
Matching seeds alone does not establish identical outcomes across hardware and
software environments.
The correction was checked against the original paper evaluation function: all
396 registered target seeds matched, and all 96 real-checkpoint samples matched
on a synthetic CPU regression target across all three generation batches. This
is a sampling-code check, not a rerun of the paper benchmark.

The ablation runner uses the current versions of two evaluation and search helpers,
which differ from the versions that produced the paper's ablation runs.

## Tested environment

The README instructions were tested on 2026-09-24 in a fresh clone on Linux x86-64 with
one NVIDIA H200 GPU:

- **Installation.** Both environments installed with all packages compatible. The
  archives in `assets/` joined, passed their checksums and extracted. The
  RibonanzaNet-SS weights had the checksum that the README requires for the download
  from the authors' distribution. The dataset checks and `python -m src.design3d doctor`
  passed.
- **Secondary-structure design.** Smoke and full-budget runs completed on Eterna100 and
  OpenKnot57, and `summarize` reported partial results as lower bounds. A 30-second
  search on the first, middle and last targets of each of the five datasets completed
  for all 15 targets. Exact solutions rose from 5 to 9, and the best base-pair Jaccard
  similarity improved on five of the six remaining targets.
- **Ablations.** The installed starting sequences matched the registered checksum, the
  48,000 rows and the 139 exact targets. The dry run, 30-second runs of all nine
  variants, a full-budget run and the summary completed. The summary's report mode
  declined incomplete results.
- **Determinism.** Repeating a run reproduced the 96 starting sequences and the search
  trajectory exactly. Only wall-clock times differed.
- **3D design.** `prepare` on the 64 targets in `data/design3d/` reproduced the paper's
  sequences and DSSR structures for all 64. With `--smoke-samples 2`, the example and a
  one-target run for each of the three seeds completed generation, search, folding and
  scoring.
- **Generation.** On GPU, `python -m src.inference.generate` reproduced the evaluation's
  96 starting sequences exactly for targets from three datasets. It also ran on CPU,
  where a different random-number stream gives different sequences.
- **Other commands.** The ViennaRNA comparison dry run and the `--help` of the
  comparison-method modules passed.

These tests used individual targets and shortened search budgets. They do not repeat the
full-budget runs over complete datasets or the full 96-candidate 3D benchmark.

### Reported evaluation seeds

The paper reports seeds `42`, `731`, and `2718`. Evaluation defaults to seed `42`.
To reproduce another seed, pass `--seed 731` (or `--seed 2718`) to every
`evaluate` and `summarize` command, and use a distinct output directory, such
as `--output outputs/seed_731`. The selected seed controls both generator
initialization and search; root archives from a different seed are rejected.
The frozen 500-target ablation has its own registered seed-42 protocol.
