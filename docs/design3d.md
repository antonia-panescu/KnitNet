# 3D RNA inverse design with KnitNet

This workflow designs RNA sequences for an experimental 3D structure. It uses DSSR, a
structure-analysis tool, to extract base pairs from atomic coordinates. The
**generator** proposes sequences from those base pairs. Optional **search** then edits
and ranks sequences: RibonanzaNet-SS predicts base-pairing errors, and RhoFold+ predicts
3D coordinates to measure agreement with the target. The generator's weights stay fixed
throughout this process.

US-align compares predicted structures with the target for final scoring. The example
below runs the workflow on one RNA chain. The paper's 64 targets are in
[`data/design3d/`](../data/design3d/).

## Setup

Create both environments and install the model weights and tools with steps 1 and 2 of
the [README](../README.md), then check the assets:

```bash
python -m src.design3d doctor --config configs/design3d/benchmark.yaml
```

Search and generation use the main `.venv` environment (PyTorch 2.9.1, CUDA 12.8). Final
folding uses `.venv-rhofold` (Python 3.11, PyTorch 2.5.1, CUDA 12.4), the software stack
used for RhoFold+ in the paper. Both environments use the same GPU, with stages executed
in order. Keep the main environment active. The workflow invokes the folding interpreter
itself, so `.venv-rhofold` does not need to be activated or have KnitNet installed.

The asset locations match the defaults in
[`configs/design3d/benchmark.yaml`](../configs/design3d/benchmark.yaml). Configuration
paths are relative to the configuration file. Absolute paths also work if you reuse
existing assets. Keep edited copies of the YAML in `configs/design3d/` to preserve its
relative paths.

| Asset | Required input |
|---|---|
| KnitNet generator | `external/knitnet/knitnet_generator_36M.pt` |
| RibonanzaNet-SS | `RibonanzaNet-SS.pt` plus source and `test10_configs/pairwise.yaml` from [Struct2SeQ](https://github.com/Shujun-He/Struct2SeQ) |
| RhoFold+ | [RhoFold source](https://github.com/ml4bio/RhoFold) and `rhofold_pretrained_params.pt` |
| DSSR | Locally installed `x3dna-dssr`, version 2.9.3 used for the benchmark |
| US-align | Compiled [USalign](https://github.com/pylelab/USalign) binary with RNA C3′ and fixed-correspondence support |

`doctor` checks asset presence and executable paths. It does not load the models.
Checkpoints, external tools and outputs are excluded from Git.

Keep KnitNet, RibonanzaNet-SS and RhoFold+ on `cuda:0`, the single GPU used by the
default configuration. The CPU thread limit is four. Keep the separate `rhofold.python`
interpreter path, single-sequence folding mode and disabled relaxation as supplied.

## Prepare target structures

DSSR reads atomic coordinates and identifies the RNA secondary structure, including
supported pseudoknots. KnitNet uses this dot-bracket structure to generate sequences.
RhoFold+ predicts each candidate's 3D structure for comparison with the selected
experimental chain.

The coordinates must use the Protein Data Bank (PDB) file format. The input CSV contains
`target_id,pdb_path,chain_id` and an optional `model`. PDB paths are relative to the
CSV, or absolute. Use a unique target ID and select one RNA chain per row. `chain_id` is
a single PDB character, with `_` for a blank chain ID. `model` is the PDB MODEL number
and defaults to 1. Input files must be `.pdb` or `.ent`. Convert mmCIF files to PDB
explicitly and use the resulting chain IDs. Search requires at least one DSSR base pair
in the target.

`data/design3d/targets.csv` is the paper's manifest in this format. For your own
targets, write a CSV such as `my_targets/targets.csv`, with each PDB in
`my_targets/pdb/`:

```csv
target_id,pdb_path,chain_id,model
my_rna_1,pdb/target_1.pdb,A,1
my_rna_2,pdb/target_2.pdb,B,1
```

The included [example](../examples/design3d/) already supplies a 26-nucleotide RNA chain
and a matching CSV. Prepare it before spending GPU time:

```bash
python -m src.design3d prepare \
  --config configs/design3d/benchmark.yaml \
  --targets examples/design3d/targets.csv \
  --output outputs/example
```

Preparation checks the configured assets, extracts the selected chain and model, chooses
a consistent alternate conformation per residue, and runs DSSR automatically on the
extracted PDB. Other chains are excluded. Coordinates and original residue numbers are
retained. Do not manually renumber the RNA or build a separate dot-bracket file for this
workflow.

Review `outputs/example/targets.jsonl` for preparation status, native sequence, and the
`structure` passed to KnitNet. Each target also has these files under
`outputs/example/preparation/<target_id>/`:

| File | Purpose |
|---|---|
| `reference.pdb` | Selected experimental chain used as the scoring reference |
| `dssr.json` and `dssr.log` | Raw DSSR result and diagnostic output |
| `residue_map.json` | Mapping from sequence positions to original PDB residues |
| `target.json` | Prepared target or the reason preparation failed |

The adapter validates nucleotide order and equal sequence/structure lengths. It
translates DSSR's alphabetic pseudoknot brackets to KnitNet's convention without
changing pairs. DSSR `&` separators within the selected chain are removed while their
positions are recorded. Missing nucleotides are not filled in. Missing C3′ atoms are
recorded for scoring coverage. Explicit internal PDB TER breaks and inconsistent DSSR
residue mappings fail preparation. Inspect `target.json` and `dssr.log`, correct the
input if needed, and use a new output directory when changing inputs.

## Generate, search, fold and score

The following command runs the entire workflow. `--resume` reuses the preparation above
and also works when starting with an empty output directory:

```bash
python -m src.design3d run \
  --config configs/design3d/benchmark.yaml \
  --targets examples/design3d/targets.csv \
  --output outputs/example --resume
```

It generates 96 starting sequences, performs search, and predicts 3D structures for both the
initial generator sequences and the sequences selected by search on the same GPU.
Structural alignment and scoring run on the CPU. Targets are processed in sequence
within each stage. Replace the manifest with your own CSV for a larger run.

To evaluate the best of the 96 starting sequences without search, copy `benchmark.yaml`
beside the original, set `search.enabled: false`, and choose a separate output
directory.

For a quick end-to-end check, use the test-only `--smoke-samples` option:

```bash
python -m src.design3d run \
  --config configs/design3d/benchmark.yaml \
  --targets examples/design3d/targets.csv \
  --output outputs/smoke \
  --smoke-samples 2
```

This generates two initial candidates, limits search to two calls, and folds both sets
of outputs. Its summaries select the best of two candidates per target. Omit
`--smoke-samples` to use the full 96-candidate evaluation.

Stages are also available individually. In these commands, `native` means the generator
outputs before search, and `search` means the sequences selected by search:

```bash
design3d_config=configs/design3d/benchmark.yaml
design3d_run=outputs/example
python -m src.design3d generate --config "$design3d_config" --output "$design3d_run" --resume
python -m src.design3d search --config "$design3d_config" --output "$design3d_run" --resume
for arm in native search
do
  .venv-rhofold/bin/python -m src.design3d fold \
    --config "$design3d_config" --output "$design3d_run" --arm "$arm" --resume
  python -m src.design3d evaluate \
    --config "$design3d_config" --output "$design3d_run" --arm "$arm"
done
```

These commands assume preparation has finished. Each `evaluate` writes its variant's
score files. The combined `results.csv` is written by `run`, which can be called with
`--resume` after completing individual stages.

To resume a stopped run, repeat its `run` command with `--resume`, keeping the same
input manifest, configuration and output directory. Completed outputs are reused and
score summaries are recomputed. Incomplete search trajectories require a fresh output
directory for a fixed-seed replay. They are not silently restarted with an additional
budget. Model or scoring errors stop the command and leave artifacts for inspection.

### Random seeds used in the paper

The paper configuration specifies random seeds 42, 731 and 2718. The top-level `seed`
controls both initial generation and search. Create one configuration per seed beside
the original YAML and use a separate output directory for each. For example:

```bash
python - <<'PY'
from pathlib import Path
import yaml

source = Path("configs/design3d/benchmark.yaml")
for seed in (42, 731, 2718):
    config = yaml.safe_load(source.read_text())
    config["seed"] = seed
    destination = source.with_name(f"benchmark_seed{seed}.yaml")
    if destination.exists():
        raise FileExistsError(destination)
    destination.write_text(yaml.safe_dump(config, sort_keys=False))
PY

for seed in 42 731 2718
do
  python -m src.design3d run \
    --config "configs/design3d/benchmark_seed${seed}.yaml" \
    --targets data/design3d/targets.csv \
    --output "outputs/design3d_seed${seed}" --resume || break
done
```

This loop completes one seed before starting the next on the same GPU. Reuse the same
target IDs across seeds. Report the mean and sample standard deviation of each seed's
target-averaged metrics, rather than pooling all 288 candidates and selecting one
winner. The command writes each seed's results separately.

## Evaluation settings

The structural scores use matched nucleotide positions:

- **Root-mean-square deviation (RMSD)** measures coordinate error after alignment,
  in ångströms (Å). Lower is better.
- **Global distance test total score (GDT_TS)** averages the fractions of matched
  positions within the configured distance thresholds after alignment. Higher
  is better, up to 1.
- **Structure-consistency TM-score (scTM)** measures similarity between the
  predicted and target structures, normalized by target length. Higher is
  better, up to 1.

C3′ and C4′ name carbon atoms in each nucleotide's sugar. Search scores use C4′
coordinates, and final scores use C3′ coordinates. The exact settings are:

- Generation produces 96 starting sequences with temperature 0.8 and 32 generation steps.
  It samples from the top two choices at each step and generates paired bases
  together using Watson–Crick or wobble pairs. Reference nucleotide identities
  are hidden in the generator's input features.
- Search allows up to 2,048 evaluations after the 96 starting candidates.
  It fits an edit-ranking model to base-pairing errors and uses the structural
  reward below to rank evaluated sequences.
- The C4′ reward is `(5 × GDT_TS)² − (0.5 × RMSD)²`. Add
  `100 × (GDT_TS − 0.45)` when GDT_TS exceeds 0.45. Otherwise, add
  `20 × (3 − RMSD)` when RMSD is below 3 Å. No bonus applies otherwise.
- After search, selection ranks distinct evaluated sequences by reward and exports
  up to 96. If fewer exist, missing outputs count as failed slots so the candidate
  count stays fixed. There is no reserved quota for initial candidates.
- Final scoring uses fixed C3′ correspondences and US-align's RNA length normalization.
  GDT_TS and RMSD use a least-squares coordinate alignment (Kabsch fit) on the same
  observed positions. They are reported for the candidate with the highest
  structure-consistency TM-score, rather than independently choosing three winners.
  Unobserved positions remain in the original-length scTM denominator. scTM and GDT_TS
  range from 0 to 1, with higher values better. RMSD is in Å, with lower values better.
- Target means weight all supplied targets equally. An all-failed target has
  scTM zero and undefined GDT_TS/RMSD. Missing records make a run incomplete.
- Final folding uses a deterministic seed derived from each candidate sequence.

The configuration contains the paper's settings. The paper's 3D evaluation runs it on
the 64 targets in `data/design3d/` with the three seeds above.

## Outputs and code

`results.csv` contains method means. `scores/<arm>/targets.jsonl` records each target's
winning sequence and metrics. `scores/<arm>/samples.jsonl` contains all candidate slots.
Generated sequences, search candidates and folded PDBs remain in their corresponding
subdirectories.

All adaptation code lives under `src/design3d`. Generation calls the existing KnitNet
sampling API, and search imports `src/search` directly.

See [reproduction details](REPRODUCING.md#tested-environment) for the checks run on
this workflow.
