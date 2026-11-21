# Generate sequences with the pretrained generator

The KnitNet generator proposes RNA sequences for a target secondary structure. It was
pretrained on a corpus derived from RNAcentral, which will be released at a later date.
Every evaluation in this repository uses the released generator checkpoint.

Generation needs only the main environment and the generator checkpoint from steps 1
and 2 of the [README](../README.md). No folding model is required.

## Generate sequences for a structure

Pass a dot-bracket structure and an output file:

```bash
python -m src.inference.generate --structure "((((((....))))))" \
  --output outputs/generated.csv
```

To generate for several targets, pass a CSV with `name` and `structure` columns. The
dataset files in `data/evaluation/` have this format:

```bash
python -m src.inference.generate --targets data/evaluation/eterna100.csv \
  --samples 16 --output outputs/eterna100_generated.csv
```

| Option | Meaning | Default |
|---|---|---|
| `--structure` | One target structure. Use `--name` to name it. | |
| `--targets` | CSV file with `name` and `structure` columns | |
| `--benchmark` | Paper RNG stream: `openknot57` or `pseudobase339` | none |
| `--name` | Target name for `--structure` | `target` |
| `--samples` | Sequences generated per target | 96 |
| `--device` | `cuda` or `cpu` | `cuda` |
| `--output` | Output CSV. An existing file is never replaced. | |
| `--config` | Generation settings | `configs/evaluation.json` |

The output CSV has one row per sequence, with the columns `name`, `sample_index`,
`sequence` and `structure`.

Structures use dot-bracket notation. `()` marks nested pairs, and `[]`, `{}`, `<>` and
letter pairs such as `a...A` mark pseudoknot layers. Targets can have up to 512
nucleotides. Only the structure is given to the generator.

## Sampling settings

The command loads the checkpoint registered in `configs/checkpoint.json` and verifies
its checksum. It samples with the `generation` settings of `configs/evaluation.json`:
temperature 0.8, 32 generation steps, sampling from the two most likely nucleotides at
each step, paired positions generated together as Watson–Crick or wobble pairs, and a
final greedy step. Sequences are generated in batches of 32.

For the paper's OpenKnot57 or PseudoBase++ starting sequences, specify the benchmark:

```bash
python -m src.inference.generate --benchmark openknot57 \
  --targets data/evaluation/openknot57.csv --samples 96 \
  --output outputs/openknot57_generated.csv
```

This derives one seed from the base seed, paper dataset namespace, original full-panel
target index and sampling strategy. All 96 samples share one uninterrupted random
stream across the three batches, matching the evaluation roots command. Subsets keep
their original panel indices; target names and structures are checked against that panel.

Without `--benchmark`, standalone generation derives seeds from seed 42, the target
name and batch position. This standalone stream is not the paper's OpenKnot57 or
PseudoBase++ initialization. CPU and GPU random streams differ; compare sequences
only with matching execution environments.

## Load the checkpoint in Python

`load_checkpoint` returns the generator and the graph-feature settings used to encode
target structures:

```python
from src.inference.checkpoint import load_checkpoint

model, feature_spec = load_checkpoint("external/knitnet/knitnet_generator_36M.pt", device="cuda")
```

`src/inference/sampling.py` contains the batched sampler, and `src/inference/generate.py`
shows how targets are encoded and sampled.
