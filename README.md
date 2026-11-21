# KnitNet

Generate RNA sequences for a target structure, then improve them with structural-feedback search.
Choose ViennaRNA, RibonanzaNet-SS, or a 3D target workflow.

**You do not need a GPU for sequence generation or ViennaRNA design.** The commands
below default to CPU. `--device cuda` enables GPU execution for neural models;
ViennaRNA itself runs on CPU. RNSS and especially 3D prediction are substantially
more expensive on CPU. See the [3D setup guide](docs/design3d.md) for its additional tools.

## Install

Use Python 3.10 and run from a source checkout:

```bash
git clone https://github.com/antonia-panescu/KnitNet.git
cd KnitNet
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt -r requirements-vienna.txt
python -m pip install --no-deps -e .
python scripts/install_checkpoint.py
```

`pip install -e .` installs KnitNet from this checkout and creates the `knitnet`
command in the active environment. Keep the checkout: the supported installation is
editable because the code uses its bundled configurations and assets. This is not a
standalone PyPI/wheel distribution. You can also run `python -m src.public_cli` from
the checkout after installing the dependencies, but the installed command is simpler.

For a GPU, install a PyTorch build compatible with your CUDA environment instead.
The checkpoint is included as archive parts; the installer verifies and extracts it.
**Training data is not included or required.** RNSS weights and 3D tools are separate:
see [asset setup](docs/ASSETS.md). The minimal Vienna example needs only KnitNet's checkpoint.

## Check your installation

```bash
# Fast unit tests; no checkpoint, folding predictor, or GPU needed.
python -m unittest discover -s tests/unit -v

# Real checkpoint generation + tiny Vienna searches on CPU.
python -m unittest tests.test_installation -v
```

The second command verifies the requested sample count and strict oracle-call limits.
It needs the model and Vienna dependencies installed above. See [testing details](docs/TESTING.md)
for CUDA checks, timeouts, and separate RNSS/3D setup checks.

## Generate sequences

```bash
knitnet generate --structure '((((((....))))))' --samples 16 --output outputs/generated
```

This produces 16 sequences conditioned on the target, without running a folding
oracle. Read them in `outputs/generated/sequences.csv`. Use `--steps 32` to set the
number of denoising steps per sample, and `--batch-size 8 --threads 4` to control
memory use and CPU parallelism.

## Optimize sequences

Choose a structure and an objective:

```bash
knitnet design --objective vienna --structure '((((((....))))))' \
  --samples 16 --max-calls 1000 --output outputs/vienna

knitnet design --objective rnss --targets my_targets.csv \
  --samples 96 --max-calls 5000 --output outputs/rnss
```

Vienna accepts planar dot-bracket targets. RNSS also accepts supported pseudoknots.
A target CSV needs just these columns; no reference sequence is needed:

```csv
name,structure
hairpin,((((((....))))))
```

The best sequence for each target is written to `sequences.csv`, alongside its
predicted structure and scores. `summary.json` records budgets and the stopping reason;
per-target `evaluations.jsonl` files retain scored candidates. Use a new output directory
for each run. The standard workflow stops early on exact structural recovery.

## Set a budget

| Option | Meaning |
| --- | --- |
| `--samples 16` | Number of initial generator candidates per target |
| `--max-calls 1000` | Total 2D candidate evaluations, **including initialization** |
| `--time-limit 60` | Search seconds per target, **after initialization** |
| `--steps 32` | Denoising steps per generated candidate |
| `--threads 4` | CPU thread limit |
| `--batch-size 8` | Maximum generation batch size |

For 2D design, the default is 96 initial candidates and 1000 total oracle calls.
Specify only a time limit for time-limited search, or combine both to stop at the first limit:

```bash
knitnet design --objective vienna --structure '((((((....))))))' \
  --samples 16 --max-calls 2000 --time-limit 60 --output outputs/bounded
```

One logical oracle call means evaluating one candidate sequence, even if a cache
answers it. `physical_calls` reports cache misses separately. A Vienna evaluation
includes MFE and partition-function calculations; it is not one low-level library call.
Call budgets avoid hardware-dependent wall-clock allowances **within a fixed evaluator**;
they do not make different evaluators equally expensive. Initialization is included
in call budgets but excluded from search time. A running oracle evaluation can finish
after the time limit; no further evaluation starts. These user-design outputs retain
such a result and are not strict paper solve-curve measurements.

## Design against a 3D target

After [3D setup](docs/design3d.md), supply a CSV with `target_id,pdb_path,chain_id`:

```bash
knitnet design --objective 3d --targets structures.csv --samples 16 \
  --search-calls 200 --time-limit 60 --device cuda --output outputs/design3d
```

The released 3D workflow uses RNSS structural feedback plus a RhoFold+ tertiary reward.
`--search-calls` limits candidate evaluations **after initialization**; each may invoke
both predictors. Final refolding/scoring is additional work. The time limit applies to
search, checked between search batches, so a batch already started may finish later.
The default 3D search allowance is 2048 candidate evaluations. Use the detailed config
for predictor paths. `--max-calls` is deliberately reserved for the 2D total-call budget.

## Customize the objective

You can supply a small Python scoring function with `--reward my_objective:score`.
It receives a sequence and target dot-bracket structure and returns a finite scalar;
higher is better. KnitNet retains the selected folding model's structural repair feedback.
See [custom objectives](docs/OBJECTIVES.md) for an example and the full evaluator interface.

## More

- [Model weights and external assets](docs/ASSETS.md)
- [3D design](docs/design3d.md)
- [Optional paper recipes](docs/REPRODUCING.md) and [Eterna protocol context](docs/ETERNA_REPRODUCTION.md)

The source is [MIT licensed](LICENSE). External models, software and datasets retain
their own licenses. Training data is not distributed in this release.
