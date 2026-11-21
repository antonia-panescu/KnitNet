# KnitNet

KnitNet designs RNA sequences for a desired structure. It combines two parts:

- **Generator:** a pretrained model that proposes sequences from the target
  structure. Its weights stay fixed during design.
- **Search:** an iterative process that predicts how proposed sequences fold,
  identifies differences from the target, and edits sequences to improve the
  match. A small model learned during search helps rank possible edits.

The repository also includes a **3D design workflow**, which designs sequences for an
experimental structure and compares predicted RNA coordinates with it.

The steps below generate sequences with the pretrained generator and reproduce the
secondary-structure evaluations, the ablations and the 3D design evaluation. They assume Linux x86-64, one NVIDIA GPU with a driver supporting
CUDA 12.8, and Git, `curl`, `unzip`, `make` and a C++ compiler on PATH. Run every
command from the checkout root.

## 1. Create the environments

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) if needed. The
main environment serves generation, search and evaluation:

```bash
uv venv --python 3.10 .venv
source .venv/bin/activate
uv pip install torch==2.9.1 torchvision==0.24.1 torchaudio==2.9.1 \
  --index-url https://download.pytorch.org/whl/cu128
uv pip install -r requirements.txt -r requirements-vienna.txt -r requirements-design3d.txt
uv pip install --no-deps -e .
```

The 3D workflow folds candidates with RhoFold+ in a second environment. The workflow
calls this interpreter itself, so it does not need to be activated:

```bash
uv venv --python 3.11 .venv-rhofold
uv pip install --python .venv-rhofold/bin/python \
  --extra-index-url https://download.pytorch.org/whl/cu124 \
  --index-strategy unsafe-best-match \
  -r requirements-rhofold.txt
```

## 2. Install model weights and tools

The KnitNet generator checkpoint is stored in `assets/` as numbered parts of one zip
archive. Join the parts, verify the archive and extract it:

```bash
cat assets/knitnet_generator_36M.zip.part-* > assets/knitnet_generator_36M.zip
(cd assets && sha256sum -c --ignore-missing SHA256SUMS)
unzip assets/knitnet_generator_36M.zip
```

RibonanzaNet-SS is a third-party folding model by the RibonanzaNet authors, used for
OpenKnot57, PseudoBase++ and 3D search. Clone its source at the tested revision:

```bash
git clone https://github.com/Shujun-He/Struct2SeQ.git external/Struct2SeQ
git -C external/Struct2SeQ checkout 381b7f6aa33e0ba64b436294de4cccbc721ffdcd
```

Download `RibonanzaNet-SS.pt` from the authors' [RibonanzaNet weights on
Kaggle](https://www.kaggle.com/datasets/shujun717/ribonanzanet-weights) and place the
extracted file at `external/Struct2SeQ/RibonanzaNet-SS.pt`. Select `RibonanzaNet-SS.pt`,
not `RibonanzaNet.pt`. These weights are not bundled with this repository. Verify the
downloaded file before running evaluation:

```bash
sha256sum -c <<'EOF'
626060952368affbf61b78b532d6166387094754b68bc0553da376f2d2b00d56  external/Struct2SeQ/RibonanzaNet-SS.pt
EOF
```

See [folding-model setup and attribution](docs/ASSETS.md#folding-models) for upstream
instructions and the required configuration checksum.

The 3D workflow also needs RhoFold+, DSSR and US-align. DSSR requires a license, so
download `dssr-basic-linuxMacWindows-v2.9.3.zip` from the [official
distribution](https://inventions.techventures.columbia.edu/licenses/dssr-basic-academic-1-seat-now--188)
first:

```bash
git clone https://github.com/ml4bio/RhoFold.git external/RhoFold
git -C external/RhoFold checkout 6bdfbda720184409eb682ce08c05d258162ddc48
curl -fL https://huggingface.co/cuhkaih/rhofold/resolve/main/rhofold_pretrained_params.pt \
  -o external/RhoFold/rhofold_pretrained_params.pt

mkdir -p external/dssr
unzip /path/to/dssr-basic-linuxMacWindows-v2.9.3.zip \
  dssr-basic-linux-v2.9.3.zip -d external/dssr
unzip external/dssr/dssr-basic-linux-v2.9.3.zip x3dna-dssr -d external/dssr
chmod u+x external/dssr/x3dna-dssr

git clone https://github.com/pylelab/USalign.git external/USalign
git -C external/USalign checkout fcb0f9d921415a2095bc509975db7fc1e968af1d
make -C external/USalign USalign
```

See [asset setup](docs/ASSETS.md) for the checksums and licenses.

## 3. Check the installation

Check the evaluation datasets and the 3D assets without running any model:

```bash
for dataset in openknot57 eterna100 rfam_learn rfam_taneda pseudobase339 ablation500; do
  python -m src.evaluation.cli verify-data --benchmark "$dataset"
done
python -m src.design3d doctor --config configs/design3d/benchmark.yaml
```

## 4. Generate sequences

Generate 96 sequences for a target structure with the pretrained generator. This needs
only the environment and the generator checkpoint:

```bash
python -m src.inference.generate --structure "((((((....))))))" \
  --output outputs/generated.csv
```

See the [generation guide](docs/GENERATION.md) for batch input, options and sampling
settings.

## 5. Reproduce secondary-structure design

The five benchmark datasets are in `data/evaluation/`. Each row is one target structure.
The generator receives the target structure, not the reference sequence.

| Dataset | Command-line name | Targets | Folding model | Search budget per target |
|---|---|---:|---|---:|
| OpenKnot57 | `openknot57` | 57 | RibonanzaNet-SS | 1,800 s |
| Eterna100 | `eterna100` | 100 | ViennaRNA | 3,600 s |
| Rfam-Learn-Test | `rfam_learn` | 100 | ViennaRNA | 3,600 s |
| Rfam-Taneda | `rfam_taneda` | 29 | ViennaRNA | 3,600 s |
| PseudoBase++ | `pseudobase339` | 339 | RibonanzaNet-SS | 1,800 s |

Each target runs in two stages. `roots` generates and scores 96 starting sequences.
`cell` then searches from them within the budget. A quick functional check on one
target uses `--smoke`, which limits search to 30 seconds:

```bash
python -m src.evaluation.cli evaluate --benchmark eterna100 --target-index 0 \
  --stage roots --smoke
python -m src.evaluation.cli evaluate --benchmark eterna100 --target-index 0 \
  --stage cell --smoke
```

A full dataset run repeats both stages for every target index without `--smoke`, then
summarizes the results:

```bash
dataset=eterna100
count=100
for index in $(seq 0 $((count - 1))); do
  python -m src.evaluation.cli evaluate --benchmark "$dataset" --target-index "$index" --stage roots
  python -m src.evaluation.cli evaluate --benchmark "$dataset" --target-index "$index" --stage cell
done
python -m src.evaluation.cli summarize --benchmark "$dataset"
```

Results go to `outputs/evaluation/<dataset>/`, and existing runs are never replaced.
`--variant` selects a comparison variant from `configs/evaluation.json`, for example
`generator96` to evaluate the 96 starting sequences without search. See [reproduction
details](docs/REPRODUCING.md).

## 6. Reproduce the ablations

The ablations compare the full method with variants that remove or replace one
component. They use 500 RNAcentral targets (`ablation500`) and a 3,600-second search
budget per target. Every variant that starts from the generator reuses the same 96
starting sequences per target. Install them from `assets/` and check one target without
running search:

```bash
cat assets/ablation-initialization.zip.part-* > assets/ablation-initialization.zip
(cd assets && sha256sum -c --ignore-missing SHA256SUMS)
unzip assets/ablation-initialization.zip
python -m src.evaluation.ablation --target-index 0 --dry-run
```

`--arm` selects a variant, and `--smoke` limits search to 30 seconds for a functional
check:

```bash
python -m src.evaluation.ablation --target-index 2 --arm full_pat4 --smoke
```

The complete ablation runs every variant on target indices 0 through 499, then
summarizes the results and writes the table:

```bash
for arm in full_pat4 generator_only continued_sampling random_roots_pat4 \
    random_repair_scope without_surrogate fixed_repair_problem \
    without_protected_beam ridge_surrogate; do
  for index in $(seq 0 499); do
    python -m src.evaluation.ablation --target-index "$index" --arm "$arm"
  done
done
python -m src.evaluation.ablation_summary
python -m src.evaluation.ablation_summary --report outputs/ablation500/report
```

See [reproduction details](docs/REPRODUCING.md#run-the-ablations) for the variants and
the timing rules.

## 7. Reproduce 3D design

The paper's 64 target structures are in [`data/design3d/`](data/design3d/). Check the
workflow on the bundled example first. This generates two candidates, limits search to
two calls, and folds and scores both sets of outputs:

```bash
python -m src.design3d run \
  --config configs/design3d/benchmark.yaml \
  --targets examples/design3d/targets.csv \
  --output outputs/smoke \
  --smoke-samples 2
```

The paper reports the mean and sample standard deviation over seeds 42, 731 and 2718.
Create one configuration per seed, then run the 64 targets for each seed:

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

for seed in 42 731 2718; do
  python -m src.design3d run \
    --config "configs/design3d/benchmark_seed${seed}.yaml" \
    --targets data/design3d/targets.csv \
    --output "outputs/design3d_seed${seed}" --resume || break
done
```

Each seed's `results.csv` holds the method means. See the [3D guide](docs/design3d.md)
for the stages, outputs and scoring settings.

## Documentation

- [Reproduction details](docs/REPRODUCING.md).
- [Model weights, datasets and licenses](docs/ASSETS.md).
- [3D design guide](docs/design3d.md).
- [Configuration files](configs/README.md).
- [Comparison methods](docs/BASELINES.md).
- [Sequence generation](docs/GENERATION.md).

## Code layout

| Directory | Purpose |
|---|---|
| `src/models/`, `src/inference/` | Generator architecture, weight loading and the generation command |
| `src/search/` | Sequence edits, edit ranking and search state |
| `src/oracles/` | Folding models used to check whether sequences match the target |
| `src/evaluation/` | Evaluation commands and summaries over complete datasets |
| `src/design3d/` | Coordinate preparation, generation, search, 3D prediction and scoring |
| `src/benchmarks/` | Interfaces to comparison methods |
| [`configs/`](configs/README.md) | Generation, search and evaluation settings |
