# Model weights and datasets

## Generator checkpoint

The release distributes one checkpoint: the pretrained generator used to propose RNA
sequences. It has 36,198,666 parameters (about 36.2 million) and was saved at optimizer
step 802294. The export contains model weights and the settings used to represent
structures as graphs. It omits optimizer state, training paths and experiment-tracking
metadata, so it supports sequence generation but cannot resume training.

The checkpoint is stored in `assets/` as three parts of `knitnet_generator_36M.zip`, each
below 50 MB. From the checkout root, join the parts, verify the archive and extract it:

```bash
cat assets/knitnet_generator_36M.zip.part-* > assets/knitnet_generator_36M.zip
(cd assets && sha256sum -c --ignore-missing SHA256SUMS)
unzip assets/knitnet_generator_36M.zip
```

The archive installs the weights at `external/knitnet/knitnet_generator_36M.pt`, also
recorded in `configs/checkpoint.json`. The evaluation and 3D configurations already point
to that location.

- Uncompressed checkpoint size: 145,079,439 bytes.
- SHA-256 checksum: `5eb63a664b0d18682f640f62eaff49eb35dd5189b549ee47995358d4e3c3fa5e`.

The loader checks that the architecture and saved weights match. Evaluation commands also
refuse a checkpoint whose checksum differs from `configs/checkpoint.json`. The file was
written from the training checkpoint by `export_checkpoint` in
`src/inference/checkpoint.py` under PyTorch 2.9.1. The export verifies that every tensor
equals the training checkpoint. The bytes written by `torch.save` depend on the PyTorch
version, so another version can store identical tensors with a different file checksum.

## Evaluation datasets

Each target specifies the structure that a designed sequence should adopt. A folding
model predicts the structure of each candidate sequence, and evaluation compares that
prediction with the target.

| Dataset | Targets | Folding model | Search budget per target |
|---|---:|---|---:|
| OpenKnot57 | 57 | RibonanzaNet-SS | 1,800 s |
| Eterna100 | 100 | ViennaRNA | 3,600 s |
| Rfam-Learn-Test | 100 | ViennaRNA | 3,600 s |
| Rfam-Taneda | 29 | ViennaRNA | 3,600 s |
| PseudoBase++ | 339 | RibonanzaNet-SS | 1,800 s |
| RNAcentral ablation set | 500 | RibonanzaNet-SS | 3,600 s |

`data/evaluation/manifest.json` records the checksums, target counts and search budgets.
The budgets are those of the paper: 30 minutes after initialization for the pseudoknot
benchmarks and 60 minutes for the planar benchmarks and the ablations.

The datasets retain their original target identifiers. Some structure-only datasets use
`N` placeholders in the sequence column. These are not reference sequences and cannot be
used to measure sequence recovery.

The ablation set's selection metadata is in `data/evaluation/ablation500_selection.json`.
Half of its targets were chosen to reflect the source distribution and half to broaden
coverage, without using solver outcomes. The set was used during method development, so
it is not an independent test set.

## Ablation starting sequences

The 500 ablation targets are in `data/evaluation/ablation500.csv`. Their saved starting
sequences are supplied in `assets/ablation-initialization.zip.part-01`. From the checkout
root, join, verify and extract the archive:

```bash
cat assets/ablation-initialization.zip.part-* > assets/ablation-initialization.zip
(cd assets && sha256sum -c --ignore-missing SHA256SUMS)
unzip assets/ablation-initialization.zip
```

The archive contains only `external/ablation500/scored_candidates.csv`, so extraction
leaves the repository's configuration files unchanged. The CSV has 48,000 rows: 96 saved
generator sequences for each of the 500 targets, with their RibonanzaNet-SS predicted
structures and scores. Its SHA-256 is
`eea9bd1fde784014c368eabbe25289f70533c2875c8511d19f69826a6b04c5f4`, as registered in
`configs/ablation500_protocol.json`. These are the original sequences used for the
paper's ablations, not regenerated samples. They solve 139 of the 500 targets exactly.
Ablation variants with generator initialization reuse these sequences. The
random-initialization variant builds its own starting sequences.

After installing the generator checkpoint above, check one target without running
search:

```bash
python -m src.evaluation.ablation --target-index 0 --dry-run
```

## 3D design targets

`data/design3d/` contains the 64 single-chain targets of the paper's 3D evaluation: an
input manifest, one reference PDB per target and a `manifest.json` with each target's
sequence, DSSR structure, C3′ scoring positions and PDB checksum. Its
[README](../data/design3d/README.md) describes how the targets were selected.

## Folding models

The secondary-structure benchmarks use ViennaRNA 2.6.4 from `requirements-vienna.txt`.
The 3D workflow does not use ViennaRNA.

RibonanzaNet-SS is a third-party model developed by the
[RibonanzaNet authors](https://github.com/Shujun-He/RibonanzaNet). Its weights are
obtained from the authors' distribution rather than bundled in this release.

Clone the inference source at the tested revision:

```bash
git clone https://github.com/Shujun-He/Struct2SeQ.git external/Struct2SeQ
git -C external/Struct2SeQ checkout 381b7f6aa33e0ba64b436294de4cccbc721ffdcd
```

Download `RibonanzaNet-SS.pt` from the authors' Kaggle dataset
[shujun717/ribonanzanet-weights](https://www.kaggle.com/datasets/shujun717/ribonanzanet-weights).
Extract the download if necessary, then place that file at
`external/Struct2SeQ/RibonanzaNet-SS.pt`. The dataset also contains other weights, and
`RibonanzaNet.pt` is not a substitute for `RibonanzaNet-SS.pt`.
The pinned source checkout supplies `Network_test10.py` and
`test10_configs/pairwise.yaml`.

Verify both required files before evaluation:

```bash
sha256sum -c <<'EOF'
626060952368affbf61b78b532d6166387094754b68bc0553da376f2d2b00d56  external/Struct2SeQ/RibonanzaNet-SS.pt
1ef5d61dc8e673a1502b4c3940644a569cec8b9e615b593a31898fb7e6990531  external/Struct2SeQ/test10_configs/pairwise.yaml
EOF
```

The [upstream installation instructions](https://github.com/Shujun-He/Struct2SeQ#installation-and-run-instructions)
also document downloading through the Kaggle CLI, which requires Kaggle credentials.
Credit and cite the original RibonanzaNet work when using the folding model, and
preserve upstream license notices. The upstream license and source attribution are
recorded in [RibonanzaNet-SS_LICENSE.txt](../assets/RibonanzaNet-SS_LICENSE.txt).

The evaluation command accepts `--oracle-dir` to specify another location for these
folding-model files. They are separate from the KnitNet generator checkpoint.

## 3D prediction and scoring tools

The [README](../README.md) installs these at the tested versions:

| Tool | Version | Location |
|---|---|---|
| RhoFold+ | Source revision `6bdfbda`, weights SHA-256 `3adb621978dfcd7ea0dc0edeb520d249f423d61530df85ff58a1fad2f33e5608` | `external/RhoFold/` |
| DSSR | 2.9.3 (licensed download) | `external/dssr/x3dna-dssr` |
| US-align | Source revision `fcb0f9d` | `external/USalign/USalign` |

## How the archives were made

`scripts/release/package_assets.py` builds these archives:

| Archive | Contents |
|---|---|
| `evaluation-data.zip` | The target datasets and their metadata |
| `knitnet_generator_36M.zip` | The generator checkpoint |
| `ablation-initialization.zip` | The 48,000 saved starting sequences of the ablation set, with their predicted structures and scores |

The parts in `assets/` were created with:

```bash
python scripts/release/package_assets.py --output assets \
  --archives knitnet_generator_36M.zip ablation-initialization.zip
```

Each archive is written as numbered parts of at most 45 MiB (`--part-mib`), with a
checksum list (`SHA256SUMS`) and a manifest (`assets.json`). Packaging checks input
checksums and refuses to replace existing archives. It does not upload files. Runtime
directories and joined archives are ignored by Git.
