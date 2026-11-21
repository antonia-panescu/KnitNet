# Configuration guide

The files in this directory configure generation, search and evaluation.
The `design3d/` subdirectory adds the coordinate-prediction and scoring tools needed
for 3D design. Generation and search settings for secondary-structure design are in
the top-level files below.

| File | What it controls | Used by |
|---|---|---|
| [checkpoint.json](checkpoint.json) | Released generator weight file, checksum, parameter count and graph-feature settings | Generation, evaluation and asset packaging |
| [ablation500_protocol.json](ablation500_protocol.json) | Ablation dataset, starting sequences, generator sampling, search variants, budgets and metrics | `python -m src.evaluation.ablation` |
| [repair_descriptor.json](repair_descriptor.json) | Which structural errors guide repairs and how candidate sequences are retained | The ablations |
| [evaluation.json](evaluation.json) | Generation settings, search settings and comparison variants for the secondary-structure datasets | `python -m src.evaluation.cli evaluate`, `python -m src.inference.generate` |
| [vienna_benchmark.json](vienna_benchmark.json) | Reference settings and source versions for comparisons using ViennaRNA | Comparison-method setup |
| [design3d/benchmark.yaml](design3d/benchmark.yaml) | Generator sampling, external model files, compute devices, 3D search budget and scoring tools | `python -m src.design3d` |
| [design3d/search.json](design3d/search.json) | Search proposal and candidate-ranking settings for 3D design | The 3D search stage |

## Generator settings

The generator architecture is fixed by the released checkpoint, and `checkpoint.json`
records its graph-feature settings. The sampling settings depend on the workflow:

- The generation command and secondary-structure evaluation: `generation` in
  `evaluation.json`.
- The ablations: `sampling` in `ablation500_protocol.json`.
- 3D design: `knitnet` in `design3d/benchmark.yaml`.

These sections specify sample counts, generation steps, temperature and sampling
options.

## Search settings

Search budgets and edit-proposal settings are in each workflow's `search` section.
The ablations also use `timing` for wall-clock limits and `repair_descriptor.json` for
structural constraints and candidate storage. The evaluation command gets its
dataset-specific time limit from `data/evaluation/manifest.json`.

For 3D design, `design3d/benchmark.yaml` sets the evaluation budget and selects
`design3d/search.json` for the remaining search settings.

## Select a configuration

The commands use these files by default. The generation, evaluation, ablation and 3D
commands accept `--config` to select another file. For example, check a target with the
ablation configuration without running search:

```bash
python -m src.evaluation.ablation --config configs/ablation500_protocol.json \
  --target-index 0 --dry-run
```

JSON evaluation paths are relative to the checkout root. Paths in the 3D YAML are
relative to that YAML file. Preserve the documented datasets, seeds and budgets when
reproducing the paper. Changing these settings defines a different comparison.

See [reproduction instructions](../docs/REPRODUCING.md) and the [generation
guide](../docs/GENERATION.md) for the complete workflows.
