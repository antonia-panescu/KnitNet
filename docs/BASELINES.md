# Comparison methods

The repository includes interfaces for running other RNA design methods and comparing
their outputs with KnitNet. These interfaces are called adapters. Third-party sources,
weights, compiled tools and legacy environments are not bundled with this repository.
Install them from their upstream distributions and retain their licenses and
attribution. No adapter downloads assets or submits a scheduler job.

## ViennaRNA benchmark

The main environment from the README includes ViennaRNA 2.6.4
(`requirements-vienna.txt`). `configs/vienna_benchmark.json` records the protocol and
the upstream source revisions. Its asset paths are relative to the directory passed as
`--assets` and describe where each method's files are installed, not files bundled with
this repository. Populate `sources/`, `build/`, `dependencies/`, `environments/` and
method-specific `runtime/` subdirectories according to the adapter being used. Older
Python 2.7 and TensorFlow solvers require their own environments.

Check one target without executing the solver, then run it once the corresponding source
and environment are installed:

```bash
python -m src.benchmarks.vienna --method arnaque --benchmark eterna100 \
  --target-index 0 --dry-run
python -m src.benchmarks.vienna --method arnaque --benchmark eterna100 \
  --target-index 0 --assets external/vienna_baselines
```

This entry point runs each method with its own initialization, seed 42 and a
3,600-second search budget. Adapters record initialization separately and retain the
original solver operators. The modules also expose `run` functions for comparisons that
start a method from KnitNet-generated sequences, where supported. These require a CSV of
96 starting sequences. Unsupported methods produce explicit records, not silently
substituted algorithms.

`src/benchmarks/vienna/native/` contains the instrumentation for legacy solver
processes. Build paths and source checks in each adapter specify its required layout.
Each method's dependencies are installed separately.

## RibonanzaNet-SS benchmark

The runnable modules are `src.benchmarks.ribonanza.arnaque`, `antarna`, `desirna`,
`enzymer`, `modena` and `pkprobdesign`. Each accepts `--help` and exposes its
method-specific source and asset arguments. For example:

```bash
python -m src.benchmarks.ribonanza.arnaque --help
```

Use the RibonanzaNet-SS weights and configuration from [asset setup](ASSETS.md). The
target datasets are `data/evaluation/openknot57.csv` and
`data/evaluation/pseudobase339.csv`, with command-line labels `openknot57` and
`pseudobasepp339`. Search uses 1,800 seconds after initialization. Source eligibility
restrictions are recorded explicitly and do not remove targets from the benchmark
denominator. Third-party portability patches are in `src/benchmarks/patches/`. Apply the
version that matches the specified source version, not every patch in sequence.

## External generators

The standalone entry points in `scripts/baselines/` generate 96 candidates per target
for gRNAde, RNAInformer and RIFT-VAE. Run them in their respective upstream environments,
with `--help` to list the required source and checkpoint arguments. gRNAde remains a
standalone script so that its `src` package does not collide with KnitNet's. Rescore
generator outputs with the same folding model and evaluation settings before comparing
them. Their checkpoints are separate from the distributed KnitNet checkpoint.
