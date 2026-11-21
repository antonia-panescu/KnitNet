# Check your installation

Activate the environment described in the README and run these commands from the
KnitNet checkout. The tests use Python's built-in `unittest`; no pytest installation
is needed.

## Fast unit tests

```bash
python -m unittest discover -s tests/unit -v
```

These tests do not load checkpoints, call folding predictors, access the network,
or use a GPU. They check:

- CLI defaults, target validation, and propagation of 2D/3D budget settings;
- strict logical-call limits, cache accounting, and time-limit boundaries;
- custom score ranking and rejection of invalid scores;
- structure parsing, including pseudoknots;
- checkpoint installation, checksums, and recovery from a corrupted archive part.

A passing unit suite establishes that these components work. It does **not** establish
that your neural-model dependencies, checkpoint, or external folding tools are installed.

## Real CPU installation check

First install the model dependencies and ViennaRNA from the README, then:

```bash
python scripts/install_checkpoint.py
python -m unittest tests.test_installation -v
```

This loads the actual released checkpoint, generates three short RNA sequences,
and runs tiny Vienna search fixtures. It verifies valid sequence outputs, a five-call
budget including initialization, a budget used entirely by initialization, and the
per-candidate log. It tests execution and accounting, not scientific benchmark quality.
The deliberately impossible tiny-loop target ensures search reaches its budget instead
of succeeding early. No training data, RNSS weights, or 3D tools are needed.

CPU is the default. The test subprocess has a five-minute timeout. On slower hardware,
increase it explicitly:

```bash
KNITNET_TEST_TIMEOUT=600 python -m unittest tests.test_installation -v
```

To check a CUDA installation, use a CUDA-compatible PyTorch installation and explicitly select it:

```bash
KNITNET_TEST_DEVICE=cuda python -m unittest tests.test_installation -v
```

This exercises GPU generation; Vienna itself remains CPU-based. An unavailable device,
missing dependency, missing checkpoint, or failed execution fails the check rather than
silently skipping it. Use the printed error to identify the missing setup step.

## Other evaluators

The CPU installation check verifies the core generator + Vienna workflow. RNSS and 3D
have separate external dependencies; passing it does not validate those predictors.
After their [asset setup](ASSETS.md), a small RNSS check is:

```bash
knitnet design --objective rnss --structure '((((((....))))))' \
  --samples 2 --steps 4 --max-calls 2 --output outputs/check-rnss
```

For 3D, first check its configuration and external asset paths:

```bash
python -m src.design3d doctor --config configs/design3d/benchmark.yaml
```

`doctor` checks setup paths; it does not run a prediction. The [3D guide](design3d.md)
contains a small end-to-end example for validating that separate environment.

Tests use temporary directories and clean them up. If your system requires runtime
storage on a particular filesystem, set `TMPDIR` to an existing directory there.
Do not put generated test outputs under version control.
