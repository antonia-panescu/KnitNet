# Eterna100 reproduction

Entry date: 2026-11-21

## Submitted-paper protocol

The submitted result is 82.0 ± 1.0 exact targets out of 100 (sample SD),
from seeds 42, 731, and 2718: 81/100, 83/100, and 82/100 respectively.
Each target receives 96 initial candidates and up to 3600 seconds of search
following initialization. Initial exact solves count at time zero.
The three-seed union of 88/100 is a different aggregation.

Use the registered `eterna100` panel and ViennaRNA 2.6.4, Turner 2004,
37 °C, dangles 2. Install the normal release dependencies and
`requirements-vienna.txt`. Use one thread per worker:

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
knitnet verify-data --benchmark eterna100
```

For each registered seed, use a distinct output directory and run both stages
for all target indices 0 through 99:

```bash
seed=42
for target in $(seq 0 99); do
  knitnet evaluate --benchmark eterna100 --variant full --stage roots \
    --target-index "$target" --seed "$seed" --output "outputs/seed_$seed"
  knitnet evaluate --benchmark eterna100 --variant full --stage cell \
    --target-index "$target" --seed "$seed" --output "outputs/seed_$seed"
done
knitnet summarize --benchmark eterna100 --variant full \
  --seed "$seed" --output "outputs/seed_$seed"
```

Repeat with 731 and 2718 for the reported aggregation. These are historical
reproduction instructions, not authorization to launch runs on a shared cluster.
The inference checkpoint is identified by `configs/checkpoint.json`.
See [asset setup](ASSETS.md); the inference checkpoint archive parts are bundled.

## Extended-search result

The post-submission 97/100 result follows the original seed-2718 lineage,
starting from 82/100 and continuing its 18 misses with variable compute.
It includes continuation/portfolio search and a separate target-071 redesign.
It is not a 60-minute result and is not a three-seed mean.
The NERSC handoff reports approximately 149 active campaign hours to 97/100;
aggregate logical and physical fold counts are unknown.

Exact historical replay is not bundled in this minimal release. It requires
archived H-131 source cells, H-152 revision-specific code/configurations,
continuation states and journals, and the frozen target-071 seed file.
`requirements-eterna-replay.txt` records historical search dependency pins;
it does not supply those assets or make replay self-contained.

Provenance: NERSC handoff `eterna100-dev` commit
`4161fde5747fa518b7e0273ab966c9e00279ebc9`; paper CLI seed support from
`1cbc4a643e350753e721f10b6726175f70e06eb2`.
