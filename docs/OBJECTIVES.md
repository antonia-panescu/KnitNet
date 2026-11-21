# Choosing and extending an objective

`--objective vienna` uses a ViennaRNA target-probability merit and MFE structure
feedback. `--objective rnss` uses RibonanzaNet-SS constraint margins and pair residuals.
`--objective 3d` uses the existing RNSS-plus-RhoFold+ workflow for PDB targets.

## Add a custom merit

For 2D design, put an importable Python module in your checkout, for example
`my_objective.py`:

```python
def score(sequence, target_structure):
    gc_fraction = sum(base in 'GC' for base in sequence) / len(sequence)
    return -abs(gc_fraction - 0.5)
```

Then run:

```bash
knitnet design --objective vienna --structure '((((((....))))))' \
  --samples 16 --max-calls 1000 --reward my_objective:score --output outputs/custom
```

This is an interface example, not a recommended biological objective. You can replace
the function with a predictor or application-specific score. Larger values rank better;
NaN/infinite results fail. Modules execute as normal Python code in your environment.

The scalar replaces the population merit and contributes to repair ranking, while
structural residuals still determine repair scopes and some local decisions. The final
output is the highest custom-merit candidate seen (structural overlap breaks ties).
Exact 2D recovery does not itself trigger the wrapper's early stop when using a custom
merit, but the existing repair engine can still exhaust its useful structural moves.
This is structure-guided optimization, not an unconstrained black-box optimizer.
Custom scoring work is included in search time but not counted as additional folding
calls; instrument expensive custom predictors separately if their cost matters.

## Replace the folding evaluator

For a new structural evaluator, implement the scorer contract used in
`src/evaluation/runner.py:native_scorer` and add an explicit selector in
`src/public_cli.py`. `score(sequences)` returns parallel compact fold results and
cache-miss flags. Results expose predicted structure, scalar merit, and constraint
feedback. Preserve sequence length and pair conventions, and report physical calls.
The Vienna adapter is the smallest working example. RNSS additionally constructs a
root-derived descriptor. Add a matching initializer when your evaluator needs one.

For coordinate objectives, start with `src/design3d/oracle.py` and `reward.py`.
Specify residue correspondence, structural feedback, ranking, and stopping separately.
Changing just a scalar does not automatically change the search's structural assumptions.
