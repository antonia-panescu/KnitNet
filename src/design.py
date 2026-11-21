"""Small custom-target runner, independent of frozen paper protocols."""
from dataclasses import replace
import importlib
import json
import math
import time


class BudgetReached(Exception):
    pass


class BudgetScorer:
    """Count candidate evaluations, including cached requests, before dispatch."""
    def __init__(self, native, target, output, *, max_calls=None, deadline=None, reward=None):
        self.native, self.target = native, target
        self.max_calls, self.deadline = max_calls, deadline
        self.logical_calls = 0
        self.best = None
        self.history = output.open('x')
        self.reward = reward
        self.started = time.monotonic()

    def __getattr__(self, name):
        return getattr(self.native, name)

    def check(self):
        if self.max_calls is not None and self.logical_calls >= self.max_calls:
            raise BudgetReached('oracle_calls')
        if self.deadline is not None and time.monotonic() >= self.deadline:
            raise BudgetReached('time')

    def score(self, sequences):
        from src.search.evaluation_state import fold_quality
        folds, flags = [], []
        for sequence in sequences:
            self.check()
            values, physical = self.native.score([sequence])
            value = values[0]
            if self.reward is not None:
                merit = float(self.reward(sequence, self.target))
                if not math.isfinite(merit):
                    raise ValueError('Custom reward must return a finite number')
                value = replace(value, min_constraint_margin=merit)
            self.logical_calls += 1
            exact, jaccard = fold_quality(self.target, value.predicted_structure)
            row = dict(sequence=sequence, predicted_structure=value.predicted_structure,
                       exact=exact, jaccard=jaccard, merit=float(value.min_constraint_margin),
                       oracle_calls=self.logical_calls, physical_calls=self.native.physical_calls,
                       elapsed_seconds=time.monotonic() - self.started)
            self.history.write(json.dumps(row) + '\n')
            self.history.flush()
            rank = (row['merit'], row['jaccard']) if self.reward else (row['exact'], row['merit'], row['jaccard'])
            if self.best is None or rank > self.best[0]:
                self.best = (rank, row)
            folds.append(value)
            flags.extend(physical)
        return folds, flags


def load_reward(spec):
    if not spec:
        return None
    module, sep, name = spec.partition(':')
    if not sep:
        raise ValueError('--reward must be an importable module:function')
    function = getattr(importlib.import_module(module), name)
    if not callable(function):
        raise ValueError('Custom reward is not callable')
    return function


def run_target(args, cfg, row, output, model, spec):
    from src.evaluation.runner import graph_item, sample_block, native_scorer
    from src.search.evaluation_state import root_candidates, root_population
    from src.search.joint_counterexample_engine import JointCounterexampleEngine
    from src.search.constraint_margins import build_automatic_descriptor
    from src.oracles.ribonanza import CompactFold

    output.mkdir(parents=True)
    item = graph_item(row, spec)
    sequences, forwards = sample_block(model, item, cfg, row['name'], 0, n_samples=args.samples)
    # Initialization scoring is charged against the total logical-call budget.
    # RNSS needs a descriptor built from root margins before ordinary repair scoring.
    native = native_scorer(cfg, row['structure'], args.device)
    initial_physical = 0
    if args.objective == 'rnss':
        structures, evaluations = native.score_roots(sequences)
        descriptor = build_automatic_descriptor(native.constraints, evaluations,
                                                active_count=8, competitor_fraction=0.1)
        folds = [CompactFold(s, min(e.margins), tuple(e.margins[i] for i in descriptor.active_indices),
                             tuple(e.margins)) for s, e in zip(structures, evaluations, strict=True)]
        initial_physical = native.physical_calls
        native.bind_descriptor(descriptor)
        native.cache = dict(zip(sequences, folds))
        native.physical_calls = initial_physical
    scorer = BudgetScorer(native, row['structure'], output / 'evaluations.jsonl',
                          max_calls=args.max_calls, reward=load_reward(args.reward))
    engine = None
    stop = 'initial_candidates'
    search_started = time.monotonic()
    try:
        folds, _ = scorer.score(sequences)
        roots = root_candidates(row['structure'], sequences, folds)
        search_started = time.monotonic()
        scorer.deadline = search_started + args.time_limit if args.time_limit is not None else None
        if not args.reward and scorer.best[1]['exact']:
            stop = 'exact'
        else:
            scorer.check()
            remaining = args.max_calls - args.samples if args.max_calls is not None else 2**63 - 1
            engine = JointCounterexampleEngine(cfg['search'], row['name'], row['structure'],
                roots, root_population(roots), scorer, output / 'trace', budget=remaining)
            while True:
                scorer.check()
                before = scorer.logical_calls
                engine.step()
                if not args.reward and scorer.best[1]['exact']:
                    stop = 'exact'
                    break
                if engine.exhausted or scorer.logical_calls == before:
                    stop = 'search_exhausted'
                    break
    except BudgetReached as error:
        stop = str(error)
    finally:
        scorer.history.close()
        if engine is not None:
            engine.journal.close()
    result = dict(name=row['name'], structure=row['structure'], objective=args.objective,
                  best=scorer.best[1] if scorer.best else None,
                  oracle_calls=scorer.logical_calls, physical_calls=native.physical_calls,
                  initial_candidates=args.samples, generator_forwards=forwards,
                  search_seconds=time.monotonic() - search_started,
                  stop_reason=stop, max_calls=args.max_calls, time_limit=args.time_limit,
                  reward=args.reward)
    (output / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    return result
