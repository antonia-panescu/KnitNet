#!/usr/bin/env python3
"""Generate the 96 KnitNet candidates used by the repair search.

Runs in KnitNet's own Python environment. This worker calls the evaluator's
generation helpers directly, not its evaluation entrypoint, so it does not
load or run a secondary-structure oracle. Relative repo and checkpoint paths
are resolved against the configuration file. Failed targets are retained, and
explicit --resume --retry-failed repeats the same sampling seeds rather than
adding independent draws to the sampling budget.
"""

from __future__ import annotations


import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from typing import Any

SCHEMA_VERSION = 1
BUDGET = 96
DEFAULT_STRATEGIES = [
    {"name": "T0.8_s16", "temperature": 0.8, "num_steps": 16, "n_samples": 32},
    {"name": "T1.0_s32", "temperature": 1.0, "num_steps": 32, "n_samples": 32},
    {"name": "T1.0_s64", "temperature": 1.0, "num_steps": 64, "n_samples": 32},
]
STRATEGY_OPTIONS = {
    "name",
    "temperature",
    "num_steps",
    "n_samples",
    "top_k",
    "t_floor",
    "top_k_pair",
    "temperature_pair",
    "pair_nuc_mix_lambda",
}


def canonical_hash(value: Any) -> str:
    """Return a stable SHA-256 hex digest of ``value`` via sorted-key JSON serialization."""
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
    ).hexdigest()


def sampling_seed(base_seed: int, target_id: str, strategy: str) -> int:
    """Return a stable 63-bit seed independent of manifest ordering and sharding."""
    digest = canonical_hash(
        {"seed": base_seed, "target_id": target_id, "strategy": strategy, "method": "knitnet"}
    )
    return int(digest[:16], 16) & ((1 << 63) - 1)


def validate_sequence(sequence: Any, length: int) -> str:
    """Validate that ``sequence`` has exactly ``length`` A/C/G/U bases and return it unchanged."""
    if not isinstance(sequence, str) or len(sequence) != length:
        raise ValueError(f"Generated sequence must have exactly {length} bases")
    if not sequence or set(sequence) - set("ACGU"):
        raise ValueError("Generated sequence must contain only uppercase A/C/G/U")
    return sequence


def validate_generation_api(generate, strategies: list[dict]) -> None:
    """Reject unsupported sampler controls instead of silently dropping them."""
    parameters = inspect.signature(generate).parameters
    requested = {
        "target_idx",
        "max_batch_size",
        "rollout_mode",
        "commit_order",
        "final_step_policy",
    }
    for strategy in strategies:
        requested.update(set(strategy) - {"name"})
    unsupported = requested - set(parameters)
    if unsupported and not any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in parameters.values()
    ):
        raise ValueError(f"Selected KnitNet generation API does not support: {sorted(unsupported)}")


def validate_target_structure(structure: str, parse_dotbracket) -> None:
    """Parse the target strictly under KnitNet's lowercase-opening convention.

    Index-adjacent pairs are accepted. The graph builder gives pair membership
    precedence over backbone adjacency, so a pair whose endpoints are neighbours in
    the flattened index is encoded as a base-pair edge rather than a backbone edge.
    """
    parse_dotbracket(structure, strict=True)


def normalize_config(config: dict, base_dir: Path) -> dict:
    """Validate a loaded benchmark config and fill in default sampling options."""
    budget = config.get("n_samples", BUDGET)
    smoke_test = config.get("smoke_test", False)
    if budget != BUDGET and not smoke_test and not config.get("custom_design", False):
        raise ValueError("This benchmark requires exactly 96 samples per target")
    if type(budget) is not int or budget < 1 or (smoke_test and budget > 8):
        raise ValueError("Invalid candidate budget")
    options = dict(config["knitnet"])
    for key in ("repo", "checkpoint"):
        if not options.get(key):
            raise ValueError(f"knitnet.{key} must be provided")
        path = Path(options[key]).expanduser()
        options[key] = str(
            (base_dir / path).resolve() if not path.is_absolute() else path.resolve()
        )
    options.setdefault("device", "cuda")
    options.setdefault("max_batch_size", 32)
    options.setdefault("rollout_mode", "unconstrained")
    options.setdefault("commit_order", "confidence")
    options.setdefault("final_step_policy", "argmax_no_pg")
    if type(options["max_batch_size"]) is not int or options["max_batch_size"] < 1:
        raise ValueError("knitnet.max_batch_size must be a positive integer")
    strategies = options.get("strategies", DEFAULT_STRATEGIES)
    if not isinstance(strategies, list) or not strategies:
        raise ValueError("knitnet.strategies must be a nonempty list")
    strategies = [dict(strategy) for strategy in strategies]
    names = set()
    for strategy in strategies:
        if set(strategy) - STRATEGY_OPTIONS:
            raise ValueError(
                f"Unknown strategy options: {sorted(set(strategy) - STRATEGY_OPTIONS)}"
            )
        name = strategy.get("name")
        if not isinstance(name, str) or not name.strip() or name in names:
            raise ValueError("Strategy names must be nonempty and unique")
        names.add(name)
        if "n_samples" not in strategy:
            if budget % len(strategies):
                raise ValueError(
                    "Specify n_samples for each strategy when the budget is not evenly divisible"
                )
            strategy["n_samples"] = budget // len(strategies)
        for key in ("n_samples", "num_steps"):
            if type(strategy.get(key)) is not int or strategy[key] < 1:
                raise ValueError(f"Strategy {name}: {key} must be a positive integer")
        temperature = strategy.get("temperature")
        if (
            not isinstance(temperature, (int, float))
            or isinstance(temperature, bool)
            or not math.isfinite(temperature)
            or temperature <= 0
        ):
            raise ValueError(f"Strategy {name}: temperature must be finite and positive")
    if sum(strategy["n_samples"] for strategy in strategies) != budget:
        raise ValueError(f"Strategy sample counts must sum to exactly {budget}")
    options["strategies"] = strategies
    base_seed = config.get("seed", 42)
    if type(base_seed) is not int or base_seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    return {"knitnet": options, "n_samples": budget, "seed": base_seed, "smoke_test": smoke_test, "custom_design": config.get("custom_design", False)}


def enable_smoke_test(config: dict, n_samples: int) -> dict:
    """Reduce a loaded benchmark config for a quick end-to-end test."""
    if type(n_samples) is not int or not 1 <= n_samples <= 8:
        raise ValueError("--smoke-samples must be an integer from 1 to 8")
    strategies = [
        dict(strategy) for strategy in config["knitnet"].get("strategies", DEFAULT_STRATEGIES)
    ]
    quotient, remainder = divmod(n_samples, len(strategies))
    selected = []
    for index, strategy in enumerate(strategies):
        count = quotient + int(index < remainder)
        if count:
            strategy["n_samples"] = count
            selected.append(strategy)
    config["knitnet"]["strategies"] = selected
    config["n_samples"] = n_samples
    config["smoke_test"] = True
    config["search"]["budget"] = min(config["search"]["budget"], n_samples)
    return config


def source_provenance(config: dict) -> dict:
    """Return provenance metadata (repo path, checkpoint, and git info) for a run."""
    repo = Path(config["knitnet"]["repo"])
    if not (repo / "src").is_dir():
        raise FileNotFoundError(f"Missing KnitNet source directory: {repo / 'src'}")
    git_info = {"branch": None, "revision": None}
    try:

        def git_output(*arguments):
            return subprocess.run(
                ["git", "-C", str(repo), *arguments], check=True, capture_output=True, text=True
            ).stdout.strip()

        git_info.update(
            branch=git_output("branch", "--show-current"), revision=git_output("rev-parse", "HEAD")
        )
    except (OSError, subprocess.SubprocessError):
        pass
    return {
        "repo": str(repo),
        "checkpoint": config["knitnet"]["checkpoint"],
        "git": git_info,
        "worker_schema_version": SCHEMA_VERSION,
        "python_version": sys.version.split()[0],
    }


def target_signature(config: dict, target: dict, provenance: dict) -> str:
    """Return a canonical hash identifying a target's generation configuration."""
    return canonical_hash(
        {
            "schema_version": SCHEMA_VERSION,
            "config": config,
            "target": target,
            "provenance": provenance,
        }
    )


def read_targets(path: Path) -> list[dict]:
    """Read and validate target records from a JSONL manifest, enforcing unique, safe IDs."""
    targets = []
    identifiers = set()
    with path.open() as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            target = json.loads(line)
            target_id = target.get("target_id", "")
            if (
                not isinstance(target_id, str)
                or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", target_id) is None
            ):
                raise ValueError(f"Unsafe target_id at {path}:{line_number}")
            if target_id in identifiers:
                raise ValueError(f"Duplicate target_id: {target_id}")
            identifiers.add(target_id)
            if target.get("status") not in {"prepared", "prepare_failed"}:
                raise ValueError(f"Unknown preparation status for {target_id}")
            targets.append(target)
    return targets


def atomic_json(path: Path, payload: dict) -> None:
    """Write ``payload`` as JSON to ``path`` atomically via a temporary file and rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
        ) as handle:
            temporary_path = Path(handle.name)
            json.dump(payload, handle, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def candidate_records(target: dict, config: dict, error: str | None = None) -> list[dict]:
    """Return placeholder candidate records for every configured sample of ``target``."""
    records = []
    for strategy in config["knitnet"]["strategies"]:
        for rank in range(strategy["n_samples"]):
            records.append(
                {
                    "target_id": target["target_id"],
                    "global_target_index": target["global_target_index"],
                    "method": "knitnet",
                    "sample_id": len(records),
                    "sequence": None,
                    "status": "generation_failed",
                    "strategy": strategy["name"],
                    "sample_rank_within_strategy": rank,
                    "seed": sampling_seed(config["seed"], target["target_id"], strategy["name"]),
                    "generation_time_sec": 0.0,
                    "error": error,
                }
            )
    return records


class KnitNetEngine:
    """Heavy imports and one checkpoint load, confined to the worker process."""

    def __init__(self, options: dict):
        """Load KnitNet's generation API and checkpoint according to ``options``."""
        import torch
        from src.inference.sampling import generate_samples_batch, seed_sampling_rngs
        from src.inference.checkpoint import load_checkpoint
        from src.data.rna_datamodule_diffusion import RNAInverseDesignDataset, collate_rna_batch
        from src.utils.dotbracket import parse_dotbracket
        from src.utils.reproducibility import set_deterministic_mode

        helper_source = Path(
            inspect.getsourcefile(inspect.unwrap(generate_samples_batch))
        ).resolve()
        if not helper_source.is_relative_to(Path(options["repo"]).resolve()):
            raise RuntimeError(
                f"KnitNet helper was imported from a different repository: {helper_source}"
            )
        validate_generation_api(generate_samples_batch, options["strategies"])
        self.torch = torch
        self.options = options
        self.seed_rngs = seed_sampling_rngs
        self.generate = generate_samples_batch
        self.dataset_class = RNAInverseDesignDataset
        self.collate = collate_rna_batch
        self.parse_dotbracket = parse_dotbracket
        set_deterministic_mode(seed=0, warn_only=False)
        self.model, self.feature_spec = load_checkpoint(
            options["checkpoint"], device=options["device"]
        )

    def prepare(self, target: dict, seed: int):
        """Build and validate the model input batch for ``target``, seeded by ``seed``."""
        validate_target_structure(target["structure"], self.parse_dotbracket)
        self.seed_rngs(seed)
        dataset = self.dataset_class(
            [(target["structure"], target["sequence"], target["target_id"])],
            training=False,
            max_length=None,
            **self.feature_spec.dataset_kwargs,
        )
        batch = self.collate([dataset[0]])
        features = batch["node_features"]
        if (
            not bool(batch["enc_mask"].all())
            or not bool((features[:, :4] == 0).all())
            or not bool((features[:, 4] == 1).all())
        ):
            raise RuntimeError("KnitNet inference node features expose native nucleotides")
        return {
            key: value.to(self.options["device"]) if self.torch.is_tensor(value) else value
            for key, value in batch.items()
        }

    def synchronize(self):
        """Synchronize CUDA operations when running on a CUDA device."""
        if str(self.options["device"]).startswith("cuda"):
            self.torch.cuda.synchronize(self.options["device"])

    def sample(self, batch, strategy: dict, seed: int) -> list[str]:
        """Generate candidate sequences for ``batch`` under ``strategy``, seeded by ``seed``."""
        self.seed_rngs(seed)
        kwargs = {key: value for key, value in strategy.items() if key != "name"}
        return self.generate(
            self.model,
            batch,
            target_idx=0,
            max_batch_size=self.options["max_batch_size"],
            rollout_mode=self.options["rollout_mode"],
            commit_order=self.options["commit_order"],
            final_step_policy=self.options["final_step_policy"],
            **kwargs,
        )


def generate_target(target: dict, config: dict, engine: Any) -> list[dict]:
    """Generate all configured candidates for one target, recording status and timing."""
    records = candidate_records(target, config)
    try:
        length = len(target["structure"])
        validate_sequence(target["sequence"], length)
        batch = engine.prepare(
            target, sampling_seed(config["seed"], target["target_id"], "__featurization__")
        )
    except Exception as exc:
        return candidate_records(target, config, f"{type(exc).__name__}: {exc}")
    offset = 0
    for strategy in config["knitnet"]["strategies"]:
        count = strategy["n_samples"]
        current = records[offset : offset + count]
        started = time.perf_counter()
        try:
            engine.synchronize()
            started = time.perf_counter()
            sequences = engine.sample(batch, strategy, current[0]["seed"])
            engine.synchronize()
            if len(sequences) != count:
                raise RuntimeError(f"Expected {count} candidates, received {len(sequences)}")
            for record, sequence in zip(current, sequences):
                try:
                    record["sequence"] = validate_sequence(sequence, length)
                    record["status"] = "generated"
                except ValueError as exc:
                    record["error"] = str(exc)
        except Exception as exc:
            for record in current:
                record["error"] = f"{type(exc).__name__}: {exc}"
        elapsed = time.perf_counter() - started
        for record in current:
            # Divide strategy wall time so summing sample records is meaningful.
            record["generation_time_sec"] = elapsed / count
        offset += count
    return records


def run(
    config: dict,
    targets: list[dict],
    output_dir: Path,
    *,
    resume: bool = False,
    retry_failed: bool = False,
    engine_factory=KnitNetEngine,
    provenance: dict | None = None,
) -> int:
    """Generate candidates for all prepared targets, resuming from existing output on request."""
    if retry_failed and not resume:
        raise ValueError("--retry-failed requires --resume")
    provenance = source_provenance(config) if provenance is None else provenance
    budget = config["n_samples"]
    pending = []
    failures = 0
    for target in targets:
        if target["status"] != "prepared":
            continue
        path = output_dir / f"{target['target_id']}.json"
        signature = target_signature(config, target, provenance)
        if path.exists():
            if not resume:
                raise FileExistsError(
                    f"Output exists: {path}; use --resume or a new output directory"
                )
            stored = json.loads(path.read_text())
            if stored.get("signature") != signature:
                raise ValueError(
                    f"Incompatible resume for {target['target_id']}: signature changed"
                )
            records = stored.get("records", [])
            if (
                len(records) != budget
                or [record.get("sample_id") for record in records] != list(range(budget))
                or any(
                    record.get("status") not in {"generated", "generation_failed"}
                    for record in records
                )
            ):
                raise ValueError(f"Corrupt/incomplete saved candidate records: {path}")
            for record in records:
                if record["status"] == "generated":
                    validate_sequence(record["sequence"], len(target["structure"]))
            failed = any(record["status"] == "generation_failed" for record in records)
            if not failed or not retry_failed:
                failures += int(failed)
                continue
        pending.append((target, path, signature))
    engine = None
    initialization_error = None
    if pending:
        try:
            engine = engine_factory(config["knitnet"])
        except Exception as exc:
            initialization_error = f"Model initialization failed: {type(exc).__name__}: {exc}"
    for target, path, signature in pending:
        records = (
            candidate_records(target, config, initialization_error)
            if initialization_error
            else generate_target(target, config, engine)
        )
        failed = any(record["status"] == "generation_failed" for record in records)
        failures += int(failed)
        atomic_json(
            path,
            {
                "schema_version": SCHEMA_VERSION,
                "target_id": target["target_id"],
                "signature": signature,
                "provenance": provenance,
                "records": records,
            },
        )
        print(
            f"{target['target_id']}: {sum(r['status'] == 'generated' for r in records)}/{budget} generated",
            flush=True,
        )
    return failures
