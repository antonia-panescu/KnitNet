"""Portable configuration for the KnitNet 3D workflow."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]


def load_config(path):
    """Load, validate and resolve a design3d YAML configuration.

    Fills in defaults (seed, smoke_test, n_samples, device, threads, search budget),
    validates their types and ranges, and resolves every configured path and
    executable relative to the config file's directory.

    Returns:
        The validated, path-resolved configuration dictionary.

    Raises:
        ValueError: If a required field is missing or has an invalid value.
    """
    import yaml

    path = Path(path).resolve()
    config = yaml.safe_load(path.read_text())
    if not isinstance(config, dict):
        raise ValueError("Configuration must be a mapping")
    config.setdefault("seed", 42)
    if type(config["seed"]) is not int or not 0 <= config["seed"] < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")
    smoke_test = config.get("smoke_test", False)
    if type(smoke_test) is not bool:
        raise ValueError("smoke_test must be a boolean")
    n_samples = config.get("n_samples", 96)
    if type(n_samples) is not int or n_samples < 1:
        raise ValueError("n_samples must be a positive integer")
    if n_samples != 96 and not smoke_test and not config.get("custom_design", False):
        raise ValueError("The released workflow uses exactly 96 candidate slots")
    if smoke_test and n_samples > 8:
        raise ValueError("Smoke tests support at most 8 candidate slots")
    config["smoke_test"] = smoke_test
    config["n_samples"] = n_samples
    for section in ("knitnet", "rhofold", "ribonanza", "search", "dssr", "scoring"):
        config.setdefault(section, {})
    for section, keys in {
        "knitnet": ("checkpoint",),
        "rhofold": ("repo", "checkpoint"),
        "ribonanza": ("repo", "weights", "config"),
        "search": ("config",),
    }.items():
        for key in keys:
            value = config[section].get(key)
            if not value:
                raise ValueError(f"Missing {section}.{key}")
            p = Path(os.path.expandvars(str(value))).expanduser()
            config[section][key] = str((p if p.is_absolute() else path.parent / p).resolve())
    for section, key, default in (
        ("dssr", "executable", "x3dna-dssr"),
        ("scoring", "usalign", "USalign"),
    ):
        value = os.path.expandvars(str(config[section].get(key, default)))
        if "/" in value:
            p = Path(value).expanduser()
            value = str((p if p.is_absolute() else path.parent / p).resolve())
        config[section][key] = shutil.which(value) or value
    command = config["rhofold"].get("python", [sys.executable])
    if (
        not isinstance(command, list)
        or not command
        or not all(isinstance(x, str) and x for x in command)
    ):
        raise ValueError("rhofold.python must be an argv list")
    # Preserve venv/bin/python rather than resolving its symlink.
    config["rhofold"]["python"] = [
        (
            os.path.abspath(path.parent / x)
            if "/" in x and not os.path.isabs(x)
            else os.path.expandvars(x)
        )
        for x in command
    ]
    config["knitnet"]["repo"] = str(ROOT)
    for section in ("knitnet", "rhofold", "ribonanza"):
        config[section].setdefault("device", "cuda:0")
        config[section].setdefault("threads", 4)
        if type(config[section]["threads"]) is not int or config[section]["threads"] < 1:
            raise ValueError("Thread counts must be positive integers")
    config["search"].setdefault("enabled", True)
    config["search"].setdefault("budget", 2048)
    if type(config["search"]["budget"]) is not int or config["search"]["budget"] < 0:
        raise ValueError("Search budget must be a nonnegative integer")
    if config["rhofold"].get("mode", "single_sequence") != "single_sequence" or config[
        "rhofold"
    ].get("relax", False):
        raise ValueError("Only single-sequence, unrelaxed RhoFold+ is supported")
    return config


def configure_runtime(config):
    """Set deterministic CUDA and RibonanzaNet-SS environment variables for this run."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    os.environ["RIBONANZA_SS_WEIGHTS"] = config["ribonanza"]["weights"]
    os.environ["RIBONANZA_CONFIG"] = config["ribonanza"]["config"]
    os.environ["STRUCT2SEQ_DIR"] = config["ribonanza"]["repo"]


def doctor(config, search=True):
    """Verify that required checkpoints, source files and executables are present.

    Args:
        config: Resolved design3d configuration.
        search: Whether to also check assets required only for the repair search.

    Returns:
        A dict recording that the check passed and how many assets were checked.

    Raises:
        FileNotFoundError: If any required asset or executable is missing.
    """
    required = [
        ("KnitNet checkpoint", config["knitnet"]["checkpoint"]),
        ("RhoFold checkpoint", config["rhofold"]["checkpoint"]),
        ("RhoFold source", str(Path(config["rhofold"]["repo"]) / "rhofold/rhofold.py")),
    ]
    if search:
        required += [
            ("RibonanzaNet weights", config["ribonanza"]["weights"]),
            ("RibonanzaNet source", str(Path(config["ribonanza"]["repo"]) / "Network_test10.py")),
            ("RibonanzaNet config", config["ribonanza"]["config"]),
            ("Search config", config["search"]["config"]),
        ]
    errors = [f"{label}: {p}" for label, p in required if not Path(p).is_file()]
    for label, value in (
        ("DSSR", config["dssr"]["executable"]),
        ("US-align", config["scoring"]["usalign"]),
        ("RhoFold Python", config["rhofold"]["python"][0]),
    ):
        if not shutil.which(value):
            errors.append(f"{label}: {value}")
    if errors:
        raise FileNotFoundError("Missing required assets:\n" + "\n".join(errors))
    return {"status": "passed", "checked_assets": len(required) + 3}
