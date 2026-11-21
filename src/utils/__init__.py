"""Utility package.

Heavy imports (Hydra, Lightning, Rich config helpers) are loaded lazily so that
``from src.utils.rna_utils import ...`` does not require the full training stack.
"""

from importlib import import_module
from typing import Any

__all__ = [
    "RankedLogger",
    "enforce_tags",
    "extras",
    "get_metric_value",
    "instantiate_callbacks",
    "instantiate_loggers",
    "log_hyperparameters",
    "print_config_tree",
    "task_wrapper",
]

# Submodules referenced as ``from src.utils import pylogger`` by sibling modules.
_LAZY_SUBMODULES = frozenset(
    {"pylogger", "rich_utils", "utils", "instantiators", "logging_utils", "rna_utils"}
)


def __getattr__(name: str) -> Any:
    if name in _LAZY_SUBMODULES:
        return import_module(f"{__name__}.{name}")

    if name in ("instantiate_callbacks", "instantiate_loggers"):
        inst = import_module("src.utils.instantiators")
        return getattr(inst, name)
    if name == "log_hyperparameters":
        return import_module("src.utils.logging_utils").log_hyperparameters
    if name == "RankedLogger":
        return import_module("src.utils.pylogger").RankedLogger
    if name in ("enforce_tags", "print_config_tree"):
        mod = import_module("src.utils.rich_utils")
        return getattr(mod, name)
    if name in ("extras", "get_metric_value", "task_wrapper"):
        mod = import_module("src.utils.utils")
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
