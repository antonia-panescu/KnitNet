"""Rank-aware logging utilities for multi-GPU training runs."""

import logging
from typing import Mapping, Optional

from lightning_utilities.core.rank_zero import rank_prefixed_message, rank_zero_only


class RankedLogger(logging.LoggerAdapter):
    """A multi-GPU-friendly python command line logger."""

    def __init__(
        self,
        name: str = __name__,
        rank_zero_only: bool = False,
        extra: Optional[Mapping[str, object]] = None,
    ) -> None:
        """Initialize a logger that prefixes every message with the emitting process's rank.

        Args:
            name: The name of the logger.
            rank_zero_only: If True, force all logs to occur only on the rank-zero process.
            extra: Optional dict-like object providing contextual information, passed to
                ``logging.LoggerAdapter``.
        """
        logger = logging.getLogger(name)
        super().__init__(logger=logger, extra=extra)
        self.rank_zero_only = rank_zero_only

    def log(self, level: int, msg: str, rank: Optional[int] = None, *args, **kwargs) -> None:
        """Delegate a log call to the underlying logger, prefixed with the process rank.

        If ``rank`` is given, the message is only logged when the current process
        matches that rank.

        Args:
            level: The logging level, as defined in the standard ``logging`` module.
            msg: The message to log.
            rank: If given, restrict logging to this process rank.
            *args: Additional positional arguments passed to the underlying logger.
            **kwargs: Additional keyword arguments passed to the underlying logger.

        Raises:
            RuntimeError: If ``rank_zero_only.rank`` has not been set before use.
        """
        if self.isEnabledFor(level):
            msg, kwargs = self.process(msg, kwargs)
            current_rank = getattr(rank_zero_only, "rank", None)
            if current_rank is None:
                raise RuntimeError("The `rank_zero_only.rank` needs to be set before use")
            msg = rank_prefixed_message(msg, current_rank)
            if self.rank_zero_only:
                if current_rank == 0:
                    self.logger.log(level, msg, *args, **kwargs)
            else:
                if rank is None:
                    self.logger.log(level, msg, *args, **kwargs)
                elif current_rank == rank:
                    self.logger.log(level, msg, *args, **kwargs)
