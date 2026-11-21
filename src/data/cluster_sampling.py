"""Training samplers for cluster-balanced RNA corpus usage.

``ClusterThenMemberSampler`` implements the two-stage distribution:

1. Choose a sequence cluster uniformly.
2. Choose one member of that cluster uniformly.

The number of draws in an epoch is independent of the number and sizes of the
clusters.  This lets a cluster-balanced arm retain the row-uniform control's
optimizer-step budget while changing only which rows receive training weight.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Optional

import numpy as np
from torch.utils.data import Sampler


class ClusterThenMemberSampler(Sampler[int]):
    """Sample row indices by uniform cluster, then uniform cluster member.

    Args:
        cluster_ids: Row-aligned cluster labels. Labels may be integer or
            string-like. Only equality is significant.
        num_samples: Draws per epoch. Defaults to the number of input rows so
            a training epoch has the same number of examples as row shuffling.
        seed: Base seed. Epoch ``e`` uses a deterministic RNG stream derived
            from ``(seed, e)``.
        draw_chunk_size: Maximum number of indices materialized at once.

    Sampling is with replacement across draws.  Within a draw, the marginal
    probability of row ``i`` in cluster ``c`` is ``1 / (C * |c|)``.  Empty or
    missing labels are rejected because silently turning them into one cluster
    would materially change the training distribution.
    """

    def __init__(
        self,
        cluster_ids: Sequence[object] | np.ndarray,
        num_samples: Optional[int] = None,
        seed: int = 42,
        draw_chunk_size: int = 1_000_000,
    ) -> None:
        labels = np.asarray(cluster_ids)
        if labels.ndim != 1:
            raise ValueError(f"cluster_ids must be one-dimensional, got shape={labels.shape}")
        if labels.size == 0:
            raise ValueError("cluster_ids must contain at least one row")
        if draw_chunk_size <= 0:
            raise ValueError("draw_chunk_size must be positive")

        if labels.dtype.kind in {"f", "c"} and np.any(~np.isfinite(labels)):
            raise ValueError("cluster_ids contains non-finite labels")
        if labels.dtype.kind in {"O", "U", "S"}:
            normalized = labels.astype(str)
            if np.any(np.char.strip(normalized) == ""):
                raise ValueError("cluster_ids contains empty labels")
            labels = normalized

        # ``np.unique(..., return_inverse=True)`` gives compact integer codes.
        # Stable cluster ordering is not scientifically meaningful; sorting the
        # labels makes the same membership artifact deterministic across runs.
        unique_labels, codes = np.unique(labels, return_inverse=True)
        del unique_labels
        codes = np.asarray(codes, dtype=np.int64)
        self._n_clusters = int(codes.max()) + 1

        # CSR-like membership representation: members of cluster c live at
        # ``_members[_offsets[c]:_offsets[c+1]]``.  The sampler therefore does
        # not allocate a Python list for every cluster (important at 4.8M).
        self._members = np.argsort(codes, kind="stable").astype(np.int64, copy=False)
        counts = np.bincount(codes, minlength=self._n_clusters).astype(np.int64, copy=False)
        if np.any(counts <= 0):
            raise ValueError("cluster_ids produced an empty cluster")
        self._offsets = np.empty(self._n_clusters + 1, dtype=np.int64)
        self._offsets[0] = 0
        np.cumsum(counts, out=self._offsets[1:])
        self._counts = counts

        self.num_samples = int(labels.size if num_samples is None else num_samples)
        if self.num_samples <= 0:
            raise ValueError("num_samples must be positive")
        self.seed = int(seed)
        self.draw_chunk_size = int(draw_chunk_size)
        self.epoch = 0
        self._explicit_epoch = False

    @property
    def num_clusters(self) -> int:
        """Number of non-empty clusters in the sampling population."""

        return self._n_clusters

    def set_epoch(self, epoch: int) -> None:
        """Select the deterministic epoch stream (Lightning/DDP compatible)."""

        if epoch < 0:
            raise ValueError("epoch must be non-negative")
        self.epoch = int(epoch)
        self._explicit_epoch = True

    def __len__(self) -> int:
        return self.num_samples

    def __iter__(self) -> Iterator[int]:
        epoch = self.epoch
        # SeedSequence avoids accidental collisions from simple seed+epoch
        # arithmetic and accepts negative Python seeds after uint64 wrapping.
        seed_word = int(self.seed) % (2**64)
        rng = np.random.default_rng(np.random.SeedSequence([seed_word, epoch]))

        remaining = self.num_samples
        while remaining:
            n_draw = min(remaining, self.draw_chunk_size)
            chosen_clusters = rng.integers(0, self._n_clusters, size=n_draw, dtype=np.int64)
            within_cluster = rng.integers(
                0, self._counts[chosen_clusters], size=n_draw, dtype=np.int64
            )
            member_positions = self._offsets[chosen_clusters] + within_cluster
            for row_index in self._members[member_positions]:
                yield int(row_index)
            remaining -= n_draw

        # Plain DataLoader usage does not call set_epoch.  Advance in that case
        # so repeated epochs still receive distinct deterministic streams.
        if not self._explicit_epoch:
            self.epoch += 1
        self._explicit_epoch = False
