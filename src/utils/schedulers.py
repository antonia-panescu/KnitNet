"""A Lightning-compatible cosine LR scheduler.

Adapted from:
  https://github.com/HazyResearch/hyena-dna/blob/main/src/utils/optim/schedulers.py
"""

import torch
from timm.scheduler import CosineLRScheduler


class CosineDecayWarmupLRScheduler(CosineLRScheduler, torch.optim.lr_scheduler._LRScheduler):
    """Wrap ``timm.scheduler.CosineLRScheduler`` for use as a Lightning LR scheduler.

    Allows calling ``step()`` without passing an epoch and supports resuming.
    Adapted from:
      https://github.com/HazyResearch/hyena-dna/blob/main/src/utils/optim/schedulers.py
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._last_epoch = -1
        self.step(epoch=0)

    def step(self, epoch=None):
        """Advance the scheduler, using epoch-based or step-based updates as configured."""
        if epoch is None:
            self._last_epoch += 1
        else:
            self._last_epoch = epoch
        # We call either step or step_update, depending on
        # whether we're using the scheduler every epoch or every
        # step.
        # Otherwise, lightning will always call step (i.e.,
        # meant for each epoch), and if we set scheduler
        # interval to "step", then the learning rate update will
        # be wrong.
        if self.t_in_epochs:
            super().step(epoch=self._last_epoch)
        else:
            super().step_update(num_updates=self._last_epoch)
