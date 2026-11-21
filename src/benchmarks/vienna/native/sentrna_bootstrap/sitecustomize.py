"""Python-2-compatible deterministic seed bootstrap for SentRNA children."""

import os
import random

import numpy as np


_seed = int(os.environ["H131_SEED"])
random.seed(_seed)
np.random.seed(_seed)
try:
    import tensorflow as tf
    tf.set_random_seed(_seed)
except Exception:
    # The adapter will surface TensorFlow import/model failures.  Avoid hiding
    # the underlying traceback during Python's site initialization.
    pass
