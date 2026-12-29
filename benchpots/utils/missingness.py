""" """

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

from contextlib import contextmanager
from typing import Any, Iterator, Optional

import numpy as np
import torch
from pygrinder import block_missing, mcar, seq_missing


@contextmanager
def _seeded_global_generators(random_state: Optional[int]) -> Iterator[None]:
    """Seed the global generators, which PyGrinder draws from, and restore the caller's state afterwards."""
    if random_state is None:
        yield
        return

    # a derived seed keeps the masks independent of data that was generated or split with the same random_state
    seed = int(np.random.SeedSequence([random_state, 1]).generate_state(1)[0])
    numpy_state = np.random.get_state()
    with torch.random.fork_rng(devices=[]):
        np.random.seed(seed)
        torch.manual_seed(seed)
        try:
            yield
        finally:
            np.random.set_state(numpy_state)


def create_missingness(X: Any, rate: float, pattern: str, random_state: Optional[int] = None, **kwargs: Any) -> Any:
    """Create missingness in the data.

    Parameters
    ----------
    X:
        The input data.

    rate:
        The missing rate.

    pattern:
        The missing pattern to apply to the dataset.
        Must be one of ['point', 'subseq', 'block'].

    random_state:
        Controls the randomness of the missing mask.
        Pass an int to get the same mask across runs. The global random state of the caller is left untouched.

    kwargs:
        Further arguments of the pattern, such as `seq_len` for 'subseq', or `block_len` and `block_width` for 'block'.

    Returns
    -------
    The input data with artificially-missing values as NaN.

    """
    supported_missing_pattern = ["point", "subseq", "block"]

    assert 0 < rate < 1, "rate must be in [0, 1)"
    assert pattern.lower() in supported_missing_pattern, (
        f"pattern must be one of {supported_missing_pattern}, but got {pattern}"
    )

    with _seeded_global_generators(random_state):
        if pattern == "point":
            return mcar(X, rate)
        elif pattern == "subseq":
            return seq_missing(X, rate, **kwargs)
        elif pattern == "block":
            return block_missing(X, factor=rate, **kwargs)
        else:
            raise ValueError(f"Unknown missingness pattern: {pattern}")
