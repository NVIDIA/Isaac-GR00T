import random

from gr00t.eval.open_loop_eval import _seed_evaluation
import numpy as np
import torch


def test_seed_evaluation_repeats_python_numpy_and_torch_rngs():
    _seed_evaluation(42)
    first = (random.random(), np.random.random(), torch.randn(4))

    _seed_evaluation(42)
    second = (random.random(), np.random.random(), torch.randn(4))

    assert first[0] == second[0]
    assert first[1] == second[1]
    torch.testing.assert_close(first[2], second[2], rtol=0, atol=0)
