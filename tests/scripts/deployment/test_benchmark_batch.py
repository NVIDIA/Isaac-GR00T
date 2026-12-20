# SPDX-License-Identifier: Apache-2.0
import unittest
from unittest.mock import patch

import numpy as np
from scripts.deployment import benchmark_inference as b


class TestBenchmarkBatch(unittest.TestCase):
    def test_batch(self):
        for n in (0, -1, True, False, "2", 1.0, None):
            with (
                patch.object(b, "Gr00tPolicy") as factory,
                self.assertRaisesRegex(ValueError, "batch_size"),
            ):
                try:
                    b.main(b.BenchmarkConfig(batch_size=n))
                finally:
                    factory.assert_not_called()
        for n in (1, 2):
            obs = {"video": {"image": np.zeros((n, 1, 4, 4, 3))}}
            self.assertEqual(
                b.batch_metadata(n, obs),
                dict(batch_size=n, requested_batch_size=n, effective_batch_size=n),
            )
            with self.assertRaises(ValueError):
                b.batch_metadata(n + 1, obs)
