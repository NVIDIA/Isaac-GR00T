# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import unittest

from gr00t.deployment.benchmark_parity import compare_compiled_action_head
import torch


class TestBenchmarkParityCPU(unittest.TestCase):
    def test_relative_tolerance_is_relative_to_eager_and_applies_to_every_element(self):
        eager = torch.tensor([2.0, 0.0], dtype=torch.float32)
        good = torch.tensor([2.125, 0.125], dtype=torch.float32)
        bad = torch.tensor([2.125, 0.25], dtype=torch.float32)
        self.assertTrue(compare_compiled_action_head(eager, good, atol=0.125, rtol=0.125)["passed"])
        self.assertFalse(compare_compiled_action_head(eager, bad, atol=0.125, rtol=0.125)["passed"])
        self.assertIsNone(compare_compiled_action_head(eager, bad, atol=None, rtol=None)["passed"])

    def test_reject_shape_dtype_and_empty_inputs_before_arithmetic(self):
        eager = torch.zeros(2)
        cases = ((eager, torch.zeros(1, 2)), (eager, eager.double()), (eager[:0], eager[:0]))
        for reference, candidate in cases:
            with (
                self.subTest(shape=candidate.shape),
                self.assertRaisesRegex(RuntimeError, "equal, nonempty output"),
            ):
                compare_compiled_action_head(reference, candidate, atol=0, rtol=0)

    def test_reject_nan_and_inf_in_either_output(self):
        for value in (float("nan"), float("inf")):
            good, bad = torch.tensor([1.0]), torch.tensor([value])
            for reference, candidate in ((good, bad), (bad, good)):
                with self.subTest(value=value), self.assertRaisesRegex(RuntimeError, "finite"):
                    compare_compiled_action_head(reference, candidate, atol=0, rtol=0)

    def test_bfloat16_output_is_compared_without_changing_dtype_contract(self):
        output = torch.tensor([1.0, 2.0], dtype=torch.bfloat16)
        result = compare_compiled_action_head(output, output.clone(), atol=0, rtol=0)
        self.assertTrue(result["passed"])
        self.assertEqual(result["max_abs_error"], 0.0)
