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

from types import SimpleNamespace
import unittest

from gr00t.deployment.benchmark_options import (
    configure_denoising_steps,
    require_matching_denoising_steps,
    resolve_compile_target,
    resolve_denoising_override,
    resolve_operator_profile,
    resolve_parity_validation,
)


class TestBenchmarkOptions(unittest.TestCase):
    def test_default_and_explicit_dit_do_not_require_the_marker(self):
        for env in ({}, {"GR00T_COMPILE_TARGET": "dit"}):
            self.assertEqual(
                resolve_compile_target(env, skip_compile=False, marker_available=False), "dit"
            )

    def test_skip_ignores_invalid_compile_only_options(self):
        self.assertIsNone(
            resolve_compile_target(
                {"GR00T_COMPILE_TARGET": "invalid"}, skip_compile=True, marker_available=False
            )
        )

    def test_reject_unknown_target(self):
        with self.assertRaisesRegex(ValueError, "Invalid GR00T_COMPILE_TARGET"):
            resolve_compile_target(
                {"GR00T_COMPILE_TARGET": "invalid"}, skip_compile=False, marker_available=True
            )

    def test_experimental_targets_require_flag_and_callable_api(self):
        for target in ("dit_plus_io", "action_head"):
            with self.subTest(target=target):
                env = {"GR00T_COMPILE_TARGET": target}
                for value in (None, "0", "true"):
                    if value is not None:
                        env["GR00T_CUDAGRAPH_STEP"] = value
                    with self.assertRaisesRegex(ValueError, "requires GR00T_CUDAGRAPH_STEP=1"):
                        resolve_compile_target(env, skip_compile=False, marker_available=True)
                env["GR00T_CUDAGRAPH_STEP"] = "1"
                with self.assertRaisesRegex(ValueError, "requires a callable"):
                    resolve_compile_target(env, skip_compile=False, marker_available=False)
                self.assertEqual(
                    resolve_compile_target(env, skip_compile=False, marker_available=True), target
                )

    def test_denoising_override_must_be_positive_and_cannot_mix_with_trt(self):
        self.assertIsNone(resolve_denoising_override({}, has_trt_engine=True))
        for value in ("", "-1", "0", "1.5"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "positive integer"):
                resolve_denoising_override({"GR00T_DENOISING_STEPS": value}, has_trt_engine=False)
        with self.assertRaisesRegex(ValueError, "cannot be used"):
            resolve_denoising_override({"GR00T_DENOISING_STEPS": "3"}, has_trt_engine=True)

    def test_eager_and_reloaded_compiled_use_same_steps(self):
        eager = SimpleNamespace(num_inference_timesteps=4)
        compiled = SimpleNamespace(num_inference_timesteps=4)
        self.assertEqual(configure_denoising_steps(eager, None), 4)
        steps = resolve_denoising_override({"GR00T_DENOISING_STEPS": "3"}, has_trt_engine=False)
        self.assertEqual(configure_denoising_steps(eager, steps), 3)
        with self.assertRaisesRegex(ValueError, "denoising steps differ"):
            require_matching_denoising_steps(3, compiled.num_inference_timesteps)
        require_matching_denoising_steps(3, configure_denoising_steps(compiled, steps))
        self.assertEqual(compiled.num_inference_timesteps, 3)

    def test_experimental_targets_cannot_bypass_parity(self):
        for target in ("dit_plus_io", "action_head"):
            with self.subTest(target=target), self.assertRaisesRegex(ValueError, "explicit"):
                resolve_parity_validation(
                    {"GR00T_PARITY": "1"}, target=target, atol=None, rtol=None
                )
        self.assertTrue(resolve_parity_validation({}, target="action_head", atol=0, rtol=0))
        self.assertFalse(resolve_parity_validation({}, target="dit", atol=None, rtol=None))
        self.assertTrue(
            resolve_parity_validation({"GR00T_PARITY": "1"}, target="dit", atol=None, rtol=None)
        )
        self.assertFalse(resolve_parity_validation({}, target=None, atol=float("nan"), rtol=None))

    def test_invalid_parity_tolerances_cannot_start_a_benchmark(self):
        for atol, rtol in ((0, None), (None, 0), (float("nan"), 0), (0, float("inf")), (-1, 0)):
            with self.subTest(atol=atol, rtol=rtol), self.assertRaises(ValueError):
                resolve_parity_validation({}, target="dit", atol=atol, rtol=rtol)

    def test_flat_e2e_and_operator_profiling_are_mutually_exclusive(self):
        with self.assertRaisesRegex(ValueError, "omit --flat-e2e"):
            resolve_operator_profile({"GR00T_TORCH_PROFILE": "1"}, flat_e2e=True)
        self.assertTrue(resolve_operator_profile({"GR00T_TORCH_PROFILE": "1"}, flat_e2e=False))
        self.assertFalse(resolve_operator_profile({}, flat_e2e=True))
