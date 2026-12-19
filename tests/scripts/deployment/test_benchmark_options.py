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

from gr00t.deployment.benchmark_options import resolve_compile_target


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
