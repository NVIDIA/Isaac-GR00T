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

"""Validate GR00T inference benchmark options without importing GPU dependencies."""

from collections.abc import Mapping


EXPERIMENTAL_TARGETS = frozenset({"dit_plus_io", "action_head"})


def resolve_compile_target(
    env: Mapping[str, str], *, skip_compile: bool, marker_available: bool
) -> str | None:
    if skip_compile:
        return None
    target = env.get("GR00T_COMPILE_TARGET", "dit")
    if target != "dit" and target not in EXPERIMENTAL_TARGETS:
        raise ValueError(
            f"Invalid GR00T_COMPILE_TARGET={target!r}; choose dit, dit_plus_io, or action_head."
        )
    if target in EXPERIMENTAL_TARGETS:
        if env.get("GR00T_CUDAGRAPH_STEP") != "1":
            raise ValueError(f"{target} requires GR00T_CUDAGRAPH_STEP=1 in this benchmark.")
        if not marker_available:
            raise ValueError(
                f"{target} requires a callable torch.compiler.cudagraph_mark_step_begin."
            )
    return target
