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
import math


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


def resolve_denoising_override(env: Mapping[str, str], *, has_trt_engine: bool) -> int | None:
    raw = env.get("GR00T_DENOISING_STEPS")
    if raw is None:
        return None
    try:
        steps = int(raw)
    except ValueError:
        raise ValueError("GR00T_DENOISING_STEPS must be a positive integer.") from None
    if steps < 1:
        raise ValueError("GR00T_DENOISING_STEPS must be a positive integer.")
    if has_trt_engine:
        raise ValueError("GR00T_DENOISING_STEPS cannot be used with --trt-engine-path.")
    return steps


def configure_denoising_steps(action_head, override: int | None) -> int:
    if override is not None:
        action_head.num_inference_timesteps = override
    return action_head.num_inference_timesteps


def require_matching_denoising_steps(expected: int, actual: int) -> None:
    if expected != actual:
        raise ValueError(
            f"Cannot compare eager and compiled: denoising steps differ ({expected} vs {actual})."
        )


def resolve_parity_validation(
    env: Mapping[str, str], *, target: str | None, atol: float | None, rtol: float | None
) -> bool:
    if target is None:
        return False
    if (atol is None) != (rtol is None):
        raise ValueError("Pass --parity-atol and --parity-rtol together.")
    if target in EXPERIMENTAL_TARGETS and atol is None:
        raise ValueError(f"{target} requires explicit --parity-atol and --parity-rtol.")
    if atol is not None and rtol is not None:
        if not all(math.isfinite(x) and x >= 0 for x in (atol, rtol)):
            raise ValueError("Parity tolerances must be finite and nonnegative.")
        return True
    return env.get("GR00T_PARITY") == "1"


def resolve_operator_profile(env: Mapping[str, str], *, flat_e2e: bool) -> bool:
    enabled = env.get("GR00T_TORCH_PROFILE") == "1"
    if enabled and flat_e2e:
        raise ValueError("GR00T_TORCH_PROFILE=1 requires component mode; omit --flat-e2e.")
    return enabled
