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

"""Compare action-head outputs on the CPU after copying them off the device."""

import torch


def compare_compiled_action_head(eager, compiled, *, atol, rtol):
    if eager.shape != compiled.shape or eager.dtype != compiled.dtype or eager.numel() == 0:
        raise RuntimeError("Parity requires equal, nonempty output shapes and equal dtypes.")
    eager_values, compiled_values = eager.double(), compiled.double()
    if not torch.isfinite(eager_values).all() or not torch.isfinite(compiled_values).all():
        raise RuntimeError("Parity requires finite eager and compiled outputs.")
    delta = (compiled_values - eager_values).abs()
    cosine = torch.nn.functional.cosine_similarity(
        eager_values.flatten(), compiled_values.flatten(), dim=0
    )
    passed = None
    if atol is not None and rtol is not None:
        passed = bool((delta <= atol + rtol * eager_values.abs()).all().item())
    return {
        "shape": list(eager.shape),
        "max_abs_error": float(delta.max().item()),
        "mean_abs_error": float(delta.mean().item()),
        "cosine_similarity": float(cosine.item()),
        "atol": atol,
        "rtol": rtol,
        "passed": passed,
    }
