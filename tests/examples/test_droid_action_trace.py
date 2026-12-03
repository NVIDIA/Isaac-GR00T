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


import json
from pathlib import Path

import pytest


@pytest.fixture
def action_trace(monkeypatch):
    example = Path(__file__).resolve().parents[2] / "examples" / "DROID"
    monkeypatch.syspath_prepend(str(example))
    from action_trace import ActionTrace

    return ActionTrace(15)


@pytest.mark.parametrize("reply_ms, overruns", [(25, 0), (90, 3)])
@pytest.mark.parametrize("target_jump_rad", [0.0, 0.2])
def test_action_trace_reports_boundary_timing_and_target_changes(
    tmp_path, action_trace, reply_ms, overruns, target_jump_rad
):
    trace = action_trace
    step_start = 0
    period = round(trace.period_ns)
    for chunk in range(4):
        observation_ready = step_start
        chunk_ready = observation_ready + reply_ms * 1_000_000
        for step in range(3):
            dispatch = chunk_ready if step == 0 else step_start
            work = dispatch + 5_000_000 - step_start
            trace.record(
                chunk_index=chunk,
                step_in_chunk=step,
                observation_ready_ns=observation_ready,
                chunk_ready_ns=chunk_ready,
                dispatch_ns=dispatch,
                work_ns=work,
                joint_targets=[chunk * target_jump_rad, 0.5],
                gripper_target=float(chunk % 2),
            )
            step_start += max(period, work)

    path = tmp_path / "trace.json"
    trace.write(path)
    payload = json.loads(path.read_text())
    assert len(payload["steps"]) == 12
    assert payload["steps"][4]["chunk_ready_ns"] == payload["steps"][3]["chunk_ready_ns"]
    assert payload["steps"][4]["step_in_chunk"] == 1
    boundary = payload["summary"]["boundary"]
    assert boundary["count"] == 3
    assert boundary["p95_dispatch_gap_ns"] == period + reply_ms * 1_000_000
    assert boundary["overruns_through_dispatch_return"] == overruns
    assert boundary["max_abs_joint_target_change_rad"] == pytest.approx([target_jump_rad, 0])
    assert boundary["gripper_transitions"] == 3
    interior = payload["summary"]["within_chunk"]
    assert interior["count"] == 8
    assert interior["overruns_through_dispatch_return"] == 0
    assert interior["max_abs_joint_target_change_rad"] == [0, 0]
    assert interior["gripper_transitions"] == 0


def test_no_dispatch_comparisons_before_second_step(tmp_path, action_trace):
    trace = action_trace
    path = tmp_path / "trace.json"
    trace.write(path)
    payload = json.loads(path.read_text())
    assert payload["steps"] == []
    for group in payload["summary"].values():
        assert group["count"] == 0
        assert group["p95_dispatch_gap_ns"] is None
