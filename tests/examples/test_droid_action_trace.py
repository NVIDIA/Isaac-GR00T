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
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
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
    assert payload["total_overruns_through_dispatch_return"] == (4 if reply_ms == 90 else 0)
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
    assert payload["total_overruns_through_dispatch_return"] == 0
    for group in payload["summary"].values():
        assert group["count"] == 0
        assert group["p95_dispatch_gap_ns"] is None


@pytest.mark.parametrize(
    "trace_actions, write_fails",
    [(False, False), (True, False), (True, True)],
    ids=["trace-off", "trace-saved", "trace-write-fails"],
)
def test_droid_reports_policy_failure_and_saves_dispatched_actions(
    tmp_path, monkeypatch, capfd, trace_actions, write_fails
):
    example = Path(__file__).resolve().parents[2] / "examples" / "DROID"
    monkeypatch.syspath_prepend(str(example))
    import main_gr00t

    if write_fails:
        from action_trace import ActionTrace

        monkeypatch.setattr(ActionTrace, "write", Mock(side_effect=OSError("disk full")))

    robot = Mock()
    policy = Mock()
    policy.get_modality_config.return_value = {
        "video": SimpleNamespace(delta_indices=[0], modality_keys=["image"]),
        "state": SimpleNamespace(delta_indices=[0], modality_keys=["joint_position"]),
        "action": SimpleNamespace(delta_indices=[0, 1]),
        "language": SimpleNamespace(modality_keys=["instruction"]),
    }
    joints = np.array([[[0.1] * 7, [0.2] * 7]])
    gripper = np.array([[[0.0], [1.0]]])
    failure = TimeoutError("policy server timed out")
    policy.get_action.side_effect = [
        ({"joint_position": joints, "gripper_position": gripper}, {}),
        failure,
    ]
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    monkeypatch.setattr(
        main_gr00t,
        "_load_runtime_deps",
        lambda: (Mock(return_value=robot), Mock(return_value=policy), None, lambda img, *_: img),
    )
    monkeypatch.setattr(
        main_gr00t,
        "_extract_observation",
        Mock(
            return_value=dict(
                left_image=frame,
                right_image=frame,
                wrist_image=frame,
                joint_position=joints[0, 0],
                gripper_position=gripper[0, 0],
                eef_9d=np.zeros(9),
            )
        ),
    )
    monkeypatch.setattr(main_gr00t.time, "sleep", Mock())
    monkeypatch.setattr("builtins.input", lambda _: "test instruction")
    args = main_gr00t.Args(
        results_dir=str(tmp_path), max_timesteps=3, open_loop_horizon=2, trace_actions=trace_actions
    )

    with pytest.raises(TimeoutError) as error:
        main_gr00t.main(args)
    assert error.value is failure
    assert robot.step.call_count == 2
    traces = list(tmp_path.glob("action_trace_*.json"))
    assert len(traces) == int(trace_actions and not write_fails)
    if write_fails:
        assert "disk full" in capfd.readouterr().err
    if traces:
        steps = json.loads(traces[0].read_text())["steps"]
        assert [row["joint_targets"] for row in steps] == joints[0].tolist()
        assert [row["gripper_target"] for row in steps] == [0.0, 1.0]
