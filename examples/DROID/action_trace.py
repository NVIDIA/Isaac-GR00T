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


"""Collect action dispatch timestamps and joint targets for the DROID example."""

import json
from pathlib import Path
from statistics import quantiles


class ActionTrace:
    """Buffer client-side dispatch records and summarize them after a rollout."""

    def __init__(self, control_rate_hz):
        self.period_ns = 1_000_000_000 / control_rate_hz
        self.rows = []

    def record(
        self,
        *,
        chunk_index,
        step_in_chunk,
        observation_ready_ns,
        chunk_ready_ns,
        dispatch_ns,
        work_ns,
        joint_targets,
        gripper_target,
    ):
        """Record one completed dispatch with the observation used to predict its chunk."""
        self.rows.append(
            {
                "chunk_index": chunk_index,
                "step_in_chunk": step_in_chunk,
                "observation_ready_ns": observation_ready_ns,
                "chunk_ready_ns": chunk_ready_ns,
                "dispatch_ns": dispatch_ns,
                "work_ns": work_ns,
                "joint_targets": joint_targets,
                "gripper_target": gripper_target,
            }
        )

    def write(self, path):
        """Write the trace and its summary outside the control loop."""
        groups = {"boundary": [], "within_chunk": []}
        for previous, current in zip(self.rows, self.rows[1:]):
            group = (
                "boundary" if current["chunk_index"] != previous["chunk_index"] else "within_chunk"
            )
            joint_changes = [
                abs(after - before)
                for before, after in zip(previous["joint_targets"], current["joint_targets"])
            ]
            groups[group].append(
                (
                    current["dispatch_ns"] - previous["dispatch_ns"],
                    current["work_ns"] > self.period_ns,
                    joint_changes,
                    previous["gripper_target"] != current["gripper_target"],
                )
            )
        summary = {}
        for name, samples in groups.items():
            gaps = [sample[0] for sample in samples]
            joint_changes = [sample[2] for sample in samples]
            summary[name] = {
                "count": len(samples),
                "max_dispatch_gap_ns": max(gaps, default=None),
                "p95_dispatch_gap_ns": quantiles(gaps, n=100, method="inclusive")[94]
                if len(gaps) > 1
                else next(iter(gaps), None),
                "overruns_through_dispatch_return": sum(sample[1] for sample in samples),
                "max_abs_joint_target_change_rad": [
                    max(changes) for changes in zip(*joint_changes)
                ],
                "gripper_transitions": sum(sample[3] for sample in samples),
            }

        total_overruns = sum(row["work_ns"] > self.period_ns for row in self.rows)
        with Path(path).open("w", encoding="utf-8") as stream:
            json.dump(
                {
                    "control_period_ns": self.period_ns,
                    "total_overruns_through_dispatch_return": total_overruns,
                    "summary": summary,
                    "steps": self.rows,
                },
                stream,
            )
            stream.write("\n")
