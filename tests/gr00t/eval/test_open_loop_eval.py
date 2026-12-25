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

from unittest.mock import MagicMock

from gr00t.data.types import EmbodimentTag, ModalityConfig
from gr00t.eval.open_loop_eval import evaluate_single_trajectory
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
import pytest


@pytest.mark.parametrize(
    "state_dim, steps, expected_state",
    [(1, 3, [0, 1, 2]), (1, 6, [0, 1, 2, 3, 4]), (2, 3, None)],
)
def test_plot_joint_states_for_evaluated_steps(
    monkeypatch, tmp_path, state_dim, steps, expected_state
):
    loader = MagicMock()
    loader.modality_configs = {
        "state": ModalityConfig([0], ["joint"]),
        "action": ModalityConfig([0, 1], ["joint"]),
        "video": ModalityConfig([0], ["front"]),
        "language": ModalityConfig([0], ["task"]),
    }
    loader.__getitem__.return_value = pd.DataFrame(
        {
            "state.joint": [np.full(state_dim, i) for i in range(5)],
            "action.joint": [np.zeros(1)] * 5,
            "video.front": [np.zeros((2, 2, 3), dtype=np.uint8)] * 5,
            "language.task": "move",
        }
    )
    policy = MagicMock()
    policy.get_action.return_value = ({"joint": np.zeros((1, 2, 1))}, {})
    figures = []
    monkeypatch.setattr(plt, "savefig", lambda _: figures.append(plt.gcf()))

    evaluate_single_trajectory(
        policy,
        loader,
        0,
        EmbodimentTag.NEW_EMBODIMENT,
        steps=steps,
        execution_horizon=2,
        save_plot_path=str(tmp_path / "traj.png"),
    )

    lines = {line.get_label(): line.get_ydata() for line in figures[0].axes[0].lines}
    if expected_state is None:
        assert "state joints" not in lines
    else:
        np.testing.assert_array_equal(lines["state joints"], expected_state)
