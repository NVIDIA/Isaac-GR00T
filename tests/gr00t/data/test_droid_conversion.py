import numpy as np
import pandas as pd
import pytest
from scripts.convert_droid_v3_to_gr00t import _transform_episode


def _episode_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "observation.state.cartesian_position": [[1, 2, 3, 0, 0, 0]],
            "observation.state.gripper_position": [[0.25]],
            "observation.state.joint_position": [list(range(7))],
            "action.cartesian_position": [[4, 5, 6, 0, 0, 0]],
            "action.gripper_position": [[0.75]],
            "action.joint_position": [list(range(7, 14))],
            "task_index": [12],
        }
    )


def test_transform_episode_builds_groot_vectors_and_remaps_indices():
    transformed, task_indices = _transform_episode(_episode_frame(), output_episode_index=3)

    state = np.asarray(transformed.loc[0, "observation.state"])
    action = np.asarray(transformed.loc[0, "action"])
    np.testing.assert_array_equal(state[:3], [1, 2, 3])
    assert state.shape == (17,)
    assert state[9] == pytest.approx(0.25)
    np.testing.assert_array_equal(state[10:], np.arange(7))
    np.testing.assert_array_equal(action[:3], [4, 5, 6])
    assert action.shape == (17,)
    assert action[9] == pytest.approx(0.75)
    np.testing.assert_array_equal(action[10:], np.arange(7, 14))
    assert transformed.loc[0, "episode_index"] == 3
    assert transformed.loc[0, "index"] == 0
    assert task_indices == {12}


def test_transform_episode_rejects_wrong_joint_width():
    frame = _episode_frame()
    frame.at[0, "observation.state.joint_position"] = [0, 1]

    with pytest.raises(ValueError, match="observation.state.joint_position"):
        _transform_episode(frame, output_episode_index=0)
