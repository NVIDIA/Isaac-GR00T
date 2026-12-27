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

"""Tests for EEF (End Effector) action format support.

Covers:
- EndEffectorPose.from_action_format() for all ActionFormat variants
- EndEffectorActionChunk.from_array() for all ActionFormat variants
- Absolute -> relative -> absolute roundtrip consistency
- Timestamp cleanup during joint and end-effector interpolation
"""

from gr00t.data.state_action.action_chunking import EndEffectorActionChunk, JointActionChunk
from gr00t.data.state_action.pose import EndEffectorPose, JointPose
from gr00t.data.types import ActionFormat
import numpy as np
import pytest
from scipy.spatial.transform import Rotation


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["joint", "eef"])
@pytest.mark.parametrize(
    "times,values",
    [
        ([0, 1, 2, 3, 4], [0.0, 0.1, 0.2, 0.3, 0.4]),
        ([0, 3, 1, 2, 4], [0.0, 0.3, 0.2, 0.1, 0.4]),
        ([0, 2, 1, 2, 4], [0.0, 0.2, 0.3, 0.1, 0.4]),
    ],
    ids=["monotonic-control", "successive-backward-times", "duplicate-after-backward-time"],
)
def test_interpolation_compares_with_last_retained_timestamp(kind, times, values):
    if kind == "joint":
        chunk = JointActionChunk([JointPose([value]) for value in values], times=times)
    else:
        chunk = EndEffectorActionChunk(
            [
                EndEffectorPose(
                    translation=np.array([value, 0.0, 0.0]),
                    rotation=Rotation.from_euler("z", value).as_matrix(),
                    rotation_type="matrix",
                )
                for value in values
            ],
            times=times,
        )
    result = chunk.interpolate(times=np.arange(5))
    actual = [pose.joints[0] if kind == "joint" else pose.translation[0] for pose in result.poses]
    np.testing.assert_allclose(actual, np.arange(5) * 0.1, atol=1e-12)
    if kind == "eef":
        np.testing.assert_allclose(
            [pose.rotvec[2] for pose in result.poses], np.arange(5) * 0.1, atol=1e-12
        )


def _random_pose() -> EndEffectorPose:
    """Create a random EndEffectorPose with valid rotation."""
    translation = np.random.randn(3)
    rotation = Rotation.random()
    return EndEffectorPose(
        translation=translation,
        rotation=rotation.as_quat(),
        rotation_type="quat",
        rotation_order="xyzw",
    )


@pytest.mark.parametrize("quat", [[0.5, -0.5, 0.5, -0.5], [0.0, 1.0, 0.0, 0.0]])
def test_pose_equality_ignores_quaternion_sign(quat):
    pose = EndEffectorPose(rotation=quat, rotation_type="quat")
    opposite = EndEffectorPose(rotation=-np.array(quat), rotation_type="quat")
    assert pose == opposite


def test_pose_equality_still_distinguishes_rotation_and_translation():
    quat = [0.5, 0.5, 0.5, 0.5]
    pose = EndEffectorPose(rotation=quat, rotation_type="quat")
    # Changing only one component's sign changes the rotation.
    assert pose != EndEffectorPose(rotation=[0.5, -0.5, 0.5, 0.5], rotation_type="quat")
    assert pose != EndEffectorPose(translation=[1, 0, 0], rotation=quat, rotation_type="quat")


# ---------------------------------------------------------------------------
# TestEndEffectorPoseFromActionFormat
# ---------------------------------------------------------------------------


class TestEndEffectorPoseFromActionFormat:
    """Test EndEffectorPose.from_action_format() for all three ActionFormat variants."""

    def test_xyz_rot6d(self):
        original = _random_pose()
        flat = original.xyz_rot6d  # shape (9,)
        reconstructed = EndEffectorPose.from_action_format(flat, ActionFormat.XYZ_ROT6D)

        np.testing.assert_allclose(reconstructed.translation, original.translation, atol=1e-6)
        np.testing.assert_allclose(
            reconstructed.rotation_matrix, original.rotation_matrix, atol=1e-6
        )

    def test_xyz_rotvec(self):
        original = _random_pose()
        flat = original.xyz_rotvec  # shape (6,)
        reconstructed = EndEffectorPose.from_action_format(flat, ActionFormat.XYZ_ROTVEC)

        np.testing.assert_allclose(reconstructed.translation, original.translation, atol=1e-6)
        np.testing.assert_allclose(
            reconstructed.rotation_matrix, original.rotation_matrix, atol=1e-6
        )

    def test_default_homogeneous(self):
        original = _random_pose()
        flat = original.homogeneous.flatten()  # shape (16,)
        reconstructed = EndEffectorPose.from_action_format(flat, ActionFormat.DEFAULT)

        np.testing.assert_allclose(reconstructed.translation, original.translation, atol=1e-6)
        np.testing.assert_allclose(
            reconstructed.rotation_matrix, original.rotation_matrix, atol=1e-6
        )

    def test_invalid_format_raises(self):
        with pytest.raises(ValueError, match="Unsupported ActionFormat"):
            EndEffectorPose.from_action_format(np.zeros(9), "not_a_format")


# ---------------------------------------------------------------------------
# TestEndEffectorActionChunkFromArray
# ---------------------------------------------------------------------------


class TestEndEffectorActionChunkFromArray:
    """Test EndEffectorActionChunk.from_array() for all three ActionFormat variants."""

    @pytest.mark.parametrize(
        "action_format, dim",
        [
            (ActionFormat.XYZ_ROT6D, 9),
            (ActionFormat.XYZ_ROTVEC, 6),
        ],
    )
    def test_from_array_creates_correct_length(self, action_format, dim):
        n_poses = 5
        poses = [_random_pose() for _ in range(n_poses)]
        chunk = EndEffectorActionChunk(poses)
        array = chunk.to(action_format)  # shape (n_poses, dim)

        assert array.shape == (n_poses, dim)

        reconstructed = EndEffectorActionChunk.from_array(array, action_format)
        assert len(reconstructed) == n_poses

    def test_from_array_default_format(self):
        n_poses = 3
        poses = [_random_pose() for _ in range(n_poses)]
        chunk = EndEffectorActionChunk(poses)
        array = chunk.to(ActionFormat.DEFAULT)  # shape (n_poses, 4, 4)

        # Flatten each 4x4 matrix for from_array (expects 2-D input)
        flat_array = array.reshape(n_poses, 16)
        reconstructed = EndEffectorActionChunk.from_array(flat_array, ActionFormat.DEFAULT)
        assert len(reconstructed) == n_poses

    @pytest.mark.parametrize(
        "action_format, dim",
        [
            (ActionFormat.XYZ_ROT6D, 9),
            (ActionFormat.XYZ_ROTVEC, 6),
        ],
    )
    def test_from_array_roundtrip(self, action_format, dim):
        """to() -> from_array() -> to() should reproduce the same array."""
        poses = [_random_pose() for _ in range(4)]
        original_array = EndEffectorActionChunk(poses).to(action_format)

        reconstructed_array = EndEffectorActionChunk.from_array(original_array, action_format).to(
            action_format
        )

        np.testing.assert_allclose(reconstructed_array, original_array, atol=1e-5)


# ---------------------------------------------------------------------------
# TestEefRoundtrip
# ---------------------------------------------------------------------------


class TestEefRoundtrip:
    """Absolute -> relative -> absolute roundtrip tests for EEF actions."""

    @pytest.mark.parametrize(
        "action_format",
        [ActionFormat.XYZ_ROT6D, ActionFormat.XYZ_ROTVEC],
    )
    def test_absolute_relative_absolute_roundtrip(self, action_format):
        """Convert to relative and back; the result should match the original."""
        reference = _random_pose()
        absolute_poses = [_random_pose() for _ in range(5)]
        absolute_chunk = EndEffectorActionChunk(absolute_poses)

        # absolute -> relative
        relative_chunk = absolute_chunk.relative_chunking(reference_frame=reference)

        # relative -> absolute
        recovered_chunk = relative_chunk.to_absolute_chunking(reference_frame=reference)

        # Compare in the chosen action_format representation
        original_array = absolute_chunk.to(action_format)
        recovered_array = recovered_chunk.to(action_format)

        np.testing.assert_allclose(recovered_array, original_array, atol=1e-5)

    @pytest.mark.parametrize(
        "action_format",
        [ActionFormat.XYZ_ROT6D, ActionFormat.XYZ_ROTVEC],
    )
    def test_roundtrip_via_flat_arrays(self, action_format):
        """Full pipeline: array -> from_array -> relative -> to -> from_array -> absolute -> to."""
        reference = _random_pose()
        absolute_poses = [_random_pose() for _ in range(4)]
        original_array = EndEffectorActionChunk(absolute_poses).to(action_format)
        ref_flat = (
            reference.xyz_rot6d if action_format == ActionFormat.XYZ_ROT6D else reference.xyz_rotvec
        )

        # Reconstruct from flat arrays, compute relative, serialize
        abs_chunk = EndEffectorActionChunk.from_array(original_array, action_format)
        ref_pose = EndEffectorPose.from_action_format(ref_flat, action_format)
        rel_chunk = abs_chunk.relative_chunking(reference_frame=ref_pose)
        rel_array = rel_chunk.to(action_format)

        # Reconstruct relative from flat, convert back to absolute, serialize
        rel_chunk2 = EndEffectorActionChunk.from_array(rel_array, action_format)
        ref_pose2 = EndEffectorPose.from_action_format(ref_flat, action_format)
        recovered_chunk = rel_chunk2.to_absolute_chunking(reference_frame=ref_pose2)
        recovered_array = recovered_chunk.to(action_format)

        np.testing.assert_allclose(recovered_array, original_array, atol=1e-5)
