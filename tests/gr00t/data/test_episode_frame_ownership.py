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

"""Regression tests for per-frame memory ownership in LeRobotEpisodeLoader (issue #847).

Video decoding returns a single batched NumPy array (often backed by a PyTorch tensor).
Individual frames stored in the episode DataFrame must own their memory so that a single
sample lingering in the shuffle buffer cannot retain the entire decoded split buffer.
"""

import gc
import weakref

from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
import numpy as np
import pandas as pd
import torch


def _make_stub_loader(episode_length: int) -> LeRobotEpisodeLoader:
    """Construct a minimal LeRobotEpisodeLoader bypassing disk metadata I/O."""
    loader = object.__new__(LeRobotEpisodeLoader)
    loader.episodes_metadata = [{"episode_index": 0, "length": episode_length}]
    loader.modality_configs = {}
    loader._load_parquet_data = lambda episode_id: pd.DataFrame(
        {"timestamp": np.arange(episode_length, dtype=np.float32)}
    )
    loader._load_mask_data = lambda episode_id, indices: {}
    return loader


def _root_storage_bytes(arr: np.ndarray) -> int:
    """Return the byte size of the root allocation backing ``arr``."""
    root = arr
    while isinstance(root, np.ndarray) and root.base is not None:
        root = root.base
    if isinstance(root, np.ndarray):
        return root.nbytes
    return root.untyped_storage().nbytes()


def test_load_episode_full_copies_video_frames_from_batched_tensor():
    """Full-episode load detaches each frame from the batched decode tensor."""
    n_frames = 16
    loader = _make_stub_loader(n_frames)
    batched_tensor = torch.arange(n_frames * 8 * 8 * 3, dtype=torch.uint8).reshape(
        n_frames, 8, 8, 3
    )
    expected = batched_tensor.numpy().copy()
    tensor_ref = weakref.ref(batched_tensor)

    def fake_load_video(episode_id, indices):
        nonlocal batched_tensor
        arr = batched_tensor.numpy()
        batched_tensor = None
        return {"cam": arr}

    loader._load_video_data = fake_load_video

    df = loader.load_episode(0)
    gc.collect()

    assert tensor_ref() is None, "Batched decode tensor is still retained by episode frames"
    frames = df["video.cam"].tolist()
    assert len(frames) == n_frames
    for idx, frame in enumerate(frames):
        assert frame.base is None
        assert frame.flags.owndata
        assert _root_storage_bytes(frame) == frame.nbytes
        np.testing.assert_array_equal(frame, expected[idx])


def test_load_episode_selected_frames_copies_video_frames_from_batched_tensor():
    """Sparse-frame load (fast loader path) detaches each selected frame from the batch."""
    episode_length = 32
    selected = np.array([2, 10, 25], dtype=np.int64)
    loader = _make_stub_loader(episode_length)

    batched_tensor = torch.arange(len(selected) * 8 * 8 * 3, dtype=torch.uint8).reshape(
        len(selected), 8, 8, 3
    )
    expected = batched_tensor.numpy().copy()
    tensor_ref = weakref.ref(batched_tensor)

    def fake_load_video(episode_id, indices):
        nonlocal batched_tensor
        np.testing.assert_array_equal(indices, selected)
        arr = batched_tensor.numpy()
        batched_tensor = None
        return {"cam": arr}

    loader._load_video_data = fake_load_video

    df = loader.load_episode(0, select_frames=lambda length: selected)
    gc.collect()

    assert tensor_ref() is None, "Batched decode tensor is still retained by selected frames"
    col = df["video.cam"].tolist()
    for pos, row in enumerate(selected):
        frame = col[row]
        assert frame is not None
        assert frame.base is None
        assert frame.flags.owndata
        assert _root_storage_bytes(frame) == frame.nbytes
        np.testing.assert_array_equal(frame, expected[pos])
    for row in range(episode_length):
        if row not in set(selected.tolist()):
            assert col[row] is None


def test_load_episode_copies_mask_frames_from_batched_array():
    """Mask frames are also copied so they do not retain the full-episode mask array."""
    n_frames = 12
    loader = _make_stub_loader(n_frames)
    loader._load_video_data = lambda episode_id, indices: {}

    batched_masks = np.arange(n_frames * 6 * 6, dtype=np.uint8).reshape(n_frames, 6, 6)
    expected = batched_masks.copy()

    def fake_load_mask(episode_id, indices):
        nonlocal batched_masks
        arr = batched_masks
        batched_masks = None
        return {"seg": arr}

    loader._load_mask_data = fake_load_mask

    df = loader.load_episode(0)
    masks = df["mask.seg"].tolist()
    assert len(masks) == n_frames
    for idx, mask in enumerate(masks):
        assert mask.base is None
        assert mask.flags.owndata
        assert _root_storage_bytes(mask) == mask.nbytes
        np.testing.assert_array_equal(mask, expected[idx])
