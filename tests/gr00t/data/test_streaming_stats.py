# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.state_action.action_chunking import EndEffectorActionChunk
from gr00t.data.state_action.pose import EndEffectorPose
import gr00t.data.stats as stats_module
from gr00t.data.stats import calculate_dataset_statistics, calculate_stats_for_key
from gr00t.data.types import ActionFormat
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation


def _write_parquet(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(path, index=False)
    return path


def test_streaming_dataset_stats_match_exact_values_when_sample_fits(tmp_path, monkeypatch):
    first = _write_parquet(
        tmp_path / "part-0.parquet",
        {
            "state": [[0.0], [1.0], [2.0]],
            "action": [[0.0, 5.0], [1.0, 4.0], [2.0, 3.0]],
        },
    )
    second = _write_parquet(
        tmp_path / "part-1.parquet",
        {
            "state": [[3.0], [4.0], [5.0]],
            "action": [[3.0, 2.0], [4.0, 1.0], [5.0, 0.0]],
        },
    )
    monkeypatch.setattr(stats_module, "_available_memory_bytes", lambda: 1024 * 1024)
    monkeypatch.setattr(stats_module, "STATS_BATCH_SIZE", 2)

    result = calculate_dataset_statistics(
        [second, first],
        features=["state", "action"],
        total_rows=6,
    )

    state = np.arange(6, dtype=np.float32).reshape(-1, 1)
    action = np.column_stack((np.arange(6), np.arange(5, -1, -1))).astype(np.float32)
    for feature, values in (("state", state), ("action", action)):
        for name, expected in (
            ("mean", np.mean(values, axis=0)),
            ("std", np.std(values, axis=0)),
            ("min", np.min(values, axis=0)),
            ("max", np.max(values, axis=0)),
            ("q01", np.quantile(values, 0.01, axis=0)),
            ("q99", np.quantile(values, 0.99, axis=0)),
        ):
            np.testing.assert_allclose(result[feature][name], expected)


def test_streaming_reservoir_obeys_memory_budget():
    accumulator = stats_module._StreamingStatistics(width=3, memory_budget_bytes=24)
    accumulator.update(np.arange(300, dtype=np.float32).reshape(100, 3))

    assert accumulator.sample_capacity == 2
    assert accumulator.sample_count == 2
    assert accumulator.count == 100
    result = accumulator.result()
    np.testing.assert_allclose(result["mean"], [148.5, 149.5, 150.5])
    np.testing.assert_allclose(result["min"], [0.0, 1.0, 2.0])
    np.testing.assert_allclose(result["max"], [297.0, 298.0, 299.0])
    assert np.all(np.asarray(result["q01"]) <= np.asarray(result["q99"]))


def test_vectorized_eef_conversion_matches_pose_chunk_conversion():
    rng = np.random.default_rng(42)
    window_count = 5
    horizon = 4
    reference_rotations = Rotation.from_euler("xyz", rng.normal(size=(window_count, 3))).as_matrix()
    action_rotations = Rotation.from_euler(
        "xyz",
        rng.normal(size=(window_count * horizon, 3)),
    ).as_matrix().reshape(window_count, horizon, 3, 3)
    references = np.concatenate(
        (
            rng.normal(size=(window_count, 3)),
            reference_rotations[..., :2, :].reshape(window_count, 6),
        ),
        axis=1,
    ).astype(np.float32)
    action_windows = np.concatenate(
        (
            rng.normal(size=(window_count, horizon, 3)),
            action_rotations[..., :2, :].reshape(window_count, horizon, 6),
        ),
        axis=2,
    ).astype(np.float32)

    actual = stats_module._vectorized_eef_relative_actions(references, action_windows)
    expected = []
    for reference, actions in zip(references, action_windows):
        reference_pose = EndEffectorPose.from_action_format(reference, ActionFormat.XYZ_ROT6D)
        action_chunk = EndEffectorActionChunk.from_array(actions, ActionFormat.XYZ_ROT6D)
        expected.append(
            action_chunk.relative_chunking(reference_frame=reference_pose)
            .to(ActionFormat.XYZ_ROT6D)
            .astype(np.float32)
        )

    np.testing.assert_allclose(actual, np.stack(expected), rtol=1e-6, atol=1e-6)


def test_relative_stats_stream_episodes_and_preserve_action_shape(tmp_path, monkeypatch):
    (tmp_path / "meta").mkdir()
    (tmp_path / "meta" / "info.json").write_text(json.dumps({"total_frames": 4}))

    class StubLoader:
        def __init__(self, *_args, **_kwargs):
            pass

        def __len__(self):
            return 2

        def load_relative_actions(self, episode_id):
            if episode_id == 0:
                return [
                    np.array([[0, 1], [2, 3]], dtype=np.float32),
                    np.array([[4, 5], [6, 7]], dtype=np.float32),
                ]
            return [np.array([[8, 9], [10, 11]], dtype=np.float32)]

    monkeypatch.setattr(stats_module, "RelativeActionLoader", StubLoader)
    monkeypatch.setattr(stats_module, "_available_memory_bytes", lambda: 1024 * 1024)

    result = calculate_stats_for_key(
        tmp_path,
        EmbodimentTag.OXE_DROID_RELATIVE_EEF_RELATIVE_JOINT,
        "eef_9d",
    )

    values = np.array(
        [
            [[0, 1], [2, 3]],
            [[4, 5], [6, 7]],
            [[8, 9], [10, 11]],
        ],
        dtype=np.float32,
    )
    for name in ("mean", "std", "min", "max", "q01", "q99"):
        expected = {
            "mean": np.mean,
            "std": np.std,
            "min": np.min,
            "max": np.max,
            "q01": lambda array, axis: np.quantile(array, 0.01, axis=axis),
            "q99": lambda array, axis: np.quantile(array, 0.99, axis=axis),
        }[name](values, axis=0)
        np.testing.assert_allclose(result[name], expected)
        assert result[name].shape == (2, 2)
