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

from gr00t.configs.base_config import Config
from gr00t.configs.data.data_config import DataConfig, SingleDatasetConfig
from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS
from gr00t.data.dataset.factory import DatasetFactory
from gr00t.data.dataset.sharded_mixture_dataset import merge_statistics
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.state_action.state_action_processor import StateActionProcessor
from gr00t.data.stats import calculate_dataset_statistics
from gr00t.data.types import (
    ActionConfig,
    ActionFormat,
    ActionRepresentation,
    ActionType,
    ModalityConfig,
)
from gr00t.data.utils import to_json_serializable
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest


def _samples(rows):
    # Near-constant, constant (non-exact decimal), and ordinary features.
    pair = np.array([[0.7, 0.7, -2.0], [0.700002, 0.7, 1.5]], dtype=np.float32)
    return np.tile(pair, (rows // 2, 1))


def _write_parquet(path, **features):
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = {
        key: pa.FixedSizeListArray.from_arrays(pa.array(values.ravel()), values.shape[-1])
        for key, values in features.items()
    }
    pq.write_table(pa.table(columns), path)
    return path


def _reference_stats(values):
    data = values.astype(np.float64)
    mean = data.mean(axis=0)
    return {
        "mean": mean,
        "std": np.sqrt(np.mean((data - mean) ** 2, axis=0)),
        "min": data.min(axis=0),
        "max": data.max(axis=0),
        "q01": np.quantile(data, 0.01, axis=0),
        "q99": np.quantile(data, 0.99, axis=0),
    }


def _assert_moments(stats, values):
    expected = _reference_stats(values)
    np.testing.assert_allclose(stats["mean"], expected["mean"], atol=1e-10, rtol=0)
    np.testing.assert_allclose(stats["std"], expected["std"], atol=0, rtol=1e-4)


@pytest.mark.parametrize("rows", [1_000, 100_000])
def test_parquet_moments_with_repetition_reordering_and_shards(tmp_path, rows):
    data = _samples(rows)
    whole = _write_parquet(tmp_path / "whole.parquet", action=data)
    parts = (data[137:][::-1], data[:137][::-1])
    shards = [
        _write_parquet(tmp_path / f"part{i}.parquet", action=part) for i, part in enumerate(parts)
    ]

    _assert_moments(calculate_dataset_statistics([whole])["action"], data)
    _assert_moments(calculate_dataset_statistics(shards)["action"], data)
    per_shard_stats = [calculate_dataset_statistics([shard]) for shard in shards]
    merged = merge_statistics(per_shard_stats, [len(part) for part in parts])
    _assert_moments(merged["action"], data)


@pytest.mark.parametrize("relative", [False, True])
def test_mixture_preserves_variance_between_adjacent_float32_values(relative):
    first = np.float32(0.7)
    second = np.nextafter(first, np.float32(1))
    data = np.repeat(
        np.array([[first, first, -2.0], [second, first, 1.5]], np.float32), [2, 5], axis=0
    )
    if relative:
        data = np.stack((data, -data), axis=1)
    parts = np.split(data, [2])
    stats = [{"joint": _reference_stats(part)} for part in parts]
    weights = np.array([len(part) for part in parts], dtype=np.float32)

    _assert_moments(merge_statistics(stats, weights, relative)["joint"], data)
    _assert_moments(merge_statistics(stats[::-1], weights[::-1], relative)["joint"], data)


def test_training_refreshes_legacy_raw_and_relative_moments(tmp_path, monkeypatch):
    tag = EmbodimentTag.NEW_EMBODIMENT.value
    modalities = {
        "state": ModalityConfig([0], ["joint"], mean_std_embedding_keys=["joint"]),
        "action": ModalityConfig(
            [0, 1],
            ["joint"],
            mean_std_embedding_keys=["joint"],
            action_configs=[
                ActionConfig(
                    ActionRepresentation.RELATIVE, ActionType.NON_EEF, ActionFormat.DEFAULT
                )
            ],
        ),
    }
    monkeypatch.setitem(MODALITY_CONFIGS, tag, modalities)
    action = _samples(1_002)[:-1] + np.float32(0.125)
    state = np.full_like(action, 0.125)
    relative = action - state
    chunks = np.stack((relative[:-1], relative[1:]), axis=1)
    parquet = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
    features = {"observation.state": state, "action": action}
    _write_parquet(tmp_path / parquet.format(episode_chunk=0, episode_index=0), **features)
    meta = tmp_path / "meta"
    meta.mkdir()
    info = {
        "data_path": parquet,
        "chunks_size": 1_000,
        "features": {key: {"dtype": "float32", "shape": [3]} for key in features},
    }
    (meta / "info.json").write_text(json.dumps(info))
    (meta / "modality.json").write_text(
        json.dumps({key: {"joint": {"start": 0, "end": 3}} for key in modalities})
    )
    (meta / "episodes.jsonl").write_text(
        json.dumps({"episode_index": 0, "length": len(action)}) + "\n"
    )
    (meta / "tasks.jsonl").touch()

    # Fingerprints produced before the moment algorithm was part of the cache key.
    legacy_caches = [
        (
            "stats.json",
            features,
            {
                "observation.state": "sha256:7b76f0e2f60dfe47c29ffd669f0175d52edbf7dbc7d6fa89e050a252f53f37c9",
                "action": "sha256:1196a723356ed3ed059c4d5316442f302c709dc3ced9e7af37297dd3dffee1dd",
            },
        ),
        (
            "relative_stats.json",
            {"joint": chunks},
            {"joint": "sha256:08884e219d3cc1505e37dba3c16aa53e1f6c1c1fd21e6d880b0eed6d0c9628e1"},
        ),
    ]
    for filename, values, fingerprints in legacy_caches:
        legacy = {
            key: dict(_reference_stats(data), mean=data.mean(axis=0), std=data.std(axis=0))
            for key, data in values.items()
        }
        legacy["__fingerprints__"] = fingerprints
        (meta / filename).write_text(json.dumps(to_json_serializable(legacy)))

    config = Config(
        data=DataConfig(
            datasets=[SingleDatasetConfig([str(tmp_path)], embodiment_tag=tag)],
            modality_configs={tag: modalities},
            num_shards_per_epoch=1,
        )
    )
    processor = StateActionProcessor(
        {tag: modalities}, use_relative_action=True, clip_outliers=False
    )
    mixture, _ = DatasetFactory(config).build(processor)

    for filename, values, fingerprints in legacy_caches:
        refreshed = json.loads((meta / filename).read_text())
        for key, data in values.items():
            assert refreshed["__fingerprints__"][key] != fingerprints[key]
            _assert_moments(refreshed[key], data)

    merged = mixture.get_dataset_statistics()[tag]
    _assert_moments(merged["relative_action"]["joint"], chunks)
    normalized = processor.apply_action({"joint": action[:2]}, tag, {"joint": state[:1]})["joint"]
    expected = chunks[0].copy()
    expected[:, [0, 2]] = [[-1, -1], [1, 1]]
    np.testing.assert_array_equal(normalized, expected)
