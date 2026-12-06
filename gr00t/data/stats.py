#!/usr/bin/env python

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

"""
Calculate dataset statistics for LeRobot datasets.

Usage:
    python gr00t/data/stats.py --dataset-path <dataset_path> --embodiment-tag <embodiment_tag>
    python gr00t/data/stats.py --dataset-path <dataset_path> --embodiment-tag <embodiment_tag> --modality-config-path <config.py>

Args:
    dataset_path: Path to the dataset.
    embodiment_tag: Embodiment tag to use to load modality configurations.
    modality_config_path: Optional path to a .py config file for custom embodiment tags not in the built-in registry.
"""

import hashlib
import json
import logging
import os
from pathlib import Path
import tempfile
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation
from tqdm import tqdm

from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS
from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
from gr00t.data.state_action.action_chunking import EndEffectorActionChunk
from gr00t.data.state_action.pose import EndEffectorPose
from gr00t.data.types import (
    ActionFormat,
    ActionRepresentation,
    ActionType,
    EmbodimentTag,
    ModalityConfig,
)
from gr00t.data.utils import to_json_serializable


LE_ROBOT_DATA_FILENAME = "data/*/*.parquet"
LE_ROBOT_INFO_FILENAME = "meta/info.json"
LE_ROBOT_STATS_FILENAME = "meta/stats.json"
LE_ROBOT_REL_STATS_FILENAME = "meta/relative_stats.json"
STATS_MEMORY_FRACTION = 0.5
STATS_BATCH_SIZE = 8192
STATS_ALGORITHM_VERSION = "streaming-reservoir-v1"

logger = logging.getLogger(__name__)

# Reserved top-level key, used inside both ``relative_stats.json`` and
# ``stats.json``, mapping ``entry_name -> fingerprint``. Sits next to the
# per-entry stat dicts; in-tree consumers always look up entries by name, so
# the reserved key does not collide.
STATS_FINGERPRINTS_KEY = "__fingerprints__"


def _available_memory_bytes() -> int:
    """Return currently available system memory."""
    meminfo_path = Path("/proc/meminfo")
    if meminfo_path.is_file():
        for line in meminfo_path.read_text().splitlines():
            if line.startswith("MemAvailable:"):
                available = int(line.split()[1]) * 1024
                if available <= 0:
                    raise RuntimeError(
                        f"System reported invalid available memory: {available} bytes"
                    )
                return available

    try:
        pages = os.sysconf("SC_AVPHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, OSError, ValueError) as exc:
        raise RuntimeError(
            "Unable to determine available memory for bounded stats calculation"
        ) from exc
    available = int(pages) * int(page_size)
    if available <= 0:
        raise RuntimeError(f"System reported invalid available memory: {available} bytes")
    return available


class _StreamingStatistics:
    """Exact online moments plus a bounded uniform reservoir for percentile estimates."""

    def __init__(
        self,
        width: int,
        memory_budget_bytes: int,
        max_samples: int | None = None,
    ) -> None:
        if width < 1:
            raise ValueError(f"Statistics width must be positive, got {width}")
        if memory_budget_bytes < 1:
            raise ValueError(
                f"Statistics memory budget must be positive, got {memory_budget_bytes}"
            )

        bytes_per_sample = width * np.dtype(np.float32).itemsize
        capacity = max(1, memory_budget_bytes // bytes_per_sample)
        if max_samples is not None:
            if max_samples < 1:
                raise ValueError(f"Maximum sample count must be positive, got {max_samples}")
            capacity = min(capacity, max_samples)
        self.sample_capacity = max(1, capacity)
        self.samples = np.empty((self.sample_capacity, width), dtype=np.float32)
        self.sample_count = 0
        self.count = 0
        self.mean = np.zeros(width, dtype=np.float64)
        self.m2 = np.zeros(width, dtype=np.float64)
        self.minimum = np.full(width, np.inf, dtype=np.float64)
        self.maximum = np.full(width, -np.inf, dtype=np.float64)
        self.rng = np.random.default_rng(0)

    def update(self, values: np.ndarray) -> None:
        values = np.asarray(values, dtype=np.float64)
        if values.ndim == 1:
            values = values.reshape(-1, 1)
        if values.ndim != 2 or values.shape[1] != self.mean.size:
            raise ValueError(
                f"Expected a 2D batch with width {self.mean.size}, got shape {values.shape}"
            )
        batch_count = values.shape[0]
        if batch_count == 0:
            return

        previous_count = self.count
        batch_mean = np.mean(values, axis=0)
        batch_m2 = np.sum((values - batch_mean) ** 2, axis=0)
        if previous_count == 0:
            self.mean = batch_mean
            self.m2 = batch_m2
        else:
            total_count = previous_count + batch_count
            delta = batch_mean - self.mean
            self.mean += delta * batch_count / total_count
            self.m2 += batch_m2 + delta**2 * previous_count * batch_count / total_count
        self.minimum = np.minimum(self.minimum, np.min(values, axis=0))
        self.maximum = np.maximum(self.maximum, np.max(values, axis=0))

        sample_values = values.astype(np.float32, copy=False)
        fill_count = min(batch_count, self.sample_capacity - self.sample_count)
        if fill_count:
            fill_end = self.sample_count + fill_count
            self.samples[self.sample_count : fill_end] = sample_values[:fill_count]
            self.sample_count = fill_end

        if fill_count < batch_count:
            remaining = sample_values[fill_count:]
            global_indices = np.arange(
                previous_count + fill_count + 1,
                previous_count + batch_count + 1,
                dtype=np.int64,
            )
            selected_slots = self.rng.integers(0, high=global_indices, dtype=np.int64)
            replace_mask = selected_slots < self.sample_capacity
            if np.any(replace_mask):
                slots = selected_slots[replace_mask]
                incoming_indices = np.flatnonzero(replace_mask)
                unique_slots, reverse_indices = np.unique(slots[::-1], return_index=True)
                self.samples[unique_slots] = remaining[incoming_indices[::-1][reverse_indices]]

        self.count += batch_count

    def result(self) -> dict[str, list[float]]:
        if self.count == 0:
            raise ValueError("Cannot calculate statistics for an empty dataset")
        quantiles = np.quantile(self.samples[: self.sample_count], [0.01, 0.99], axis=0)
        return {
            "mean": self.mean.tolist(),
            "std": np.sqrt(np.maximum(self.m2 / self.count, 0)).tolist(),
            "min": self.minimum.tolist(),
            "max": self.maximum.tolist(),
            "q01": quantiles[0].tolist(),
            "q99": quantiles[1].tolist(),
        }


def _load_stats_cache(path: Path) -> dict[str, Any]:
    """Load a stats JSON cache, treating any unreadable state as "no cache".

    A stats file becomes unreadable when a previous writer was killed mid-flush
    (ENOSPC, SIGKILL, runner reboot) and left a 0-byte / truncated file behind.
    Without this guard, the leftover file traps every subsequent caller in a
    ``json.JSONDecodeError`` until a human deletes it — observed taking down 6
    of 8 retried test.unit.gpu jobs after a /shared NFS ENOSPC event.

    Empty file, missing file, JSON parse error, and OSError are all treated
    equivalently: regenerate from scratch. Callers MUST then write back via
    :func:`_dump_stats_cache_atomic` so the same partial-write scenario does
    not recur on the very next ENOSPC.
    """
    try:
        if not path.exists() or path.stat().st_size == 0:
            return {}
        with open(path, "r") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("[stats] discarding unreadable cache %s: %s; regenerating", path, exc)
        return {}


def _dump_stats_cache_atomic(path: Path, data: dict[str, Any], *, indent: int | None = 4) -> None:
    """Atomically write *data* as JSON to *path* via tmp-file + ``os.replace``.

    Avoids the leave-a-0-byte-file failure mode that motivates
    :func:`_load_stats_cache`: ``open(path, "w")`` truncates immediately, so a
    SIGKILL between truncate and the final ``write()`` poisons the cache for
    every future caller. Writing to a unique sibling temp file and then
    ``os.replace`` guarantees that *path* either points to the previous valid
    content (writer killed) or to the new fully-flushed content (writer
    succeeded) — never to a partial intermediate.

    The temp filename must be unique per writer. CI can run multiple GPU jobs
    against the same cached dataset path, and a fixed ``<name>.tmp`` lets one
    writer rename or clean up another writer's temp file.

    Best-effort cleanup of the tmp file on exception so we don't litter
    ``meta/`` with abandoned ``*.tmp`` shards.

    NFS durability: explicitly ``flush`` + ``fsync`` before ``os.replace`` so
    the tmp file's bytes are forced from the page cache to the storage
    backend before the rename makes the new name visible. Without this, a
    SIGKILL between a successful ``os.replace`` and the kernel's writeback
    can still leave a 0-byte file on NFS after a client reconnect — the
    very failure mode this helper exists to prevent.
    """
    tmp: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as f:
            tmp = Path(f.name)
            json.dump(data, f, indent=indent)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        if tmp is not None:
            try:
                tmp.unlink()
            except OSError:
                pass
        raise


def calculate_dataset_statistics(
    parquet_paths: list[Path],
    features: list[str] | None = None,
    *,
    total_rows: int | None = None,
) -> dict[str, dict[str, list[float]]]:
    """Calculate exact moments and bounded-sample percentiles from Parquet batches.

    Args:
        parquet_paths (list[Path]): List of paths to parquet files to process.
        features (list[str] | None): List of feature names to compute statistics for.
            If None, computes statistics for all columns in the data.
        total_rows: Optional known total number of rows, used to avoid probing every file.

    Returns:
        Mapping of feature names to statistics. Mean, std, min, and max are exact;
        q01 and q99 are estimates from a uniform reservoir limited to half of the
        available memory at the start of this calculation.
    """
    paths = sorted(parquet_paths)
    if not paths:
        raise ValueError("Cannot calculate statistics without Parquet files")
    feature_names = features if features is not None else pq.read_schema(paths[0]).names
    if not feature_names:
        return {}
    if total_rows is None:
        total_rows = sum(pq.read_metadata(path).num_rows for path in paths)
    if total_rows <= 0:
        raise ValueError(f"Cannot calculate statistics with {total_rows} rows")

    memory_budget = max(1, int(_available_memory_bytes() * STATS_MEMORY_FRACTION))
    accumulator: _StreamingStatistics | None = None
    feature_widths: list[int] | None = None
    for parquet_path in tqdm(paths, desc="Collecting parquet batches...", unit="file"):
        parquet_file = pq.ParquetFile(parquet_path)
        for record_batch in parquet_file.iter_batches(
            batch_size=STATS_BATCH_SIZE,
            columns=feature_names,
        ):
            frame = record_batch.to_pandas()
            feature_values = []
            batch_feature_widths = []
            for feature in feature_names:
                values = np.asarray(frame[feature].to_list(), dtype=np.float32)
                if values.ndim == 1:
                    values = values.reshape(-1, 1)
                else:
                    values = values.reshape(values.shape[0], -1)
                batch_feature_widths.append(values.shape[1])
                feature_values.append(values)
            if feature_widths is None:
                feature_widths = batch_feature_widths
            elif batch_feature_widths != feature_widths:
                raise ValueError(
                    f"Feature widths changed in {parquet_path}: "
                    f"expected {feature_widths}, got {batch_feature_widths}"
                )

            batch_values = np.concatenate(feature_values, axis=1)
            if accumulator is None:
                accumulator = _StreamingStatistics(
                    batch_values.shape[1],
                    memory_budget,
                    max_samples=total_rows,
                )
                logger.info(
                    "Streaming stats with a %d-byte reservoir budget; q01/q99 use up to %d samples",
                    memory_budget,
                    accumulator.sample_capacity,
                )
            accumulator.update(batch_values)

    if accumulator is None or feature_widths is None:
        raise ValueError("No rows found in the Parquet files")

    combined_stats = accumulator.result()
    statistics: dict[str, dict[str, list[float]]] = {}
    offset = 0
    for feature, width in zip(feature_names, feature_widths):
        statistics[feature] = {
            stat_name: combined_stats[stat_name][offset : offset + width]
            for stat_name in ("mean", "std", "min", "max", "q01", "q99")
        }
        offset += width
    return statistics


def _compute_stats_fingerprint(feature_name: str, feature_meta: dict) -> str:
    """Hash the feature schema and stats algorithm used by ``calculate_dataset_statistics``.

    Without this, ``meta/stats.json`` was reused whenever every feature name was
    still present, even if the underlying ``dtype`` / ``shape`` had changed
    (e.g. column dim grew, dtype widened) or the algorithm changed. Result:
    silently wrong normalization at training/eval time. Hashing the schema and
    algorithm version invalidates stale cached entries.
    """
    payload = {
        "feature": feature_name,
        "dtype": feature_meta.get("dtype"),
        "shape": feature_meta.get("shape"),
        "statistics_version": STATS_ALGORITHM_VERSION,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _stale_features(stats: dict | None, le_features: dict, lowdim_features: list[str]) -> list[str]:
    """Return the subset of ``lowdim_features`` whose cached entry is missing or stale.

    A feature is considered fresh iff its stat-dict has all six fields and its
    fingerprint in ``__fingerprints__`` matches the canonical hash for its
    current ``info.json`` schema. Anything else (missing info entry, missing
    stat entry, missing stat field, missing fingerprint, mismatched
    fingerprint) is treated as stale and recomputed.
    """
    if stats is None:
        return list(lowdim_features)
    fingerprints = stats.get(STATS_FINGERPRINTS_KEY)
    if not isinstance(fingerprints, dict):
        fingerprints = {}
    stale = []
    for feature in lowdim_features:
        feature_meta = le_features.get(feature)
        if feature_meta is None:
            stale.append(feature)
            continue
        if feature not in stats or not isinstance(stats[feature], dict):
            stale.append(feature)
            continue
        if any(k not in stats[feature] for k in ("mean", "std", "min", "max", "q01", "q99")):
            stale.append(feature)
            continue
        if fingerprints.get(feature) != _compute_stats_fingerprint(feature, feature_meta):
            stale.append(feature)
    return stale


def check_stats_validity(dataset_path: Path | str, features: list[str]):
    """Return True iff every feature in ``features`` has a fingerprint-matching cached entry.

    A True result means ``generate_stats`` can skip recomputation entirely. We
    re-derive the expected fingerprint from the *current* ``info.json`` so any
    schema drift since the cache was written invalidates it.
    """
    dataset_path = Path(dataset_path)
    stats = _load_stats_cache(dataset_path / LE_ROBOT_STATS_FILENAME)
    if not stats:
        return False
    info_path = dataset_path / LE_ROBOT_INFO_FILENAME
    if not info_path.exists():
        return False
    with open(info_path, "r") as f:
        le_features = json.load(f).get("features", {})
    return not _stale_features(stats, le_features, features)


def generate_stats(dataset_path: Path | str):
    dataset_path = Path(dataset_path)
    print(f"Generating stats for {str(dataset_path)}")
    with open(dataset_path / LE_ROBOT_INFO_FILENAME, "r") as f:
        info = json.load(f)
    le_features = info["features"]
    total_rows = info.get("total_frames")
    if not isinstance(total_rows, int) or total_rows <= 0:
        total_rows = None
    lowdim_features = [f for f in le_features if "float" in le_features[f]["dtype"]]

    stats_path = dataset_path / LE_ROBOT_STATS_FILENAME
    existing = _load_stats_cache(stats_path)
    stale = _stale_features(existing, le_features, lowdim_features)

    # Pull the reserved sidecar aside so the cleanup pass below can iterate
    # ``existing`` cleanly. Drop entries for features that no longer exist in
    # info.json (e.g. a sensor / DOF was removed in an upstream dataset rev)
    # so the on-disk file stays consistent with info.json under feature
    # churn — otherwise stale stat dicts accumulate without bound on shared
    # NFS. Any non-stat-dict, non-sidecar key is owned by an external writer
    # and is left untouched.
    fingerprints = existing.pop(STATS_FINGERPRINTS_KEY, None)
    if not isinstance(fingerprints, dict):
        fingerprints = {}
    lowdim_set = set(lowdim_features)
    dropped = False
    for f in [k for k in list(existing) if k not in lowdim_set and isinstance(existing[k], dict)]:
        del existing[f]
        dropped = True
    for f in [k for k in list(fingerprints) if k not in lowdim_set]:
        del fingerprints[f]
        dropped = True

    if not stale and not dropped:
        return

    parquet_files = list(dataset_path.glob(LE_ROBOT_DATA_FILENAME))
    fresh = (
        calculate_dataset_statistics(parquet_files, stale, total_rows=total_rows) if stale else {}
    )
    for feature, values in fresh.items():
        existing[feature] = values
        fingerprints[feature] = _compute_stats_fingerprint(feature, le_features[feature])

    existing[STATS_FINGERPRINTS_KEY] = fingerprints
    _dump_stats_cache_atomic(stats_path, existing)


def _rot6d_to_matrices(rotations: np.ndarray) -> np.ndarray:
    rotations = np.asarray(rotations).reshape((*rotations.shape[:-1], 2, 3))
    row1 = rotations[..., 0, :]
    row1 = row1 / np.linalg.norm(row1, axis=-1, keepdims=True)
    row2 = rotations[..., 1, :]
    row2 = row2 - np.sum(row1 * row2, axis=-1, keepdims=True) * row1
    row2 = row2 / np.linalg.norm(row2, axis=-1, keepdims=True)
    row3 = np.cross(row1, row2)
    return np.stack((row1, row2, row3), axis=-2)


def _vectorized_eef_relative_actions(
    references: np.ndarray,
    action_windows: np.ndarray,
) -> np.ndarray:
    """Vectorize the existing XYZ+rot6d relative-pose conversion for many windows."""
    reference_rotations = Rotation.from_matrix(_rot6d_to_matrices(references[..., 3:])).as_matrix()
    action_rotations = (
        Rotation.from_matrix(_rot6d_to_matrices(action_windows[..., 3:]).reshape(-1, 3, 3))
        .as_matrix()
        .reshape(*action_windows.shape[:2], 3, 3)
    )
    reference_rotations_inv = reference_rotations.transpose(0, 2, 1)

    relative_rotations = np.matmul(reference_rotations_inv[:, None], action_rotations)
    relative_rotations = Rotation.from_matrix(relative_rotations.reshape(-1, 3, 3)).as_matrix()
    relative_rotations = relative_rotations.reshape(*action_windows.shape[:2], 3, 3)

    translation_deltas = action_windows[..., :3].astype(np.float64) - references[
        :, None, :3
    ].astype(np.float64)
    relative_translations = np.einsum(
        "nij,nhj->nhi",
        reference_rotations_inv,
        translation_deltas,
    )
    relative_rot6d = relative_rotations[..., :2, :].reshape(*action_windows.shape[:2], 6)
    return np.concatenate((relative_translations, relative_rot6d), axis=-1).astype(np.float32)


class RelativeActionLoader:
    def __init__(self, dataset_path: Path | str, embodiment_tag: EmbodimentTag, action_key: str):
        self.dataset_path = Path(dataset_path)
        self.modality_configs: dict[str, ModalityConfig] = {}
        self.action_key = action_key
        # Check action config
        assert action_key in MODALITY_CONFIGS[embodiment_tag.value]["action"].modality_keys
        idx = MODALITY_CONFIGS[embodiment_tag.value]["action"].modality_keys.index(action_key)
        action_configs = MODALITY_CONFIGS[embodiment_tag.value]["action"].action_configs
        assert action_configs is not None, MODALITY_CONFIGS[embodiment_tag.value]["action"]
        self.action_config = action_configs[idx]
        self.modality_configs["action"] = ModalityConfig(
            delta_indices=MODALITY_CONFIGS[embodiment_tag.value]["action"].delta_indices,
            modality_keys=[action_key],
        )
        # Check state config
        state_key = self.action_config.state_key or action_key
        assert state_key in MODALITY_CONFIGS[embodiment_tag.value]["state"].modality_keys
        self.modality_configs["state"] = ModalityConfig(
            delta_indices=MODALITY_CONFIGS[embodiment_tag.value]["state"].delta_indices,
            modality_keys=[state_key],
        )
        # Check state-action consistency
        assert (
            self.modality_configs["state"].delta_indices[-1]
            == self.modality_configs["action"].delta_indices[0]
        )
        self.loader = LeRobotEpisodeLoader(dataset_path, self.modality_configs)

    def load_relative_actions(self, trajectory_id: int) -> list[np.ndarray]:
        df = self.loader[trajectory_id]

        # OPTIMIZATION: Extract columns once and convert to numpy arrays
        # This eliminates repeated DataFrame.__getitem__ and Series.__getitem__ calls
        if self.action_config.state_key is not None:
            state_key = f"state.{self.action_config.state_key}"
        else:
            state_key = f"state.{self.action_key}"
        action_key = f"action.{self.action_key}"

        # Convert to numpy arrays once - this is much faster than repeated pandas access
        state_data = np.stack(df[state_key].values)
        action_data = np.stack(df[action_key].values)
        action_delta_indices = np.asarray(
            self.modality_configs["action"].delta_indices,
            dtype=np.int64,
        )
        usable_length = len(df) - int(action_delta_indices[-1])
        if usable_length <= 0:
            return []

        starts = np.arange(usable_length)
        state_offset = self.modality_configs["state"].delta_indices[-1]
        references = state_data[state_offset + starts]
        action_windows = action_data[starts[:, None] + action_delta_indices]

        if (
            self.action_config.type == ActionType.EEF
            and self.action_config.format == ActionFormat.XYZ_ROT6D
        ):
            return list(_vectorized_eef_relative_actions(references, action_windows))
        if self.action_config.type == ActionType.NON_EEF:
            relative_actions = action_windows.astype(np.float64) - references[:, None, :].astype(
                np.float64
            )
            return [trajectory.astype(np.float32) for trajectory in relative_actions]

        trajectories = []
        for last_state, actions in zip(references, action_windows):
            if self.action_config.type != ActionType.EEF:
                raise ValueError(f"Unknown ActionType: {self.action_config.type}")
            action_format = self.action_config.format
            reference_frame = EndEffectorPose.from_action_format(last_state, action_format)
            traj = EndEffectorActionChunk.from_array(actions, action_format).relative_chunking(
                reference_frame=reference_frame
            )
            trajectories.append(traj.to(action_format).astype(np.float32))
        return trajectories

    def __len__(self) -> int:
        return len(self.loader)


def calculate_stats_for_key(
    dataset_path: Path | str,
    embodiment_tag: EmbodimentTag,
    group_key: str,
    max_episodes: int = -1,
) -> dict:
    loader = RelativeActionLoader(dataset_path, embodiment_tag, group_key)
    info_path = Path(dataset_path) / LE_ROBOT_INFO_FILENAME
    with open(info_path, "r") as f:
        total_rows = json.load(f).get("total_frames")
    if not isinstance(total_rows, int) or total_rows <= 0:
        total_rows = None

    accumulator: _StreamingStatistics | None = None
    output_shape: tuple[int, ...] | None = None
    for episode_id in tqdm(range(len(loader)), desc=f"Streaming trajectories for key {group_key}"):
        if max_episodes != -1 and episode_id >= max_episodes:
            break
        trajectories = loader.load_relative_actions(episode_id)
        if not trajectories:
            continue
        output_shape = trajectories[0].shape
        values = np.stack(trajectories).reshape(len(trajectories), -1)
        if accumulator is None:
            memory_budget = max(1, int(_available_memory_bytes() * STATS_MEMORY_FRACTION))
            accumulator = _StreamingStatistics(
                values.shape[1],
                memory_budget,
                max_samples=total_rows,
            )
            logger.info(
                "Streaming relative stats with a %d-byte reservoir budget; q01/q99 use up "
                "to %d samples",
                memory_budget,
                accumulator.sample_capacity,
            )
        elif values.shape[1] != accumulator.mean.size:
            raise ValueError(
                f"Relative action shape changed for {group_key}: "
                f"expected width {accumulator.mean.size}, got {values.shape[1]}"
            )
        accumulator.update(values)

    if accumulator is None or output_shape is None:
        raise ValueError(f"No relative action trajectories found for {group_key}")
    return {
        stat_name: np.asarray(values, dtype=np.float64).reshape(output_shape)
        for stat_name, values in accumulator.result().items()
    }


def _compute_relative_action_fingerprint(embodiment_tag: EmbodimentTag, action_key: str) -> str:
    """Hash the inputs and stats algorithm that change ``calculate_stats_for_key``'s output.

    Cached entries in ``relative_stats.json`` are only safe to reuse when every
    such input and the algorithm version matches what they were computed under.
    A stats file produced for one ``(delta_indices, format, state_key, ...)``
    combo would otherwise be silently reused for a different combo with the
    same ``action_key`` name, leading to wrong normalization without any error.
    """
    action_modality = MODALITY_CONFIGS[embodiment_tag.value]["action"]
    state_modality = MODALITY_CONFIGS[embodiment_tag.value]["state"]
    idx = action_modality.modality_keys.index(action_key)
    action_config = action_modality.action_configs[idx]
    payload = {
        "embodiment_tag": embodiment_tag.value,
        "action_key": action_key,
        "statistics_version": STATS_ALGORITHM_VERSION,
        "action_delta_indices": list(action_modality.delta_indices),
        "state_delta_indices": list(state_modality.delta_indices),
        "rep": action_config.rep.name,
        "type": action_config.type.name,
        "format": action_config.format.name,
        "state_key": action_config.state_key,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def generate_rel_stats(dataset_path: Path | str, embodiment_tag: EmbodimentTag) -> None:
    dataset_path = Path(dataset_path)
    action_config = MODALITY_CONFIGS[embodiment_tag.value]["action"]
    if action_config.action_configs is None:
        return
    action_keys = [
        key
        for key, action_config in zip(action_config.modality_keys, action_config.action_configs)
        if action_config.rep == ActionRepresentation.RELATIVE
    ]
    stats_path = Path(dataset_path) / LE_ROBOT_REL_STATS_FILENAME
    stats = _load_stats_cache(stats_path)
    fingerprints = stats.setdefault(STATS_FINGERPRINTS_KEY, {})
    for action_key in sorted(action_keys):
        expected_fp = _compute_relative_action_fingerprint(embodiment_tag, action_key)
        if action_key in stats and fingerprints.get(action_key) == expected_fp:
            continue
        print(f"Generating relative stats for {dataset_path} {embodiment_tag} {action_key}")
        stats[action_key] = calculate_stats_for_key(dataset_path, embodiment_tag, action_key)
        fingerprints[action_key] = expected_fp
    _dump_stats_cache_atomic(stats_path, to_json_serializable(dict(stats)))


def main(
    dataset_path: Path | str,
    embodiment_tag: EmbodimentTag,
    modality_config_path: str | None = None,
):
    """Generate dataset statistics.

    Args:
        dataset_path: Path to the dataset.
        embodiment_tag: Embodiment tag for modality configurations.
        modality_config_path: Optional path to a .py modality config file. Required for custom
            embodiment tags not in the built-in MODALITY_CONFIGS registry.
    """
    if modality_config_path is not None:
        import importlib
        import sys

        config_path = Path(modality_config_path)
        if config_path.exists() and config_path.suffix == ".py":
            sys.path.append(str(config_path.parent))
            importlib.import_module(config_path.stem)
            print(f"Loaded modality config: {config_path}")
        else:
            raise FileNotFoundError(
                f"Modality config path does not exist or is not a .py file: {modality_config_path}"
            )
    # Custom tags (e.g. NEW_EMBODIMENT) are only in MODALITY_CONFIGS once a
    # --modality-config-path registers them; fail here instead of a bare KeyError
    # deep in generate_rel_stats (and before generate_stats writes a partial set).
    if embodiment_tag.value not in MODALITY_CONFIGS:
        raise ValueError(
            f"No built-in modality config for embodiment tag '{embodiment_tag.name}' "
            f"(value='{embodiment_tag.value}'). Available tags: {sorted(MODALITY_CONFIGS.keys())}. "
            f"Pass --modality-config-path <your_config.py> (e.g. examples/SO100/so100_config.py) "
            f"for custom embodiments."
        )
    generate_stats(dataset_path)
    generate_rel_stats(dataset_path, embodiment_tag)


if __name__ == "__main__":
    import tyro

    tyro.cli(main)
