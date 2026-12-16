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
LeRobot Dataset Loader

A simplified, clean implementation for loading LeRobot datasets with video support.
Both the LeRobot v2.x layout (one parquet and one video per episode) and the LeRobot v3.0
layout (many episodes per file, see ``lerobot_v3.py``) are read in place.
This module provides the core functionality for loading episodes from LeRobot format datasets,
handling metadata parsing, video decoding, and data preprocessing for VLA training.

The LeRobotEpisodeLoader serves as the foundation for higher-level dataset classes,
providing episode-level data access with support for multi-modal data including:
- Video frames from multiple camera views
- Proprioceptive state information
- Action sequences
- Language instructions/annotations

Returns messages with VLAStepData as defined in types.py.
"""

from collections import defaultdict
from collections.abc import Callable
import json
import logging
from pathlib import Path
import random
from typing import Any

import numpy as np
import pandas as pd

from gr00t.data.dataset import lerobot_v3
from gr00t.data.types import ModalityConfig
from gr00t.utils.initial_actions import INITIAL_ACTIONS_FILENAME, load_initial_actions
from gr00t.utils.video_utils import get_frames_by_indices


# LeRobot standard metadata filenames
LEROBOT_META_DIR_NAME = "meta"
LEROBOT_INFO_FILENAME = "info.json"
LEROBOT_EPISODES_FILENAME = "episodes.jsonl"
LEROBOT_TASKS_FILENAME = "tasks.jsonl"
LEROBOT_MODALITY_FILENAME = "modality.json"
LEROBOT_STATS_FILE_NAME = "stats.json"
LEROBOT_RELATIVE_STATS_FILE_NAME = "relative_stats.json"

ALLOWED_MODALITIES = ["video", "state", "action", "language", "mask"]
DEFAULT_COLUMN_NAMES = {
    "state": "observation.state",
    "action": "action",
}

LANG_KEYS = ["task", "sub_task"]


def _rec_defaultdict() -> defaultdict:
    """Factory that creates an infinitely nestable defaultdict."""
    return defaultdict(_rec_defaultdict)


def _to_plain_dict(tree):
    """Recursively turn a (nested) defaultdict into a regular dict."""
    if isinstance(tree, defaultdict):
        return {k: _to_plain_dict(v) for k, v in tree.items()}
    return tree


class LeRobotEpisodeLoader:
    """
    Episode-level data loader for LeRobot format datasets.

    This class handles the loading and preprocessing of individual episodes from LeRobot datasets.
    It manages metadata parsing, video decoding, and data extraction across multiple modalities
    (video, state, action, language) while maintaining compatibility with the VLA training pipeline.

    Key responsibilities:
    - Parse LeRobot metadata files (info.json, episodes.jsonl, etc.; v3.0: meta/episodes/
      and tasks.parquet)
    - Load and decode video data using configurable backends
    - Extract and process multi-modal data according to modality configurations
    - Provide dataset statistics for normalization
    - Handle initial action loading for policy initialization

    Args:
        dataset_path: Path to dataset root directory containing meta/ and data files
        modality_configs: Dictionary mapping modality names to ModalityConfig objects
                         that specify temporal sampling and data keys to load
        decoder_kwargs: Additional arguments for the video decoder

    Example:
        >>> loader = LeRobotEpisodeLoader(
        ...     dataset_path="/path/to/lerobot_dataset",
        ...     modality_configs={
        ...         "video": ModalityConfig(delta_indices=[0], modality_keys=["front_cam"]),
        ...         "state": ModalityConfig(delta_indices=[0], modality_keys=["joint_positions"]),
        ...         "action": ModalityConfig(
        ...             delta_indices=list(range(16)), modality_keys=["joint_velocities"]
        ...         ),
        ...     },
        ... )
        >>> episode_data = loader[0]  # Load first episode as DataFrame
    """

    def __init__(
        self,
        dataset_path: str | Path,
        modality_configs: dict[str, ModalityConfig],
        decoder_kwargs: dict[str, Any] | None = None,
    ) -> None:
        """
        Initialize LeRobot episode loader with dataset path and modality configurations.

        The initialization process involves:
        1. Loading all metadata files from the dataset
        2. Parsing and validating modality configurations
        3. Computing effective episode lengths based on action horizon
        """
        self.dataset_path = Path(dataset_path)
        self.decoder_kwargs = decoder_kwargs

        if not self.dataset_path.is_dir():
            raise FileNotFoundError(f"Dataset path does not exist: {self.dataset_path}")

        # Load metadata files and parse dataset structure
        self._load_metadata()

        # Set up modality configs after metadata is loaded
        self.modality_configs = self._parse_and_validate_modality_configs(modality_configs)

        # Compute effective episode lengths accounting for action horizon
        self.episode_lengths = self.get_episode_lengths()

    def _load_metadata(self) -> None:
        """
        Load all metadata files including dataset statistics.

        Parses the standard LeRobot metadata structure:
        - info.json: Dataset configuration and file patterns
        - episodes.jsonl: Per-episode metadata (length, timestamps, etc.)
          (v3.0: meta/episodes/chunk-*/file-*.parquet, which also locates each episode)
        - tasks.jsonl: Task descriptions and mappings (v3.0: tasks.parquet)
        - modality.json: Modality structure and data layout
        - stats.json: Dataset statistics for normalization
        """
        meta_dir = self.dataset_path / LEROBOT_META_DIR_NAME

        # Load dataset configuration
        info_path = meta_dir / LEROBOT_INFO_FILENAME
        with open(info_path, "r") as f:
            self.info_meta = json.load(f)
        self.is_lerobot_v3 = lerobot_v3.is_lerobot_v3(self.info_meta)

        if self.is_lerobot_v3:
            self.episodes_metadata = lerobot_v3.load_episodes(meta_dir)
            self.tasks_map = lerobot_v3.load_tasks(meta_dir)
        else:
            # Load episode metadata (one episode per line)
            episodes_path = meta_dir / LEROBOT_EPISODES_FILENAME
            with open(episodes_path, "r") as f:
                self.episodes_metadata = [json.loads(line) for line in f]

            # Load task descriptions and create mapping
            tasks_path = meta_dir / LEROBOT_TASKS_FILENAME
            with open(tasks_path, "r") as f:
                tasks_data = [json.loads(line) for line in f]
                self.tasks_map = {task["task_index"]: task["task"] for task in tasks_data}

        # Load modality structure information
        modality_path = meta_dir / LEROBOT_MODALITY_FILENAME
        with open(modality_path, "r") as f:
            self.modality_meta = json.load(f)

        # Load dataset statistics for normalization
        stats_path = meta_dir / LEROBOT_STATS_FILE_NAME
        assert stats_path.exists(), (
            f"{stats_path} does not exist for {self.dataset_path}, please use gr00t/data/stats.py to generate it"
        )
        with open(stats_path, "r") as f:
            self.stats = json.load(f)

        relative_stats_path = meta_dir / LEROBOT_RELATIVE_STATS_FILE_NAME
        if relative_stats_path.exists():
            with open(relative_stats_path, "r") as f:
                relative_stats = json.load(f)
            # Drop the cache-invalidation sidecar written by gr00t.data.stats
            # (mirrors STATS_FINGERPRINTS_KEY there). Consumers index by
            # feature name and would otherwise treat it as a stats group.
            relative_stats.pop("__fingerprints__", None)
            self.stats["relative_action"] = relative_stats

        # Extract key configuration parameters
        self.feature_config = self.info_meta.get("features", {})
        self.data_path_pattern = self.info_meta["data_path"]
        self.video_path_pattern = self.info_meta.get("video_path")
        self.mask_path_pattern = self.info_meta.get("mask_path")
        self.chunk_size = self.info_meta["chunks_size"]
        self.fps = self.info_meta.get("fps", 30)

    def get_episode_lengths(self):
        """
        Compute original episode lengths.

        Returns:
            List of original episode lengths
        """
        episode_lengths = []
        for ep_meta in self.episodes_metadata:
            episode_lengths.append(int(ep_meta["length"]))
        return episode_lengths

    def get_episode_length(self, idx: int) -> int:
        """Get the length of a specific episode."""
        return self.episode_lengths[idx]

    def _parse_and_validate_modality_configs(
        self,
        modality_configs: dict[str, ModalityConfig],
    ) -> dict[str, ModalityConfig]:
        """
        Parse and validate modality configurations, filling in defaults where needed.

        For missing modality configs, creates default configurations:
        - video: All available camera views with single timestep
        - state: All available state keys with single timestep
        - action: All available action keys with 16-step horizon
        - language: Must be explicitly configured if needed

        Args:
            modality_configs: User-provided modality configurations

        Returns:
            Complete and validated modality configurations

        Raises:
            ValueError: If invalid modalities are specified
            AssertionError: If language modality configuration is invalid
        """
        # Filter out any modalities not handled by the dataset loader.
        unknown_modalities = [m for m in modality_configs if m not in ALLOWED_MODALITIES]
        if unknown_modalities:
            logging.debug(
                f"Skipping modalities not supported by dataset loader: {unknown_modalities}"
            )
            modality_configs = {
                k: v for k, v in modality_configs.items() if k in ALLOWED_MODALITIES
            }
        for modality in modality_configs:
            if modality == "language":
                # Language modality has special constraints.
                # Some embodiments (e.g. OXE_DROID) define multiple language keys for
                # training-time augmentation. At inference we only use the first key.
                assert len(modality_configs[modality].modality_keys) >= 1, (
                    "Language modality must have at least one key"
                )
                if len(modality_configs[modality].modality_keys) > 1:
                    logging.warning(
                        f"Language modality has {len(modality_configs[modality].modality_keys)} keys, "
                        f"only the first key will be used: {modality_configs[modality].modality_keys[0]}"
                    )
                    modality_configs[modality] = ModalityConfig(
                        delta_indices=modality_configs[modality].delta_indices,
                        modality_keys=[modality_configs[modality].modality_keys[0]],
                        sin_cos_embedding_keys=modality_configs[modality].sin_cos_embedding_keys,
                        mean_std_embedding_keys=modality_configs[modality].mean_std_embedding_keys,
                        action_configs=modality_configs[modality].action_configs[:1]
                        if modality_configs[modality].action_configs is not None
                        else None,
                    )
                assert modality_configs[modality].delta_indices == [0], (
                    "Only single timestep is supported for language modality"
                )

        # Build mapping from config video keys to dataset modality_meta video keys.
        # This handles the case where the model's pretrained config uses different
        # video key names than the dataset's modality.json (e.g., N1.6 vs N1.7 naming).
        self._video_key_mapping: dict[str, str] = {}
        if "video" in modality_configs and "video" in self.modality_meta:
            config_keys = modality_configs["video"].modality_keys
            meta_keys = list(self.modality_meta["video"].keys())
            needs_mapping = any(k not in self.modality_meta["video"] for k in config_keys)
            if needs_mapping:
                assert len(config_keys) == len(meta_keys), (
                    f"Cannot auto-map video keys: config has {len(config_keys)} keys "
                    f"{config_keys} but dataset modality meta has {len(meta_keys)} keys "
                    f"{meta_keys}. Counts must match for positional mapping."
                )
                for config_key, meta_key in zip(config_keys, meta_keys):
                    self._video_key_mapping[config_key] = meta_key
                logging.warning(
                    f"Video key mismatch between model config and dataset. "
                    f"Auto-mapping by position: {self._video_key_mapping}"
                )

        return modality_configs

    def __len__(self) -> int:
        """Return number of episodes in dataset."""
        return len(self.episodes_metadata)

    def _extract_joint_groups(
        self,
        df: pd.DataFrame,
        joint_groups: list[str],
        modality_type: str = "state",
    ) -> pd.DataFrame:
        """
        Extract specific joint groups from data arrays based on modality metadata.

        Uses the modality metadata to slice the appropriate indices from the raw data arrays,
        allowing for flexible joint group extraction (e.g., arm joints, gripper state).

        Args:
            df: DataFrame containing the raw episode data
            joint_groups: List of joint group names to extract (e.g., ["arm", "gripper"])
            modality_type: Type of modality ("state" or "action")

        Returns:
            DataFrame with columns for each requested joint group containing sliced arrays
        """
        modality_info = self.modality_meta.get(modality_type, {})
        joint_data = pd.DataFrame()

        for group_name in joint_groups:
            if group_name in modality_info:
                group_info = modality_info[group_name]
                start_idx = group_info["start"]
                end_idx = group_info["end"]
                original_key = group_info.get("original_key", DEFAULT_COLUMN_NAMES[modality_type])
                # Slice the array data for this joint group
                if isinstance(df[original_key].iloc[0], np.ndarray):
                    joint_data[group_name] = df[original_key].map(lambda x: x[start_idx:end_idx])
                else:
                    joint_data[group_name] = df[original_key]  # for strings and scalars
            else:
                print(
                    f"Warning: Joint group '{group_name}' not found in {modality_type} modality. Available groups: {list(modality_info.keys())}"
                )

        return joint_data

    def _read_episode_parquet(self, episode_meta: dict) -> pd.DataFrame:
        """Read the raw parquet rows of one episode."""
        if self.is_lerobot_v3:
            parquet_path = self.dataset_path / lerobot_v3.data_file(
                self.data_path_pattern, episode_meta
            )
            return lerobot_v3.read_episode_rows(parquet_path, episode_meta)

        episode_index = episode_meta["episode_index"]
        chunk_idx = episode_index // self.chunk_size
        parquet_filename = self.data_path_pattern.format(
            episode_chunk=chunk_idx, episode_index=episode_index
        )
        return pd.read_parquet(self.dataset_path / parquet_filename)

    def _load_parquet_data(self, episode_meta: dict) -> pd.DataFrame:
        """
        Load and process parquet data for a specific episode.

        Handles the complete data loading pipeline:
        1. Load the episode's raw parquet rows (v2.x: its own file; v3.0: its slice of a
           shared file)
        2. Process language annotations (convert task indices to strings)
        3. Extract state and action joint groups

        Args:
            episode_meta: Metadata of the episode to load (one entry of episodes_metadata)

        Returns:
            Processed DataFrame with all modality data
        """
        original_df = self._read_episode_parquet(episode_meta)
        loaded_df = pd.DataFrame()

        # Process language annotations (convert task indices to task strings)
        if "language" in self.modality_configs:
            for key in self.modality_configs["language"].modality_keys:
                # these keys will be loaded separately from episodes.jsonl
                if key in LANG_KEYS:
                    continue
                assert key.startswith("annotation.")
                subkey = key.replace("annotation.", "")
                assert subkey in self.modality_meta["annotation"], (
                    f"Key {subkey} not found in language modality"
                )
                original_key = self.modality_meta["annotation"][subkey].get("original_key", key)
                loaded_df[f"language.{key}"] = original_df[original_key].apply(
                    lambda x: self.tasks_map[x]
                )

        # Extract joint groups for state and action modalities
        for modality_type in ["state", "action"]:
            if modality_type not in self.modality_configs:
                continue
            joint_groups_df = self._extract_joint_groups(
                original_df,
                self.modality_configs[modality_type].modality_keys,
                modality_type,
            )
            for joint_group in joint_groups_df.columns:
                loaded_df[f"{modality_type}.{joint_group}"] = joint_groups_df[joint_group]

        return loaded_df

    def _video_file_and_first_frame(
        self, episode_meta: dict, original_key: str
    ) -> tuple[Path, int]:
        """Return the video holding an episode's frames for one camera, and its first frame.

        v2.x keeps one video per episode, so the episode starts at frame 0. v3.0 videos hold
        several episodes back to back, so the episode starts at its offset in the file.
        """
        if self.is_lerobot_v3:
            video_filename, first_frame = lerobot_v3.video_file_and_first_frame(
                self.video_path_pattern, episode_meta, original_key, self.fps
            )
            return self.dataset_path / video_filename, first_frame

        episode_index = episode_meta["episode_index"]
        video_filename = self.video_path_pattern.format(
            episode_chunk=episode_index // self.chunk_size,
            video_key=original_key,
            episode_index=episode_index,
        )
        return self.dataset_path / video_filename, 0

    def _load_video_data(self, episode_meta: dict, indices: np.ndarray) -> dict[str, np.ndarray]:
        """
        Load video data for all configured camera views at specified indices.

        Uses the configured video backend to decode video frames at the exact indices
        needed for the episode, supporting multiple camera views simultaneously.

        Args:
            episode_meta: Metadata of the episode to load videos for
            indices: Array of episode-relative indices to extract frames at

        Returns:
            Dictionary mapping camera view names to arrays of decoded frames
        """
        video_data = {}

        if not self.video_path_pattern or "video" not in self.modality_configs:
            return video_data

        image_keys = self.modality_configs["video"].modality_keys

        for image_key in image_keys:
            # Resolve the original key used in video file naming.
            # Use the video key mapping if the config key differs from the dataset meta key.
            meta_key = self._video_key_mapping.get(image_key, image_key)
            original_key = self.modality_meta["video"][meta_key].get(
                "original_key", f"observation.images.{meta_key}"
            )
            assert original_key in self.feature_config, (
                f"Original key {original_key} not found in feature config"
            )

            video_path, first_frame = self._video_file_and_first_frame(episode_meta, original_key)

            # Decode video frames at the requested episode frames
            video_data[image_key] = get_frames_by_indices(
                str(video_path),
                np.asarray(indices) + first_frame,
                decoder_kwargs=self.decoder_kwargs or {},
            )

        return video_data

    def _load_mask_file(self, mask_path: Path, indices: np.ndarray) -> np.ndarray:
        """Load masks from npz/npy file at specified indices."""
        if not mask_path.exists():
            raise FileNotFoundError(f"Mask file does not exist: {mask_path}")
        suffix = mask_path.suffix.lower()
        if suffix not in {".npz", ".npy"}:
            raise ValueError(f"Only .npz or .npy mask files are supported: {mask_path}")

        if suffix == ".npy":
            masks = np.load(mask_path)
        else:
            npz_data = np.load(mask_path)
            if "arr_0" in npz_data:
                masks = npz_data["arr_0"]
            elif len(npz_data.files) == 1:
                masks = npz_data[npz_data.files[0]]
            else:
                raise ValueError(f"Mask npz must contain a single array or 'arr_0': {mask_path}")

        if masks.ndim == 2:
            masks = masks[None, ...]

        return masks[indices]

    def _load_mask_data(self, episode_index: int, indices: np.ndarray) -> dict[str, np.ndarray]:
        """
        Load mask data for all configured mask views at specified indices.
        """
        mask_data = {}

        if not self.mask_path_pattern or "mask" not in self.modality_configs:
            return mask_data

        chunk_idx = episode_index // self.chunk_size
        mask_keys = self.modality_configs["mask"].modality_keys

        for mask_key in mask_keys:
            mask_meta = self.modality_meta.get("mask", {}).get(mask_key, {})
            original_key = mask_meta.get("original_key", mask_key)
            mask_filename = self.mask_path_pattern.format(
                episode_chunk=chunk_idx,
                episode_index=episode_index,
                mask_key=original_key,
                video_key=original_key,
            )
            mask_path = self.dataset_path / mask_filename
            mask_data[mask_key] = self._load_mask_file(mask_path, indices)

        return mask_data

    def get_dataset_statistics(self) -> dict[str, Any]:
        """
        Extract dataset statistics for normalization from loaded metadata.

        Constructs a nested dictionary containing statistics (mean, std, min, max, q01, q99)
        for each joint group in state and action modalities. These statistics are used
        by processors for data normalization during training.

        Returns:
            Nested dictionary: {modality: {joint_group: {stat_type: values}}}
        """
        mapping = {"state": "observation.state", "action": "action"}
        dataset_statistics = _rec_defaultdict()

        for modality in mapping.keys():  # state, action
            for joint_key in self.modality_configs[modality].modality_keys:
                # Determine which statistics key to use
                if self.modality_meta[modality][joint_key].get("original_key", None) is not None:
                    stats_key = self.modality_meta[modality][joint_key]["original_key"]
                else:
                    stats_key = mapping[modality]

                # Extract the relevant slice of statistics
                start_idx, end_idx = (
                    self.modality_meta[modality][joint_key]["start"],
                    self.modality_meta[modality][joint_key]["end"],
                )
                for stat_type in self.stats[stats_key].keys():  # mean, std, min, max, q01, q99
                    dataset_statistics[modality][joint_key][stat_type] = self.stats[stats_key][
                        stat_type
                    ][start_idx:end_idx]
        stats = _to_plain_dict(dataset_statistics)
        # Directly add relative action stats
        if "relative_action" in self.stats:
            stats["relative_action"] = self.stats["relative_action"]
        return stats

    def create_language_from_meta(
        self, episode_meta: dict, nframes: int, lang_key: str
    ) -> list[str]:
        if lang_key == "task":
            meta_language = random.choice(episode_meta["tasks"])
            new_languages = [meta_language] * nframes
        elif lang_key == "sub_task":
            action_delta_indices = self.modality_configs["action"].delta_indices
            action_horizon = max(action_delta_indices) - min(action_delta_indices) + 1
            new_languages = [[] for _ in range(nframes)]
            sub_tasks = episode_meta["sub_tasks"]
            for sub_task in sub_tasks:
                start_idx, end_idx, sub_text = (
                    sub_task["start"],
                    sub_task["end"],
                    sub_task["text"],
                )
                horizon = action_horizon // 2
                for i in range(start_idx - horizon, end_idx):
                    if i < 0:
                        continue
                    new_languages[i].append(sub_text)
            new_languages = [i if len(i) > 0 else [""] for i in new_languages]
            new_languages = [random.choice(i) for i in new_languages]
        else:
            raise ValueError(f"Language key {lang_key} not supported")
        return new_languages

    def __getitem__(self, idx: int) -> pd.DataFrame:
        """
        Load complete episode data as a processed DataFrame.

        Combines parquet data loading and video decoding to create a unified DataFrame
        containing all modality data for the episode. Video frames are converted to
        PIL Images and stored in the DataFrame.

        Args:
            idx: Episode index to load

        Returns:
            DataFrame with columns for all modalities and timestamps, with video frames
            as PIL Images ready for further processing

        Raises:
            IndexError: If episode index is out of bounds
        """
        return self.load_episode(idx)

    def load_episode(
        self, idx: int, select_frames: Callable[[int], np.ndarray] | None = None
    ) -> pd.DataFrame:
        """Load an episode, decoding video only at the rows ``select_frames`` picks.

        ``select_frames(length)`` receives the number of rows actually loaded, which can be
        less than the metadata length, and returns the rows to decode. Rows it does not
        pick hold ``None`` in the video columns; every other column is identical to
        ``self[idx]``.
        """
        if idx < 0 or idx >= len(self):
            raise IndexError(f"Episode index {idx} out of bounds")

        episode_meta = self.episodes_metadata[idx]
        episode_id = episode_meta["episode_index"]
        nominal_length = episode_meta["length"]

        # Load and parse the parquet data
        df = self._load_parquet_data(episode_meta)

        if "language" in self.modality_configs:
            lang_key = self.modality_configs["language"].modality_keys[0]
            if lang_key in LANG_KEYS:
                new_languages = self.create_language_from_meta(episode_meta, len(df), lang_key)
                df["language." + lang_key] = new_languages

        # Use actual dataframe length (might be less than nominal)
        actual_length = min(len(df), nominal_length)
        df = df.iloc[:actual_length]

        # Load synchronized video data
        frame_indices = None
        if select_frames is None:
            video_data = self._load_video_data(episode_meta, np.arange(actual_length))
        else:
            frame_indices = np.unique(np.asarray(select_frames(actual_length), dtype=np.int64))
            if len(frame_indices) and (frame_indices[0] < 0 or frame_indices[-1] >= actual_length):
                raise IndexError(
                    f"frame_indices out of range [0, {actual_length}) for episode {episode_id}"
                )
            video_data = self._load_video_data(episode_meta, frame_indices)

        # Add video frames to dataframe as PIL Images
        for key in video_data.keys():
            if frame_indices is None:
                assert len(video_data[key]) == len(df), (
                    f"Video data for {key} has length {len(video_data[key])} but dataframe has length {len(df)}"
                )
                df[f"video.{key}"] = [frame for frame in video_data[key]]
            else:
                column = [None] * len(df)
                for row, frame in zip(frame_indices, video_data[key]):
                    column[row] = frame
                df[f"video.{key}"] = column

        # Load synchronized mask data
        mask_data = self._load_mask_data(episode_id, np.arange(actual_length))
        for key in mask_data.keys():
            assert len(mask_data[key]) == len(df), (
                f"Mask data for {key} has length {len(mask_data[key])} but dataframe has length {len(df)}"
            )
            df[f"mask.{key}"] = [mask for mask in mask_data[key]]

        return df

    def get_initial_actions(self):
        """
        Load initial actions for policy initialization if available.

        Returns:
            List containing initial action dictionaries, or empty list if not available
        """
        meta_dirpath = self.dataset_path / LEROBOT_META_DIR_NAME
        initial_actions_path = meta_dirpath / INITIAL_ACTIONS_FILENAME
        if initial_actions_path.exists():
            initial_actions = load_initial_actions(initial_actions_path)
            return initial_actions  # a single-element list of dict[str, dict[str, np.ndarray]]
        else:
            return []
