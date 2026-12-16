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

"""Read LeRobot v3.0 datasets in place.

LeRobot v3.0 stores many episodes per file: ``data/chunk-XXX/file-YYY.parquet`` holds the
rows of several episodes, ``videos/<key>/chunk-XXX/file-YYY.mp4`` holds their frames back to
back, and ``meta/episodes/chunk-XXX/file-YYY.parquet`` says where each episode lives (data
file, video file per camera, and the episode's start time inside that video). Tasks move
from ``tasks.jsonl`` to ``meta/tasks.parquet``.

These helpers turn that layout into what :class:`LeRobotEpisodeLoader` needs per episode, so
v3.0 datasets load without converting them to v2.1 first.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


LEROBOT_V3_EPISODES_DIR_NAME = "episodes"
LEROBOT_V3_TASKS_FILENAME = "tasks.parquet"

# Columns of ``meta/episodes`` the loader never reads. Per-episode statistics alone are
# several columns per feature, so skipping them keeps the metadata of large datasets small.
_SKIPPED_EPISODE_COLUMN_PREFIXES = ("stats/", "meta/episodes/")

# How far an episode's start time may sit from a frame boundary, as a fraction of one frame.
_FRAME_ALIGNMENT_TOLERANCE = 0.01


def is_lerobot_v3(info: dict[str, Any]) -> bool:
    """Return True if ``info.json`` describes a LeRobot v3.x dataset."""
    return str(info.get("codebase_version", "")).startswith("v3")


def load_episodes(meta_dir: Path) -> list[dict[str, Any]]:
    """Load the per-episode rows of ``meta/episodes``, sorted by episode index."""
    episodes_dir = meta_dir / LEROBOT_V3_EPISODES_DIR_NAME
    paths = sorted(episodes_dir.glob("chunk-*/file-*.parquet"))
    if not paths:
        raise FileNotFoundError(f"No LeRobot v3 episode metadata found in {episodes_dir}")

    records: list[dict[str, Any]] = []
    for path in paths:
        columns = [
            name
            for name in pq.read_schema(path).names
            if not name.startswith(_SKIPPED_EPISODE_COLUMN_PREFIXES)
        ]
        records.extend(pq.read_table(path, columns=columns).to_pylist())
    for record in records:
        if "length" not in record:
            record["length"] = int(record["dataset_to_index"]) - int(record["dataset_from_index"])
    records.sort(key=lambda record: int(record["episode_index"]))
    return records


def load_tasks(meta_dir: Path) -> dict[int, str]:
    """Load ``meta/tasks.parquet`` as a ``task_index -> task`` mapping.

    LeRobot writes the task strings as the DataFrame index; a plain ``task`` column is
    accepted too.
    """
    tasks_df = pd.read_parquet(meta_dir / LEROBOT_V3_TASKS_FILENAME)
    tasks = tasks_df["task"] if "task" in tasks_df.columns else tasks_df.index
    return {int(task_index): str(task) for task_index, task in zip(tasks_df["task_index"], tasks)}


def data_file(data_path_pattern: str, episode: dict[str, Any]) -> str:
    """Return the data parquet that holds ``episode``, relative to the dataset root."""
    return data_path_pattern.format(
        chunk_index=int(episode["data/chunk_index"]),
        file_index=int(episode["data/file_index"]),
    )


def read_episode_rows(parquet_path: Path, episode: dict[str, Any]) -> pd.DataFrame:
    """Read the rows of one episode from a data parquet shared by several episodes.

    The filter is pushed down to the parquet reader, so row groups of other episodes are
    skipped where the file's statistics allow it.
    """
    episode_index = int(episode["episode_index"])
    df = pq.read_table(parquet_path, filters=[("episode_index", "=", episode_index)]).to_pandas()
    if "frame_index" in df.columns:
        df = df.sort_values("frame_index", kind="stable")
    df = df.reset_index(drop=True)
    if df.empty:
        raise ValueError(f"Episode {episode_index} has no rows in {parquet_path}")
    return df


def video_file_and_first_frame(
    video_path_pattern: str, episode: dict[str, Any], video_key: str, fps: float
) -> tuple[str, int]:
    """Return the video that holds ``episode`` for ``video_key`` and the episode's first frame.

    The first frame is the episode's ``from_timestamp`` inside the shared video, in frames.
    A start time between two frames means the metadata and the video disagree, so it is an
    error rather than a silent shift of every frame of the episode.
    """
    prefix = f"videos/{video_key}"
    try:
        chunk_index = int(episode[f"{prefix}/chunk_index"])
        file_index = int(episode[f"{prefix}/file_index"])
        from_timestamp = float(episode[f"{prefix}/from_timestamp"])
    except KeyError as e:
        raise KeyError(
            f"Episode {episode.get('episode_index')} has no video location for '{video_key}' "
            f"in meta/episodes (missing {e})"
        ) from None

    path = video_path_pattern.format(
        video_key=video_key, chunk_index=chunk_index, file_index=file_index
    )
    first_frame = from_timestamp * fps
    rounded = int(np.round(first_frame))
    if abs(first_frame - rounded) > _FRAME_ALIGNMENT_TOLERANCE:
        raise ValueError(
            f"Episode {episode.get('episode_index')} starts at {from_timestamp}s in {path}, "
            f"which is not on a frame boundary at {fps} fps"
        )
    return path, rounded
