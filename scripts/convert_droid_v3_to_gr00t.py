#!/usr/bin/env python3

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

"""Convert a local LeRobot v3 DROID dataset to the GR00T LeRobot v2 layout."""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import subprocess
from typing import Any

from gr00t.data.state_action.droid_frame import compute_eef_9d
import jsonlines
import numpy as np
import pandas as pd
import pyarrow.parquet as pq


logger = logging.getLogger("convert_droid_v3_to_gr00t")

REQUIRED_VIDEO_KEYS = (
    "observation.images.exterior_1_left",
    "observation.images.wrist_left",
)
CHUNK_SIZE = 1000
DATA_PATH = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
VIDEO_PATH = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
MODALITY = {
    "state": {
        "eef_9d": {"start": 0, "end": 9},
        "gripper_position": {"start": 9, "end": 10},
        "joint_position": {"start": 10, "end": 17},
    },
    "action": {
        "eef_9d": {"start": 0, "end": 9},
        "gripper_position": {"start": 9, "end": 10},
        "joint_position": {"start": 10, "end": 17},
    },
    "video": {
        "exterior_1_left": {
            "original_key": "observation.images.exterior_1_left",
        },
        "wrist_left": {"original_key": "observation.images.wrist_left"},
    },
    "annotation": {
        "language.language_instruction": {"original_key": "task_index"},
    },
}


def _read_episode_records(input_dir: Path) -> list[dict[str, Any]]:
    episode_files = sorted((input_dir / "meta" / "episodes").glob("chunk-*/file-*.parquet"))
    if not episode_files:
        raise FileNotFoundError(f"No v3 episode metadata files found under {input_dir / 'meta'}")

    records: list[dict[str, Any]] = []
    for path in episode_files:
        records.extend(pq.read_table(path).to_pylist())
    records.sort(key=lambda record: int(record["episode_index"]))

    episode_indices = [int(record["episode_index"]) for record in records]
    if len(set(episode_indices)) != len(episode_indices):
        raise ValueError("Source episode metadata contains duplicate episode_index values")
    return records


def _read_tasks(input_dir: Path) -> dict[int, str]:
    path = input_dir / "meta" / "tasks.parquet"
    if not path.is_file():
        raise FileNotFoundError(f"Missing DROID task metadata: {path}")

    tasks_df = pq.read_table(path).to_pandas().reset_index()
    if "task_index" not in tasks_df.columns:
        raise ValueError(f"{path} does not contain a task_index column")
    text_columns = [column for column in tasks_df.columns if column != "task_index"]
    if not text_columns:
        raise ValueError(f"Could not find task text in {path}")
    task_text_column = text_columns[0]
    return {int(row["task_index"]): str(row[task_text_column]) for _, row in tasks_df.iterrows()}


def _vector_column(
    frame: pd.DataFrame,
    column: str,
    expected_width: int,
) -> np.ndarray:
    if column not in frame.columns:
        raise ValueError(f"Missing required DROID data column: {column}")

    vectors = []
    for row_index, value in enumerate(frame[column]):
        if value is None:
            raise ValueError(f"Null value in {column} at episode frame {row_index}")
        vector = np.asarray(value, dtype=np.float32).reshape(-1)
        if vector.size != expected_width:
            raise ValueError(
                f"Expected {column} to have {expected_width} values per frame; "
                f"frame {row_index} has {vector.size}"
            )
        vectors.append(vector)
    if not vectors:
        return np.empty((0, expected_width), dtype=np.float32)
    return np.stack(vectors)


def _transform_episode(
    frame: pd.DataFrame,
    output_episode_index: int,
) -> tuple[pd.DataFrame, set[int]]:
    """Build the 17D GR00T state/action vectors and return used task IDs."""
    state_eef = compute_eef_9d(_vector_column(frame, "observation.state.cartesian_position", 6))
    state_gripper = _vector_column(frame, "observation.state.gripper_position", 1)
    state_joints = _vector_column(frame, "observation.state.joint_position", 7)
    action_eef = compute_eef_9d(_vector_column(frame, "action.cartesian_position", 6))
    action_gripper = _vector_column(frame, "action.gripper_position", 1)
    action_joints = _vector_column(frame, "action.joint_position", 7)

    transformed = frame.copy()
    transformed["observation.state.eef_9d"] = list(state_eef)
    transformed["action.eef_9d"] = list(action_eef)
    transformed["observation.state"] = list(
        np.concatenate((state_eef, state_gripper, state_joints), axis=-1)
    )
    transformed["action"] = list(
        np.concatenate((action_eef, action_gripper, action_joints), axis=-1)
    )

    if "task_index" not in transformed.columns:
        raise ValueError("DROID data parquet is missing the task_index column")
    if transformed["task_index"].isna().any():
        raise ValueError("DROID data contains null task_index values")

    transformed["episode_index"] = output_episode_index
    transformed["index"] = np.arange(len(transformed), dtype=np.int64)
    task_indices = {int(task_index) for task_index in transformed["task_index"].unique()}
    return transformed, task_indices


def _source_data_path(
    input_dir: Path,
    data_path_pattern: str,
    chunk_index: int,
    file_index: int,
) -> Path:
    return input_dir / data_path_pattern.format(
        chunk_index=chunk_index,
        file_index=file_index,
    )


def _write_episode_data(
    input_dir: Path,
    output_dir: Path,
    data_path_pattern: str,
    records_by_file: dict[tuple[int, int], list[dict[str, Any]]],
    output_indices: dict[int, int],
    task_text: dict[int, str],
    resume: bool,
) -> tuple[list[dict[str, Any]], set[int]]:
    output_records: list[dict[str, Any]] = []
    used_tasks: set[int] = set()

    for (chunk_index, file_index), records in sorted(records_by_file.items()):
        source_path = _source_data_path(input_dir, data_path_pattern, chunk_index, file_index)
        if not source_path.is_file():
            raise FileNotFoundError(f"Missing DROID data parquet: {source_path}")
        table = pq.read_table(source_path)
        records.sort(key=lambda record: int(record["dataset_from_index"]))
        file_offset = int(records[0]["dataset_from_index"])

        for record in records:
            source_episode_index = int(record["episode_index"])
            output_episode_index = output_indices[source_episode_index]
            start = int(record["dataset_from_index"]) - file_offset
            stop = int(record["dataset_to_index"]) - file_offset
            length = stop - start
            if start < 0 or length <= 0 or stop > table.num_rows:
                raise ValueError(
                    f"Invalid row range for source episode {source_episode_index} "
                    f"in {source_path}: [{start}, {stop}) of {table.num_rows}"
                )
            expected_length = int(record.get("length", length))
            if length != expected_length:
                raise ValueError(
                    f"Episode {source_episode_index} metadata says length "
                    f"{expected_length}, but its data range has {length} rows"
                )

            destination = output_dir / DATA_PATH.format(
                episode_chunk=output_episode_index // CHUNK_SIZE,
                episode_index=output_episode_index,
            )
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists():
                if not resume:
                    raise FileExistsError(
                        f"Output file already exists (use --resume to continue): {destination}"
                    )
                if pq.read_metadata(destination).num_rows != length:
                    raise ValueError(f"Existing output parquet has wrong row count: {destination}")
                task_column = pq.read_table(destination, columns=["task_index"]).column(0)
                used_tasks.update(int(value) for value in task_column.unique().to_pylist())
            else:
                episode_df = table.slice(start, length).to_pandas()
                episode_df, episode_task_indices = _transform_episode(
                    episode_df,
                    output_episode_index,
                )
                unknown_tasks = episode_task_indices - task_text.keys()
                if unknown_tasks:
                    raise ValueError(
                        f"Episode {source_episode_index} references unknown task IDs: "
                        f"{sorted(unknown_tasks)}"
                    )
                used_tasks.update(episode_task_indices)
                temporary = destination.with_name(f".{destination.stem}.tmp.parquet")
                episode_df.to_parquet(temporary, index=False)
                os.replace(temporary, destination)

            output_records.append(
                {
                    "episode_index": output_episode_index,
                    "tasks": record.get("tasks", []),
                    "length": length,
                }
            )

    output_records.sort(key=lambda record: record["episode_index"])
    return output_records, used_tasks


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with jsonlines.open(path, mode="w") as writer:
        writer.write_all(rows)


def _write_metadata(
    output_dir: Path,
    source_info: dict[str, Any],
    episode_records: list[dict[str, Any]],
    used_task_indices: set[int],
    task_text: dict[int, str],
) -> None:
    meta_dir = output_dir / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    total_frames = sum(int(record["length"]) for record in episode_records)

    _write_jsonl(meta_dir / "episodes.jsonl", episode_records)
    _write_jsonl(
        meta_dir / "tasks.jsonl",
        [
            {"task_index": task_index, "task": task_text[task_index]}
            for task_index in sorted(used_task_indices)
        ],
    )
    (meta_dir / "modality.json").write_text(
        json.dumps(MODALITY, indent=2) + "\n",
        encoding="utf-8",
    )

    info = {
        "codebase_version": "v2.1",
        "robot_type": "droid",
        "total_episodes": len(episode_records),
        "total_frames": total_frames,
        "total_tasks": len(used_task_indices),
        "total_videos": len(episode_records) * len(REQUIRED_VIDEO_KEYS),
        "total_chunks": math.ceil(len(episode_records) / CHUNK_SIZE),
        "chunks_size": CHUNK_SIZE,
        "fps": source_info.get("fps", 15),
        "splits": {"train": f"0:{len(episode_records)}"},
        "data_path": DATA_PATH,
        "video_path": VIDEO_PATH,
        "features": {
            "observation.images.exterior_1_left": {
                "dtype": "video",
                "shape": [180, 320, 3],
            },
            "observation.images.wrist_left": {
                "dtype": "video",
                "shape": [180, 320, 3],
            },
            "observation.state": {"dtype": "float32", "shape": [17]},
            "action": {"dtype": "float32", "shape": [17]},
            "task_index": {"dtype": "int64", "shape": [1]},
        },
    }
    (meta_dir / "info.json").write_text(
        json.dumps(info, indent=2) + "\n",
        encoding="utf-8",
    )


def _extract_video_segment(
    source: Path,
    destination: Path,
    start: float,
    end: float,
    resume: bool,
) -> None:
    if destination.exists():
        if resume and destination.stat().st_size > 0:
            return
        raise FileExistsError(
            f"Output video already exists (use --resume to continue): {destination}"
        )
    if not source.is_file():
        raise FileNotFoundError(f"Missing source video: {source}")
    if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end):
        raise ValueError(f"Invalid video timestamps for {source}: [{start}, {end})")

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.stem}.tmp{destination.suffix}")
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{start:.6f}",
        "-i",
        str(source),
        "-t",
        f"{end - start:.6f}",
        "-c",
        "copy",
        "-avoid_negative_ts",
        "1",
        "-y",
        str(temporary),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        temporary.unlink(missing_ok=True)
        command[command.index("-c") + 1] = "libx264"
        command[command.index("-c") + 2 : command.index("-c") + 2] = [
            "-crf",
            "23",
            "-preset",
            "fast",
        ]
        result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(
            f"ffmpeg failed to extract {source} [{start}, {end}): {result.stderr.strip()}"
        )
    os.replace(temporary, destination)


def _convert_videos(
    input_dir: Path,
    output_dir: Path,
    source_video_path: str,
    records: list[dict[str, Any]],
    output_indices: dict[int, int],
    video_workers: int,
    resume: bool,
) -> None:
    groups: dict[tuple[str, int, int], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        for video_key in REQUIRED_VIDEO_KEYS:
            chunk_field = f"videos/{video_key}/chunk_index"
            file_field = f"videos/{video_key}/file_index"
            if chunk_field not in record or file_field not in record:
                raise ValueError(f"Episode metadata is missing video indexes for {video_key}")
            groups[(video_key, int(record[chunk_field]), int(record[file_field]))].append(record)

    total = sum(len(group) for group in groups.values())
    completed = 0
    for (video_key, chunk_index, file_index), group in sorted(groups.items()):
        source = input_dir / source_video_path.format(
            video_key=video_key,
            chunk_index=chunk_index,
            file_index=file_index,
        )
        jobs = []
        for record in group:
            source_episode_index = int(record["episode_index"])
            output_episode_index = output_indices[source_episode_index]
            start_key = f"videos/{video_key}/from_timestamp"
            end_key = f"videos/{video_key}/to_timestamp"
            if start_key not in record or end_key not in record:
                raise ValueError(
                    f"Episode {source_episode_index} is missing video timestamps for {video_key}"
                )
            destination = output_dir / VIDEO_PATH.format(
                episode_chunk=output_episode_index // CHUNK_SIZE,
                video_key=video_key,
                episode_index=output_episode_index,
            )
            jobs.append((source, destination, float(record[start_key]), float(record[end_key])))

        with ThreadPoolExecutor(max_workers=video_workers) as executor:
            futures = [executor.submit(_extract_video_segment, *job, resume) for job in jobs]
            for future in futures:
                future.result()
                completed += 1
                if completed % 1000 == 0 or completed == total:
                    logger.info("Extracted %d/%d DROID video clips", completed, total)


def _conversion_marker(
    input_dir: Path, info_path: Path, max_episodes: int | None
) -> dict[str, Any]:
    return {
        "source_dir": str(input_dir.resolve()),
        "source_info_sha256": hashlib.sha256(info_path.read_bytes()).hexdigest(),
        "max_episodes": max_episodes,
    }


def convert_dataset(
    input_dir: Path,
    output_dir: Path,
    max_episodes: int | None = None,
    video_workers: int = 2,
    resume: bool = False,
) -> None:
    input_dir = input_dir.resolve()
    output_dir = output_dir.resolve()
    if (
        input_dir == output_dir
        or input_dir in output_dir.parents
        or output_dir in input_dir.parents
    ):
        raise ValueError("Input and output directories must be separate, non-nested directories")
    if video_workers < 1:
        raise ValueError("--video-workers must be at least 1")
    if max_episodes is not None and max_episodes < 1:
        raise ValueError("--max-episodes must be at least 1")

    info_path = input_dir / "meta" / "info.json"
    if not info_path.is_file():
        raise FileNotFoundError(f"Missing LeRobot v3 metadata: {info_path}")
    source_info = json.loads(info_path.read_text())
    if source_info.get("codebase_version") != "v3.0":
        raise ValueError(
            f"Expected a LeRobot v3.0 dataset, got {source_info.get('codebase_version')!r}"
        )
    data_path_pattern = source_info.get("data_path")
    source_video_path = source_info.get("video_path")
    if not data_path_pattern or not source_video_path:
        raise ValueError("Source info.json must define data_path and video_path")

    records = _read_episode_records(input_dir)
    source_episode_count = source_info.get("total_episodes")
    if source_episode_count is not None and len(records) != int(source_episode_count):
        if max_episodes is None:
            raise ValueError(
                f"Found {len(records)} episode metadata rows, but info.json declares "
                f"{source_episode_count}; ensure the full dataset metadata is downloaded"
            )
    if max_episodes is not None and max_episodes > len(records):
        raise ValueError(
            f"Requested {max_episodes} episodes, but only {len(records)} metadata rows are present"
        )
    if max_episodes is not None:
        records = records[:max_episodes]
    if not records:
        raise ValueError("No episodes selected for conversion")
    output_indices = {
        int(record["episode_index"]): output_index for output_index, record in enumerate(records)
    }
    records_by_file: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        try:
            key = (int(record["data/chunk_index"]), int(record["data/file_index"]))
        except KeyError as exc:
            raise ValueError(
                f"Episode metadata is missing required data index: {exc.args[0]}"
            ) from exc
        records_by_file[key].append(record)

    task_text = _read_tasks(input_dir)
    marker = _conversion_marker(input_dir, info_path, max_episodes)
    marker_path = output_dir / ".droid_conversion.json"
    if output_dir.exists() and any(output_dir.iterdir()):
        if not resume:
            raise FileExistsError(
                f"Output directory is not empty: {output_dir}. Use --resume only "
                "for an output created by this converter."
            )
        existing_marker = json.loads(marker_path.read_text()) if marker_path.is_file() else {}
        if any(existing_marker.get(key) != value for key, value in marker.items()):
            raise ValueError("Cannot resume: output marker does not match this input and selection")
    else:
        if resume:
            raise ValueError("--resume was set, but the output directory has no conversion state")
        output_dir.mkdir(parents=True, exist_ok=True)
        marker_path.write_text(json.dumps(marker, indent=2) + "\n")

    logger.info("Converting %d episodes from %s", len(records), input_dir)
    output_records, used_tasks = _write_episode_data(
        input_dir,
        output_dir,
        data_path_pattern,
        records_by_file,
        output_indices,
        task_text,
        resume,
    )
    _write_metadata(output_dir, source_info, output_records, used_tasks, task_text)
    _convert_videos(
        input_dir,
        output_dir,
        source_video_path,
        records,
        output_indices,
        video_workers,
        resume,
    )

    logger.info("Generating dataset statistics")
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.data.stats import generate_rel_stats, generate_stats

    generate_stats(output_dir)
    generate_rel_stats(output_dir, EmbodimentTag.OXE_DROID_RELATIVE_EEF_RELATIVE_JOINT)
    marker["complete"] = True
    marker_path.write_text(json.dumps(marker, indent=2) + "\n")
    logger.info("Converted dataset ready at %s", output_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert a local LeRobot v3 DROID dataset to GR00T LeRobot v2."
    )
    parser.add_argument("--input-dir", type=Path, required=True, help="Downloaded v3 dataset root")
    parser.add_argument("--output-dir", type=Path, required=True, help="New GR00T v2 dataset root")
    parser.add_argument(
        "--max-episodes",
        type=int,
        default=None,
        help="Convert only the first N episodes (useful for a small validation run)",
    )
    parser.add_argument(
        "--video-workers",
        type=int,
        default=2,
        help="Concurrent ffmpeg jobs (default: 2)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue an interrupted conversion into the same output directory",
    )
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()
    convert_dataset(**vars(args))
