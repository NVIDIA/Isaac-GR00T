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

"""CPU tests for loading LeRobot v3.0 datasets in place (no v3 -> v2 conversion).

The fixture builds a small v3.0 dataset the way LeRobot lays it out: several episodes per
data parquet and per video, episode locations in ``meta/episodes``, and tasks in
``meta/tasks.parquet``. Every state/action row encodes ``(episode, frame, global index)``
and every video frame its position in its file, so a wrong slice or offset shows up as a
wrong value rather than a crash.
"""

import json
from pathlib import Path

from gr00t.data.dataset import lerobot_episode_loader as loader_module
from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
from gr00t.data.stats import generate_stats
from gr00t.data.types import ModalityConfig
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest


FPS = 10
VIDEO_KEY = "observation.images.front"
TASKS = ["pick the cube", "place the cube"]

# Episode layout: (episode_index, length, task_index, data file, video file).
# Episodes 0 and 1 share data file 0 and video file 0; episode 2 has file 1 of both.
EPISODES = [
    (0, 4, 0, 0, 0),
    (1, 3, 1, 0, 0),
    (2, 5, 0, 1, 1),
]


def _state_row(episode_index: int, frame_index: int, global_index: int) -> list[float]:
    return [float(episode_index), float(frame_index), float(global_index)]


def _write_v3_dataset(root: Path, *, episode_start_shift: float = 0.0) -> Path:
    meta = root / "meta"
    meta.mkdir(parents=True)
    info = {
        "codebase_version": "v3.0",
        "robot_type": "test",
        "total_episodes": len(EPISODES),
        "total_frames": sum(length for _, length, *_ in EPISODES),
        "total_tasks": len(TASKS),
        "chunks_size": 1000,
        "data_files_size_in_mb": 100,
        "video_files_size_in_mb": 500,
        "fps": FPS,
        "splits": {"train": f"0:{len(EPISODES)}"},
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "features": {
            "observation.state": {"dtype": "float32", "shape": [3], "names": None},
            "action": {"dtype": "float32", "shape": [3], "names": None},
            VIDEO_KEY: {"dtype": "video", "shape": [8, 8, 3], "names": None},
            "timestamp": {"dtype": "float32", "shape": [1], "names": None},
            "frame_index": {"dtype": "int64", "shape": [1], "names": None},
            "episode_index": {"dtype": "int64", "shape": [1], "names": None},
            "index": {"dtype": "int64", "shape": [1], "names": None},
            "task_index": {"dtype": "int64", "shape": [1], "names": None},
        },
    }
    (meta / "info.json").write_text(json.dumps(info))
    modality = {
        "state": {"arm": {"start": 0, "end": 2}, "extra": {"start": 2, "end": 3}},
        "action": {"arm": {"start": 0, "end": 2}, "extra": {"start": 2, "end": 3}},
        "video": {"front": {"original_key": VIDEO_KEY}},
        "annotation": {"human.task_description": {"original_key": "task_index"}},
    }
    (meta / "modality.json").write_text(json.dumps(modality))
    stat = {"mean": [0.0] * 3, "std": [1.0] * 3, "min": [0.0] * 3, "max": [9.0] * 3}
    (meta / "stats.json").write_text(json.dumps({"observation.state": stat, "action": stat}))

    # LeRobot writes the task strings as the index of tasks.parquet.
    pd.DataFrame({"task_index": [0, 1]}, index=pd.Index(TASKS, name="task")).to_parquet(
        meta / "tasks.parquet"
    )

    data_rows: dict[int, list[dict]] = {}
    episode_rows = []
    global_index = 0
    video_cursor: dict[int, int] = {}
    for episode_index, length, task_index, data_file, video_file in EPISODES:
        from_index = global_index
        for frame_index in range(length):
            state = _state_row(episode_index, frame_index, global_index)
            data_rows.setdefault(data_file, []).append(
                {
                    "observation.state": state,
                    "action": [-x for x in state],
                    "timestamp": frame_index / FPS,
                    "frame_index": frame_index,
                    "episode_index": episode_index,
                    "index": global_index,
                    "task_index": task_index,
                }
            )
            global_index += 1
        first_frame = video_cursor.get(video_file, 0)
        video_cursor[video_file] = first_frame + length
        episode_rows.append(
            {
                "episode_index": episode_index,
                "tasks": [TASKS[task_index]],
                "length": length,
                "data/chunk_index": 0,
                "data/file_index": data_file,
                "dataset_from_index": from_index,
                "dataset_to_index": global_index,
                f"videos/{VIDEO_KEY}/chunk_index": 0,
                f"videos/{VIDEO_KEY}/file_index": video_file,
                f"videos/{VIDEO_KEY}/from_timestamp": first_frame / FPS + episode_start_shift,
                f"videos/{VIDEO_KEY}/to_timestamp": (first_frame + length) / FPS,
                "stats/observation.state/mean": [0.0, 0.0, 0.0],
                "meta/episodes/chunk_index": 0,
                "meta/episodes/file_index": 0,
            }
        )

    for data_file, rows in data_rows.items():
        path = root / info["data_path"].format(chunk_index=0, file_index=data_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(rows), path)

    # Split the episode metadata over two files, out of order, as LeRobot does once a
    # metadata file reaches its size limit.
    episodes_dir = meta / "episodes" / "chunk-000"
    episodes_dir.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(episode_rows[2:]), episodes_dir / "file-000.parquet")
    pq.write_table(pa.Table.from_pylist(episode_rows[:2]), episodes_dir / "file-001.parquet")
    return root


def _modality_configs(language_key: str = "annotation.human.task_description"):
    return {
        "video": ModalityConfig(delta_indices=[0], modality_keys=["front"]),
        "state": ModalityConfig(delta_indices=[0], modality_keys=["arm", "extra"]),
        "action": ModalityConfig(delta_indices=[0, 1], modality_keys=["arm", "extra"]),
        "language": ModalityConfig(delta_indices=[0], modality_keys=[language_key]),
    }


@pytest.fixture
def v3_dataset(tmp_path):
    return _write_v3_dataset(tmp_path / "v3")


@pytest.fixture
def decoded(monkeypatch):
    """Replace the video decoder: each frame's pixels hold its index in the video file."""
    calls: list[tuple[str, list[int]]] = []

    def fake_get_frames_by_indices(video_path, indices, decoder_kwargs=None):
        indices = [int(i) for i in indices]
        calls.append((video_path, indices))
        return np.stack([np.full((8, 8, 3), i, dtype=np.uint8) for i in indices])

    monkeypatch.setattr(loader_module, "get_frames_by_indices", fake_get_frames_by_indices)
    return calls


def test_reads_v3_metadata(v3_dataset):
    loader = LeRobotEpisodeLoader(v3_dataset, _modality_configs())

    assert loader.is_lerobot_v3
    assert len(loader) == 3
    assert loader.episode_lengths == [4, 3, 5]
    assert [ep["episode_index"] for ep in loader.episodes_metadata] == [0, 1, 2]
    assert loader.tasks_map == {0: TASKS[0], 1: TASKS[1]}
    # Per-episode stats are never read, so they are not kept in memory.
    assert not any(
        key.startswith(("stats/", "meta/episodes/"))
        for ep in loader.episodes_metadata
        for key in ep
    )


@pytest.mark.parametrize("episode_index", [0, 1, 2])
def test_episode_rows_come_from_its_slice_of_the_shared_parquet(v3_dataset, decoded, episode_index):
    loader = LeRobotEpisodeLoader(v3_dataset, _modality_configs())
    df = loader[episode_index]

    length = loader.episode_lengths[episode_index]
    first_global = sum(loader.episode_lengths[:episode_index])
    assert len(df) == length
    for frame_index in range(length):
        expected = _state_row(episode_index, frame_index, first_global + frame_index)
        np.testing.assert_array_equal(df["state.arm"].iloc[frame_index], expected[:2])
        np.testing.assert_array_equal(df["state.extra"].iloc[frame_index], expected[2:])
        np.testing.assert_array_equal(
            df["action.arm"].iloc[frame_index], [-x for x in expected[:2]]
        )


def test_language_comes_from_tasks_parquet(v3_dataset, decoded):
    loader = LeRobotEpisodeLoader(v3_dataset, _modality_configs())

    assert set(loader[0]["language.annotation.human.task_description"]) == {TASKS[0]}
    assert set(loader[1]["language.annotation.human.task_description"]) == {TASKS[1]}

    task_loader = LeRobotEpisodeLoader(v3_dataset, _modality_configs(language_key="task"))
    assert set(task_loader[1]["language.task"]) == {TASKS[1]}


def test_video_frames_are_read_at_the_episode_offset(v3_dataset, decoded):
    loader = LeRobotEpisodeLoader(v3_dataset, _modality_configs())
    video_file = v3_dataset / "videos" / VIDEO_KEY / "chunk-000"

    df = loader[1]
    # Episode 1 follows episode 0 (4 frames) in video file 0.
    assert decoded[-1] == (str(video_file / "file-000.mp4"), [4, 5, 6])
    assert [int(frame[0, 0, 0]) for frame in df["video.front"]] == [4, 5, 6]

    loader[2]
    assert decoded[-1] == (str(video_file / "file-001.mp4"), [0, 1, 2, 3, 4])


def test_selected_frames_are_offset_too(v3_dataset, decoded):
    loader = LeRobotEpisodeLoader(v3_dataset, _modality_configs())

    df = loader.load_episode(1, select_frames=lambda length: np.array([length - 1]))

    assert decoded[-1][1] == [6]
    assert df["video.front"].iloc[0] is None
    assert int(df["video.front"].iloc[2][0, 0, 0]) == 6


def test_episode_start_between_frames_is_an_error(tmp_path, decoded):
    dataset = _write_v3_dataset(tmp_path / "v3", episode_start_shift=0.5 / FPS)
    loader = LeRobotEpisodeLoader(dataset, _modality_configs())

    with pytest.raises(ValueError, match="not on a frame boundary"):
        loader[1]


def test_generate_stats_reads_v3_data_files(v3_dataset):
    (v3_dataset / "meta" / "stats.json").unlink()

    generate_stats(v3_dataset)

    stats = json.loads((v3_dataset / "meta" / "stats.json").read_text())
    total_frames = sum(length for _, length, *_ in EPISODES)
    # The third state dimension is the global index 0..total_frames-1.
    assert stats["observation.state"]["max"][2] == total_frames - 1
    assert stats["observation.state"]["min"][2] == 0


def test_v3_dataset_decodes_real_video(v3_dataset):
    """Decode a real shared MP4 with torchcodec and check each episode gets its own frames."""
    cv2 = pytest.importorskip("cv2")
    try:
        from torchcodec.decoders import VideoDecoder  # noqa: F401
    except (ImportError, OSError, RuntimeError) as e:
        pytest.skip(f"torchcodec is not usable here: {type(e).__name__}")

    # Frame i of each file is a flat gray image of level 20 * i.
    for video_file, frames in [(0, 7), (1, 5)]:
        path = v3_dataset / "videos" / VIDEO_KEY / "chunk-000" / f"file-{video_file:03d}.mp4"
        path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (64, 64))
        for i in range(frames):
            writer.write(np.full((64, 64, 3), 20 * i, dtype=np.uint8))
        writer.release()

    loader = LeRobotEpisodeLoader(v3_dataset, _modality_configs())
    for episode_index, first_frame in [(0, 0), (1, 4), (2, 0)]:
        df = loader[episode_index]
        levels = [float(frame.mean()) for frame in df["video.front"]]
        expected = [20 * (first_frame + i) for i in range(len(df))]
        np.testing.assert_allclose(levels, expected, atol=4)
