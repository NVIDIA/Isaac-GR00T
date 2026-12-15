from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
from gr00t.data.types import ModalityConfig
import pytest


@pytest.fixture
def loader():
    loader = LeRobotEpisodeLoader.__new__(LeRobotEpisodeLoader)
    loader.modality_configs = {
        "action": ModalityConfig(delta_indices=[0, 1, 2, 3], modality_keys=["action"])
    }
    return loader


def test_subtask_end_exceeds_loaded_frames(loader):
    meta = {
        "episode_index": 17,
        "length": 6,
        "sub_tasks": [
            {"start": 0, "end": 2, "text": "first"},
            {"start": 4, "end": 6, "text": "second"},
        ],
    }

    with pytest.raises(ValueError) as exc:
        loader.create_language_from_meta(meta, 5, "sub_task")

    message = str(exc.value)
    assert "episode 17" in message
    assert "sub_tasks[1]" in message
    assert "[4, 6)" in message
    assert "5 frames" in message


def test_subtask_overlap_at_episode_boundaries(loader, monkeypatch):
    meta = {
        "sub_tasks": [
            {"start": 0, "end": 3, "text": "A"},
            {"start": 3, "end": 5, "text": "B"},
        ]
    }
    candidates = []

    def choose(options):
        candidates.append(options)
        return options[0]

    monkeypatch.setattr("gr00t.data.dataset.lerobot_episode_loader.random.choice", choose)
    loader.create_language_from_meta(meta, 5, "sub_task")

    assert candidates == [["A"], ["A", "B"], ["A", "B"], ["B"], ["B"]]
