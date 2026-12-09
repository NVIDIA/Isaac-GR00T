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
Test Gr00tN1d7Processor: state/action processing, VLM input generation, decode_action.

Uses the fixture configs in tests/fixtures/processor_config/ with a mocked VLM
processor (no model download needed).
"""

import json
from pathlib import Path
import tempfile
from unittest.mock import MagicMock, patch

from gr00t.configs.model.gr00t_n1d7 import Gr00tN1d7Config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import MessageType, VLAStepData
import numpy as np
from PIL import Image
import pytest
import torch


FIXTURE_DIR = Path(__file__).parent.parent.parent / "fixtures" / "processor_config"
EMBODIMENT = "libero_sim"


@pytest.fixture
def processor():
    from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import Gr00tN1d7Processor

    mock_vlm = MagicMock()
    mock_vlm.apply_chat_template.return_value = "mock text"
    mock_vlm.tokenizer.padding_side = "left"

    with patch(
        "gr00t.model.gr00t_n1d7.processing_gr00t_n1d7.build_processor",
        return_value=mock_vlm,
    ):
        proc = Gr00tN1d7Processor.from_pretrained(FIXTURE_DIR)
    proc.eval()
    return proc


@pytest.fixture
def proc_config():
    with open(FIXTURE_DIR / "processor_config.json") as f:
        return json.load(f)["processor_kwargs"]


def test_legacy_checkpoint_keeps_saved_mean_std(tmp_path):
    from gr00t.model.gr00t_n1d7 import processing_gr00t_n1d7 as processor_module

    group = {
        "delta_indices": [0],
        "modality_keys": ["joint"],
        "mean_std_embedding_keys": ["joint"],
    }
    config = {
        "processor_kwargs": {
            "modality_configs": {EMBODIMENT: {"state": group, "action": group}},
            "clip_outliers": False,
            "image_crop_size": [224, 224],
            "image_target_size": [224, 224],
        }
    }
    # A legacy positive std for a constant dimension must still be used.
    bounds = [0.75, 1.25]
    stat = {
        "mean": [0.75 - 2**-20, 1.25],
        "std": [2**-19, 0.0],
        "min": bounds,
        "max": bounds,
        "q01": bounds,
        "q99": bounds,
    }
    stats = {EMBODIMENT: {"state": {"joint": stat}, "action": {"joint": stat}}}
    (tmp_path / "processor_config.json").write_text(json.dumps(config))
    (tmp_path / "statistics.json").write_text(json.dumps(stats))

    with patch.object(processor_module, "build_processor", return_value=MagicMock()):
        processor = processor_module.Gr00tN1d7Processor.from_pretrained(tmp_path)
    corrected = dict(stat, mean=bounds, std=[0.0, 0.0])
    processor.set_statistics(
        {EMBODIMENT: {"state": {"joint": corrected}, "action": {"joint": corrected}}},
        override=False,
    )

    actions = {"joint": np.array([bounds], dtype=np.float32)}
    normalized = processor.state_action_processor.apply_action(actions, EMBODIMENT)
    np.testing.assert_array_equal(normalized["joint"], [[0.5, 1.25]])
    decoded = processor.state_action_processor.unapply_action(normalized, EMBODIMENT)
    np.testing.assert_array_equal(decoded["joint"], actions["joint"])
    processor.save_pretrained(tmp_path / "resaved")
    assert json.loads((tmp_path / "resaved" / "statistics.json").read_text()) == stats


def test_from_pretrained_passes_hub_kwargs_to_cached_file(tmp_path):
    """Repo-id processor loads must honor the HF local/cache kwargs from conftest."""
    from gr00t.model.gr00t_n1d7 import processing_gr00t_n1d7 as processor_module

    mock_vlm = MagicMock()
    mock_vlm.apply_chat_template.return_value = "mock text"
    mock_vlm.tokenizer.padding_side = "left"
    calls = []

    def fake_cached_file(path_or_repo_id, filename, **kwargs):
        calls.append(
            {
                "path_or_repo_id": path_or_repo_id,
                "filename": filename,
                "kwargs": kwargs,
            }
        )
        return str(FIXTURE_DIR / filename)

    with (
        patch.object(processor_module, "cached_file", side_effect=fake_cached_file),
        patch.object(processor_module, "build_processor", return_value=mock_vlm),
    ):
        processor_module.Gr00tN1d7Processor.from_pretrained(
            "nvidia/GR00T-N1.7-3B",
            cache_dir=tmp_path,
            local_files_only=True,
            revision="abc123",
            token="hf_fake",
        )

    assert [call["filename"] for call in calls] == [
        "processor_config.json",
        "statistics.json",
        "embodiment_id.json",
    ]
    for call in calls:
        assert call["path_or_repo_id"] == Path("nvidia/GR00T-N1.7-3B")
        assert call["kwargs"] == {
            "cache_dir": tmp_path,
            "local_files_only": True,
            "revision": "abc123",
            "token": "hf_fake",
        }


def _make_step_data(proc_config) -> VLAStepData:
    """Create synthetic VLAStepData matching the fixture config."""
    import json as _json

    mc = proc_config["modality_configs"][EMBODIMENT]
    state_keys = mc["state"]["modality_keys"]
    action_keys = mc["action"]["modality_keys"]
    video_keys = mc["video"]["modality_keys"]
    action_horizon = len(mc["action"]["delta_indices"])

    # Load statistics to get correct dimensions per key
    with open(FIXTURE_DIR / "statistics.json") as f:
        statistics = _json.load(f)

    images = {k: [np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)] for k in video_keys}
    states = {
        k: np.random.randn(1, len(statistics[EMBODIMENT]["state"][k]["min"])).astype(np.float32)
        for k in state_keys
    }
    actions = {
        k: np.random.randn(action_horizon, len(statistics[EMBODIMENT]["action"][k]["min"])).astype(
            np.float32
        )
        for k in action_keys
    }

    return VLAStepData(
        images=images,
        states=states,
        actions=actions,
        text="pick up the apple",
        embodiment=EmbodimentTag(EMBODIMENT),
    )


class TestProcessorCall:
    """Test __call__ with VLAStepData messages."""

    def test_call_returns_expected_keys(self, processor, proc_config):
        step_data = _make_step_data(proc_config)
        messages = [{"type": MessageType.EPISODE_STEP.value, "content": step_data}]
        result = processor(messages)
        assert "state" in result
        assert "action" in result
        assert "embodiment_id" in result
        assert "action_mask" in result

    def test_state_padded_to_max_dim(self, processor, proc_config):
        step_data = _make_step_data(proc_config)
        messages = [{"type": MessageType.EPISODE_STEP.value, "content": step_data}]
        result = processor(messages)
        state = result["state"]
        max_dim = proc_config["max_state_dim"]
        assert state.shape[-1] == max_dim, f"Expected state dim {max_dim}, got {state.shape[-1]}"

    def test_action_padded_to_max_dim(self, processor, proc_config):
        step_data = _make_step_data(proc_config)
        messages = [{"type": MessageType.EPISODE_STEP.value, "content": step_data}]
        result = processor(messages)
        action = result["action"]
        max_dim = proc_config["max_action_dim"]
        assert action.shape[-1] == max_dim, f"Expected action dim {max_dim}, got {action.shape[-1]}"

    def test_action_mask_matches_action(self, processor, proc_config):
        step_data = _make_step_data(proc_config)
        messages = [{"type": MessageType.EPISODE_STEP.value, "content": step_data}]
        result = processor(messages)
        assert result["action_mask"].shape == result["action"].shape

    def test_embodiment_id_is_integer(self, processor, proc_config):
        step_data = _make_step_data(proc_config)
        messages = [{"type": MessageType.EPISODE_STEP.value, "content": step_data}]
        result = processor(messages)
        assert isinstance(result["embodiment_id"], (int, np.integer))

    def test_action_mask_emitted_without_action(self, processor, proc_config):
        """Inference steps carry no action, but the model still needs the mask."""
        step_data = _make_step_data(proc_config)
        step_data.actions = {}
        messages = [{"type": MessageType.EPISODE_STEP.value, "content": step_data}]
        result = processor(messages)

        mc = proc_config["modality_configs"][EMBODIMENT]
        action_horizon = len(mc["action"]["delta_indices"])
        action_dim = processor.state_action_processor.get_action_dim(EMBODIMENT)
        action_mask = result["action_mask"]

        assert "action" not in result
        assert action_mask.shape == (
            proc_config["max_action_horizon"],
            proc_config["max_action_dim"],
        )
        assert torch.all(action_mask[:action_horizon, :action_dim] == 1)
        assert torch.all(action_mask[action_horizon:, :] == 0)
        assert torch.all(action_mask[:, action_dim:] == 0)

    def test_legacy_inference_does_not_emit_action_mask(self, processor, proc_config):
        processor.strict_action_padding_mask = False
        step_data = _make_step_data(proc_config)
        step_data.actions = {}
        messages = [{"type": MessageType.EPISODE_STEP.value, "content": step_data}]

        result = processor(messages)

        assert "action_mask" not in result

    def test_action_mask_identical_with_and_without_action(self, processor, proc_config):
        """Padding must be masked the same way in training and in inference."""
        train_step = _make_step_data(proc_config)
        train_mask = processor([{"type": MessageType.EPISODE_STEP.value, "content": train_step}])[
            "action_mask"
        ]

        inference_step = _make_step_data(proc_config)
        inference_step.actions = {}
        inference_mask = processor(
            [{"type": MessageType.EPISODE_STEP.value, "content": inference_step}]
        )["action_mask"]

        assert torch.equal(train_mask, inference_mask)

    @pytest.mark.parametrize("processor_strict", [True, False])
    @pytest.mark.parametrize("model_strict", [True, False])
    def test_strict_mask_agreement_is_enforced(self, processor, model_strict, processor_strict):
        processor.strict_action_padding_mask = processor_strict
        model_config = Gr00tN1d7Config(strict_action_padding_mask=model_strict)

        if model_strict == processor_strict:
            processor.validate_strict_action_padding_mask(model_config)
        else:
            with pytest.raises(RuntimeError, match="disagree on strict_action_padding_mask"):
                processor.validate_strict_action_padding_mask(model_config)

    def test_collated_inference_batch_carries_action_mask(self, processor, proc_config):
        """The collator is the last hop before the model; the key must survive it."""
        samples = []
        for _ in range(2):
            step_data = _make_step_data(proc_config)
            step_data.actions = {}
            samples.append(
                processor([{"type": MessageType.EPISODE_STEP.value, "content": step_data}])
            )

        collated = processor.collator(samples)["inputs"]

        assert "action_mask" in collated
        assert collated["action_mask"].shape == (
            len(samples),
            proc_config["max_action_horizon"],
            proc_config["max_action_dim"],
        )

    def test_inference_action_mask_covers_horizon_and_dimension(self, processor, proc_config):
        mc = proc_config["modality_configs"][EMBODIMENT]
        with open(FIXTURE_DIR / "statistics.json") as f:
            statistics = json.load(f)

        batch_size = 1
        observation = {
            f"state.{key}": np.zeros(
                (batch_size, len(statistics[EMBODIMENT]["state"][key]["min"])),
                dtype=np.float32,
            )
            for key in mc["state"]["modality_keys"]
        }
        for key in mc["video"]["modality_keys"]:
            observation[f"video.{key}"] = np.zeros((batch_size, 1, 256, 256, 3), dtype=np.uint8)
        observation[mc["language"]["modality_keys"][0]] = ["pick up the apple"]

        result = processor.process_observation(observation, EmbodimentTag(EMBODIMENT))

        action_horizon = len(mc["action"]["delta_indices"])
        action_dim = processor.state_action_processor.get_action_dim(EMBODIMENT)
        action_mask = result["action_mask"]
        assert action_mask.shape == (
            batch_size,
            proc_config["max_action_horizon"],
            proc_config["max_action_dim"],
        )
        assert torch.all(action_mask[:, :action_horizon, :action_dim] == 1)
        assert torch.all(action_mask[:, action_horizon:, :] == 0)
        assert torch.all(action_mask[:, :, action_dim:] == 0)


class TestProcessorVLMInputs:
    """Test VLM input generation."""

    def test_get_vlm_inputs(self, processor):
        image_keys = processor.modality_configs[EMBODIMENT]["video"].modality_keys
        mock_images = {
            k: [Image.fromarray(np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8))]
            for k in image_keys
        }
        vlm_inputs = processor._get_vlm_inputs(
            image_keys=image_keys,
            images=mock_images,
            image_transform=processor.eval_image_transform,
            language="pick up the apple",
            masks=None,
        )
        assert "vlm_content" in vlm_inputs


class TestProcessorDecodeAction:
    """Test action denormalization."""

    def test_decode_action_returns_all_keys(self, processor, proc_config):
        mc = proc_config["modality_configs"][EMBODIMENT]
        action_keys = mc["action"]["modality_keys"]
        # Load statistics so decode_action can denormalize
        with open(FIXTURE_DIR / "statistics.json") as f:
            stats = json.load(f)
        processor.set_statistics(stats)

        action_dim = processor.state_action_processor.get_action_dim(EMBODIMENT)
        action_horizon = len(mc["action"]["delta_indices"])
        dummy_action = np.random.randn(action_horizon, action_dim).astype(np.float32)
        result = processor.decode_action(dummy_action, EmbodimentTag(EMBODIMENT))
        assert set(result.keys()) == set(action_keys)


class TestProcessorStatistics:
    """Test statistics management."""

    def test_set_statistics(self, processor):
        with open(FIXTURE_DIR / "statistics.json") as f:
            stats = json.load(f)
        processor.set_statistics(stats)
        assert EMBODIMENT in processor.statistics

    def test_train_eval_mode(self, processor):
        processor.train()
        assert processor.training is True
        assert processor.state_action_processor.training is True
        processor.eval()
        assert processor.training is False
        assert processor.state_action_processor.training is False


class TestFixtureCompleteness:
    """Guard against fixture drift: the fixture must contain every field that save_pretrained writes."""

    def test_fixture_keys_match_save_pretrained_roundtrip(self, processor):
        """Load the fixture, save to a temp dir, and verify the keys are identical.

        If this test fails, a field was added to save_pretrained() (or __init__)
        without updating the test fixture JSON.  Fix by running save_pretrained()
        on a default-constructed processor and copying the output back into
        tests/fixtures/processor_config/processor_config.json.
        """
        with open(FIXTURE_DIR / "processor_config.json") as f:
            fixture_kwargs = json.load(f)["processor_kwargs"]

        with tempfile.TemporaryDirectory() as tmp:
            processor.save_pretrained(tmp)
            with open(Path(tmp) / "processor_config.json") as f:
                saved_kwargs = json.load(f)["processor_kwargs"]

        fixture_keys = set(fixture_kwargs.keys())
        saved_keys = set(saved_kwargs.keys())

        missing = saved_keys - fixture_keys
        extra = fixture_keys - saved_keys

        assert not missing, (
            f"Fixture is missing fields that save_pretrained() writes: {missing}. "
            f"Update tests/fixtures/processor_config/processor_config.json."
        )
        assert not extra, (
            f"Fixture has fields that save_pretrained() no longer writes: {extra}. "
            f"Remove them from tests/fixtures/processor_config/processor_config.json."
        )
