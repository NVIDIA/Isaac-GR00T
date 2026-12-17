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

"""CPU tests for the LoRA options of the fine-tuning CLI and the training config."""

from gr00t.configs.base_config import Config, get_default_config
from gr00t.configs.finetune_config import FinetuneConfig
from gr00t.configs.training.training_config import TrainingConfig
import pytest
import tyro


REQUIRED = ["--base-model-path", "m", "--dataset-path", "d", "--embodiment-tag", "libero_sim"]


def test_lora_is_off_by_default():
    assert TrainingConfig().lora_rank == 0
    assert FinetuneConfig(base_model_path="m", dataset_path="d", embodiment_tag="e").lora_rank == 0


def test_cli_parses_lora_options():
    config = tyro.cli(
        FinetuneConfig,
        args=[
            *REQUIRED,
            "--lora-rank",
            "8",
            "--lora-alpha",
            "32",
            "--lora-targets",
            "llm",
            "action_head",
        ],
    )
    assert config.lora_rank == 8
    assert config.lora_alpha == 32
    assert config.lora_targets == ("llm", "action_head")


def test_cli_rejects_unknown_lora_target():
    with pytest.raises(SystemExit):
        tyro.cli(FinetuneConfig, args=[*REQUIRED, "--lora-targets", "vision"])


@pytest.mark.parametrize("config_cls", [FinetuneConfig, TrainingConfig])
def test_invalid_lora_settings_are_rejected(config_cls):
    required = (
        dict(base_model_path="m", dataset_path="d", embodiment_tag="e")
        if config_cls is FinetuneConfig
        else {}
    )
    with pytest.raises(ValueError, match="lora_rank"):
        config_cls(**required, lora_rank=-1)
    with pytest.raises(ValueError, match="lora_targets"):
        config_cls(**required, lora_rank=4, lora_targets=[])


def test_lora_settings_survive_config_save_and_load(tmp_path):
    config = get_default_config()
    config.training.lora_rank = 16
    config.training.lora_targets = ["llm", "action_head"]
    config.save(tmp_path / "config.yaml")

    loaded = Config.from_pretrained(tmp_path / "config.yaml")

    assert loaded.training.lora_rank == 16
    assert loaded.training.lora_targets == ["llm", "action_head"]
