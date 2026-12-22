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

"""``dataloader_prefetch_factor`` reaches the training ``DataLoader``.

``Gr00tTrainer.get_train_dataloader`` builds its own ``DataLoader``, so the
setting has to be forwarded by hand at every hop: finetune config -> training
config -> ``TrainingArguments`` -> ``DataLoader``. CPU only, no workers started.
"""

import ast
from pathlib import Path
import types

import pytest
import torch


EXPERIMENT_DIR = Path(__file__).resolve().parents[3] / "gr00t" / "experiment"


class _Stream(torch.utils.data.IterableDataset):
    seed = 0

    def __iter__(self):
        return iter(())


def _train_dataloader(num_workers: int, prefetch_factor: int | None):
    from gr00t.experiment.trainer import Gr00tTrainer

    trainer = object.__new__(Gr00tTrainer)
    trainer.args = types.SimpleNamespace(
        ignore_data_skip=False,
        dataloader_num_workers=num_workers,
        dataloader_pin_memory=False,
        dataloader_prefetch_factor=prefetch_factor,
    )
    trainer.state = types.SimpleNamespace(global_step=0)
    trainer.train_dataset = _Stream()
    trainer.data_collator = lambda batch: batch
    trainer._get_collator_with_removed_columns = lambda collator, description: collator
    trainer._train_batch_size = 2
    trainer.multiprocessing_context = "fork"
    return trainer.get_train_dataloader()


@pytest.mark.parametrize("prefetch_factor, expected", [(None, 2), (1, 1), (4, 4)])
def test_prefetch_factor_reaches_dataloader(prefetch_factor, expected):
    assert _train_dataloader(2, prefetch_factor).prefetch_factor == expected


def test_no_workers_keeps_torch_default():
    # torch rejects a prefetch_factor without workers; the trainer must not pass one.
    assert _train_dataloader(0, None).prefetch_factor is None


def test_setting_is_forwarded_from_the_finetune_cli():
    from gr00t.configs.finetune_config import FinetuneConfig
    from gr00t.configs.training.training_config import TrainingConfig

    assert FinetuneConfig.__dataclass_fields__["dataloader_prefetch_factor"].default is None
    assert TrainingConfig().dataloader_prefetch_factor is None

    launcher = (EXPERIMENT_DIR / "launch_finetune.py").read_text()
    assert "config.training.dataloader_prefetch_factor = ft_config.dataloader_prefetch_factor" in (
        launcher
    )
    keywords = {
        kw.arg
        for node in ast.walk(ast.parse((EXPERIMENT_DIR / "experiment.py").read_text()))
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "TrainingArguments"
        for kw in node.keywords
    }
    assert "dataloader_prefetch_factor" in keywords
