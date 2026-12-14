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

"""CPU-only tests for the ``/dev/shm`` pre-flight check in `gr00t.utils.shm`."""

import logging
from types import SimpleNamespace
from unittest import mock

from gr00t.utils import shm
from gr00t.utils.shm import DATALOADER_MIN_SHM_BYTES, warn_if_shm_too_small


def _fake_disk_usage(free_bytes: int):
    return SimpleNamespace(total=free_bytes, used=0, free=free_bytes)


def test_warns_when_insufficient(tmp_path, caplog):
    with (
        mock.patch.object(shm.shutil, "disk_usage", return_value=_fake_disk_usage(64 << 20)),
        caplog.at_level(logging.WARNING, logger=shm.__name__),
    ):
        assert warn_if_shm_too_small(DATALOADER_MIN_SHM_BYTES, shm_path=str(tmp_path))
    assert "Only 64 MiB free" in caplog.text
    assert "dataloader_num_workers=0" in caplog.text


def test_silent_when_sufficient(tmp_path, caplog):
    with (
        mock.patch.object(shm.shutil, "disk_usage", return_value=_fake_disk_usage(16 << 30)),
        caplog.at_level(logging.WARNING, logger=shm.__name__),
    ):
        assert not warn_if_shm_too_small(DATALOADER_MIN_SHM_BYTES, shm_path=str(tmp_path))
    assert caplog.text == ""


def test_skipped_when_path_missing(tmp_path):
    assert not warn_if_shm_too_small(1 << 60, shm_path=str(tmp_path / "does-not-exist"))
