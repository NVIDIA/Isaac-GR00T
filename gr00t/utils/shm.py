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

"""Pre-flight check for POSIX shared memory (``/dev/shm``) capacity.

With ``dataloader_num_workers > 0``, PyTorch moves every collated batch from
the worker processes to the trainer through ``/dev/shm``. tmpfs allocation is
lazy, so a too-small ``/dev/shm`` (64 MB by default in Docker and in a plain
Kubernetes Pod) is not detected when the workers start: it surfaces later as a
``SIGBUS`` in a worker, after the model has loaded and possibly mid-training.
A GR00T fine-tuning batch (several camera views per sample) can exceed 64 MB
on its own, and ``num_workers * prefetch_factor`` batches are in flight.
"""

from __future__ import annotations

import logging
import os
import shutil


logger = logging.getLogger(__name__)

SHM_PATH = "/dev/shm"

# Heuristic floor for DataLoader workers. Shared-memory use depends on batch
# contents, so this is not an exact requirement: it is set well above the
# 64 MB container default, which a single GR00T batch can exceed.
DATALOADER_MIN_SHM_BYTES = 512 << 20


def warn_if_shm_too_small(required_bytes: int, shm_path: str = SHM_PATH) -> bool:
    """Log a warning if ``shm_path`` has less than ``required_bytes`` free.

    Args:
        required_bytes: Shared memory the caller expects to need.
        shm_path: Mount point backing POSIX shared memory; skipped if absent
            (e.g. macOS).

    Returns:
        True if the space looks insufficient (a warning was logged).
    """
    if not os.path.isdir(shm_path):
        return False
    free_bytes = shutil.disk_usage(shm_path).free
    if free_bytes >= required_bytes:
        return False
    mib = 1 << 20
    logger.warning(
        "Only %.0f MiB free in %s; DataLoader workers may need %.0f MiB or more "
        "and will be killed with a bus error (SIGBUS) if it fills up. Increase "
        "%s (e.g. `docker run --ipc=host` or `--shm-size=16g`, or a Kubernetes "
        "emptyDir volume with medium: Memory), or set dataloader_num_workers=0.",
        free_bytes / mib,
        shm_path,
        required_bytes / mib,
        shm_path,
    )
    return True
