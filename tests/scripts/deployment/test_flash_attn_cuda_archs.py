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

"""Regression tests for the source-built JetPack flash-attn GPU targets.

IGX Thor runs the JetPack image on both its Thor iGPU (sm_110) and its
Blackwell dGPU (sm_120). A wheel without sm_120 kernels fails on the dGPU
with cudaErrorNoKernelImageForDevice as soon as the model uses flash-attn.

These tests read the architecture list from the real installer and replay the
real setup.py patcher from build_flash_attn.sh against the v2.8.3 compiler
block, asserting every requested target gets exactly one -gencode entry.
"""

from __future__ import annotations

from pathlib import Path
import re
import subprocess
import sys

import pytest


REPO_ROOT = Path(__file__).resolve().parents[3]
BUILD_FLASH_ATTN = REPO_ROOT / "scripts/deployment/build_flash_attn.sh"
INSTALLERS = {
    "jetson": REPO_ROOT / "scripts/deployment/jetson/install_deps.sh",
    "spark": REPO_ROOT / "scripts/deployment/spark/install_deps.sh",
}

# Verbatim excerpt of flash-attention v2.8.3 setup.py that the patcher edits.
UPSTREAM_SETUP_PY = """\
def cuda_archs() -> str:
    return os.getenv("FLASH_ATTN_CUDA_ARCHS", "80;90;100;120").split(";")

    if "80" in cuda_archs():
        cc_flag.append("-gencode")
        cc_flag.append("arch=compute_80,code=sm_80")
    if CUDA_HOME is not None:
        if bare_metal_version >= Version("11.8") and "90" in cuda_archs():
            cc_flag.append("-gencode")
            cc_flag.append("arch=compute_90,code=sm_90")
        if bare_metal_version >= Version("12.8") and "100" in cuda_archs():
            cc_flag.append("-gencode")
            cc_flag.append("arch=compute_100,code=sm_100")
        if bare_metal_version >= Version("12.8") and "120" in cuda_archs():
            cc_flag.append("-gencode")
            cc_flag.append("arch=compute_120,code=sm_120")
"""


def _installer_archs(installer: Path) -> tuple[list[str], list[str]]:
    match = re.search(
        r'^build_flash_attn "\$SCRIPT_DIR/wheels" \S+ "([^"]+)" "([^"]+)"$',
        installer.read_text(),
        re.MULTILINE,
    )
    assert match is not None, f"Expected one build_flash_attn call in {installer}"
    return match.group(1).split(";"), match.group(2).split(";")


def _patcher_source() -> str:
    match = re.search(r"<<'PY'\n(.*?)\nPY\n", BUILD_FLASH_ATTN.read_text(), re.DOTALL)
    assert match is not None, f"Expected the setup.py patcher heredoc in {BUILD_FLASH_ATTN}"
    return match.group(1)


def _patch(archs: list[str], tmp_path: Path) -> str:
    setup_py = tmp_path / "setup.py"
    setup_py.write_text(UPSTREAM_SETUP_PY)
    result = subprocess.run(
        [sys.executable, "-", str(setup_py)],
        input=_patcher_source(),
        env={"CUDA_ARCHS": ";".join(archs)},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return setup_py.read_text()


def test_jetson_wheel_includes_igx_dgpu_target() -> None:
    archs, torch_archs = _installer_archs(INSTALLERS["jetson"])
    assert {"87", "110", "120"} <= set(archs)
    assert [a.replace(".", "") for a in torch_archs] == archs


@pytest.mark.parametrize("name", list(INSTALLERS))
def test_patcher_emits_one_gencode_per_requested_arch(name: str, tmp_path: Path) -> None:
    archs, _ = _installer_archs(INSTALLERS[name])
    patched = _patch(archs, tmp_path)
    assert f'os.getenv("FLASH_ATTN_CUDA_ARCHS", "{";".join(archs)}")' in patched
    for arch in archs:
        assert patched.count(f"arch=compute_{arch},code=sm_{arch}") == 1, arch
