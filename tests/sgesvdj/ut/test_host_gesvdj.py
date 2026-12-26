# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check workspace and buffer calculations without an NPU."""

import os
from pathlib import Path
import shutil
import subprocess

import pytest


def test_host_gesvdj_plan(tmp_path):
    compiler = shutil.which("g++")
    sdk = os.environ.get("ASCEND_HOME_PATH")
    if not compiler or not sdk:
        pytest.skip("Requires g++ and CANN headers (source set_env.sh)")
    root = Path(__file__).resolve().parents[3]
    includes = [root / "include", root / "src"]
    includes.extend(Path(sdk) / path for path in ("include", "pkg_inc", "pkg_inc/base", "pkg_inc/op_common"))
    binary = tmp_path / "gesvdj_host"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            *(f"-I{p}" for p in includes),
            Path(__file__).with_name("gesvdj_host_test.cpp"),
            "-o",
            binary,
        ],
        check=True,
        timeout=90,
    )
    subprocess.run([binary], check=True, timeout=10)
