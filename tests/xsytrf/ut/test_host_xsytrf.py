# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Compile both Xsytrf public entries and exercise their validation without CANN."""

import shutil
import subprocess
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


@pytest.fixture(scope="module")
def headers(tmp_path_factory):
    build = tmp_path_factory.mktemp("xsytrf")
    acl = build / "acl"
    acl.mkdir()
    (acl / "acl_rt.h").write_text(
        "#pragma once\ntypedef int aclError;\ntypedef void* aclrtStream;\n",
        encoding="utf-8",
    )
    shutil.copyfile(HERE / "xsytrf_mock.h", acl / "acl.h")
    return build


@pytest.mark.parametrize(
    "api,args",
    [
        (
            "aclsolverDnXsytrf_bufferSize",
            "const void*, int64_t, const int64_t*, aclsolverDataType_t, size_t*, size_t*",
        ),
        (
            "aclsolverDnXsytrf",
            "void*, int64_t, int64_t*, aclsolverDataType_t, void*, size_t, void*, size_t, int*",
        ),
    ],
)
def test_xsytrf_c_signature(headers, api, args):
    compiler = shutil.which("gcc") or shutil.which("clang")
    if not compiler:
        pytest.skip("C compiler required")
    probe = (
        '#include "cann_ops_solver.h"\n'
        "aclsolverStatus_t (*entry)(aclsolverHandle_t, aclsolverParams_t, "
        f"aclsolverFillMode_t, int64_t, aclsolverDataType_t, {args}) = {api};\n"
    )
    subprocess.run(
        [
            compiler,
            "-std=c11",
            "-Werror",
            "-fsyntax-only",
            f"-I{headers}",
            f"-I{ROOT / 'include'}",
            "-x",
            "c",
            "-",
        ],
        check=True,
        text=True,
        input=probe,
    )


@pytest.fixture(scope="module")
def binary(headers):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        pytest.skip("C++ compiler required")
    target = headers / "check_xsytrf"
    enum_probe = headers / "invalid_enums.o"
    subprocess.run(
        [
            compiler,
            "-x",
            "c",
            "-std=c11",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{headers}",
            f"-I{ROOT / 'include'}",
            "-c",
            str(HERE / "xsytrf_invalid_enums.c"),
            "-o",
            str(enum_probe),
        ],
        check=True,
    )
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-pthread",
            f"-I{headers}",
            f"-I{ROOT / 'include'}",
            f"-I{ROOT / 'src'}",
            str(HERE / "xsytrf_entry_guards.cpp"),
            str(ROOT / "src/xsytrf/arch35/xsytrf_host.cpp"),
            str(ROOT / "src/utils/aclsolver_params.cpp"),
            str(enum_probe),
            "-o",
            str(target),
        ],
        check=True,
    )
    return target


@pytest.mark.parametrize(
    "case", ["query", "params", "stream", "size", "address", "empty", "launch", "sync"]
)
def test_xsytrf_entry_guards(binary, case):
    subprocess.run([binary, case], check=True)


def test_xsytrf_large_complex_pivot(binary):
    subprocess.run([binary, "large_complex_pivot"], check=True)


@pytest.mark.parametrize(
    "case",
    [
        "host_real_lower",
        "complex_upper",
        "block_swap",
        "degenerate_block",
        "real_swap",
        "real_singular",
        "host_read_failure",
        "host_write_failure",
        "host_pivot_failure",
        "host_info_failure",
        "guard_null_handle",
        "guard_no_context",
        "guard_wrong_soc",
        "guard_negative_n",
        "guard_short_lda",
        "guard_missing_work",
        "guard_host_info",
        "guard_get_stream",
        "guard_range",
        "query_no_context",
        "workspace_limit",
        "invalid_uplo",
        "invalid_type",
        "complex_row_max",
        "query_unknown_handle",
        "query_unknown_device_size",
        "query_unknown_host_size",
        "query_handle_on_device",
        "query_device_size_on_device",
        "query_host_size_on_device",
        "host_unknown_workspace",
        "reject_device_workspace",
        "reject_misaligned_workspace",
        "reject_unknown_matrix",
    ],
)
def test_xsytrf_host_path(binary, case):
    subprocess.run([binary, case], check=True, timeout=30)
