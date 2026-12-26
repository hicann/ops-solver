# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Exercise both Xtrtri entries with the shared LU runtime stub and no CANN dependency."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "src/xtrtri"


@pytest.fixture(scope="module")
def host_build(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("xtrtri_headers")
    compiler = shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        pytest.skip("C++ compiler required")
    acl = tmp_path / "acl"
    acl.mkdir()
    (acl / "acl_rt.h").write_text("typedef int aclError; typedef void* aclrtStream;\n")
    (acl / "acl.h").write_text(
        """#pragma once
#define aclrtPointerGetAttributes StubAttributes
#define aclrtSynchronizeStream StubSync
#include "tests/utils/lu_acl_stub.h"
#undef aclrtPointerGetAttributes
#undef aclrtSynchronizeStream
#include <cstring>
using aclrtMemcpyKind = int;
constexpr int ACL_MEMCPY_HOST_TO_DEVICE = 2;
inline const void* unknownAddress = nullptr;
inline const void* hostWorkspace = nullptr;
inline const void* failedDestination = nullptr;
inline int* pendingInfo = nullptr;
inline aclrtStream syncedStream = nullptr;
inline bool failSync = false;
inline int aclrtPointerGetAttributes(const void* p, aclrtPtrAttributes* attr)
{
    if (p == hostWorkspace && p != nullptr)
    {
        attr->location.type = 1;
        return ACL_SUCCESS;
    }
    return p == unknownAddress ? 1 : StubAttributes(p, attr);
}
inline int aclrtSynchronizeStream(aclrtStream stream)
{
    syncedStream = stream;
    if (failSync) return 1;
    if (pendingInfo) *pendingInfo = 0;
    return StubSync(stream);
}
inline int aclrtMemcpy(void* dst, size_t cap, const void* src, size_t bytes, int kind)
{
    if (dst == failedDestination) return 1;
    return aclrtMemcpyAsync(dst, cap, src, bytes, kind, nullptr);
}
inline int aclrtMemsetAsync(void* dst, size_t, int value, size_t bytes, aclrtStream)
{
    std::memset(dst, value, bytes);
    return ACL_SUCCESS;
}
"""
    )
    platform = tmp_path / "tiling/platform/platform_ascendc.h"
    platform.parent.mkdir(parents=True)
    platform.write_text('#include "acl/acl.h"\n')
    return compiler, [f"-I{tmp_path}", f"-I{ROOT / 'include'}", f"-I{ROOT}"]


def test_xtrtri_c_abi_and_unsupported_build(host_build, tmp_path, compile_and_run):
    compiler, includes = host_build
    cc = (
        shutil.which("gcc")
        or shutil.which("clang")
        or pytest.skip("C compiler required")
    )
    probe = tmp_path / "probe.c"
    probe.write_text(
        """#include "cann_ops_solver.h"
#define INPUTS aclsolverHandle_t, aclsolverFillMode_t, aclsolverDiagType_t, int64_t, aclsolverDataType_t, void*, int64_t
aclsolverStatus_t (*query)(INPUTS, size_t*, size_t*) = aclsolverDnXtrtri_bufferSize;
aclsolverStatus_t (*run)(INPUTS, void*, size_t, void*, size_t, int*) = aclsolverDnXtrtri;
int main(void)
{
    int token = 0;
    #define ARGS &token, ACLSOLVER_FILL_MODE_LOWER, ACLSOLVER_DIAG_UNIT, 0, ACLSOLVER_R_32F, NULL, 1
    return query(ARGS, NULL, NULL) != ACLSOLVER_STATUS_ARCH_MISMATCH ||
           run(ARGS, NULL, 0, NULL, 0, NULL) != ACLSOLVER_STATUS_ARCH_MISMATCH;
}
"""
    )
    obj = tmp_path / "probe.o"
    subprocess.run(
        [cc, "-std=c11", "-Werror", *includes, "-c", probe, "-o", obj],
        check=True,
        timeout=60,
    )
    compile_and_run(
        tmp_path / "abi",
        compiler,
        "-std=c++17",
        *includes,
        obj,
        SRC / "xtrtri_unsupported.cpp",
    )


def test_xtrtri_workspace_and_dispatch(host_build, tmp_path, compile_and_run):
    compiler, includes = host_build
    probe = tmp_path / "host.cpp"
    probe.write_text(
        """#include <cassert>
#include "src/xtrtri/arch35/xtrtri_host.cpp"
int launches = 0;
void LaunchXtrtri(XtrtriShape shape, void*, void*, int*, uint32_t, void* stream)
{
    assert(stream == &launches && shape.n == 2 && shape.lda == 3 && shape.unit && !shape.lower);
    ++launches;
}
extern "C" aclsolverStatus_t aclsolverGetStream(aclsolverHandle_t h, aclrtStream* stream)
{
    *stream = h;
    return ACLSOLVER_STATUS_SUCCESS;
}
int main()
{
    constexpr auto upper = ACLSOLVER_FILL_MODE_UPPER;
    constexpr auto unit = ACLSOLVER_DIAG_UNIT;
    size_t d = 0, h = 0;
    auto query = [&](aclsolverDataType_t type, int64_t lda) {
        return aclsolverDnXtrtri_bufferSize(&launches, upper, unit, 2, type, nullptr, lda, &d, &h);
    };
    assert(query(ACLSOLVER_R_32F, 2) == ACLSOLVER_STATUS_INVALID_VALUE);  // Device output
    // An unrecognized first output must not hide a known Device address in the second one.
    unknownAddress = &d;
    const auto deviceHostSize = query(ACLSOLVER_C_64F, 2);
    assert(deviceHostSize == ACLSOLVER_STATUS_INVALID_VALUE && d == 0 && h == 0);
    g_attr.location.type = 1;
    unknownAddress = &h;
    const auto unknownHostSize = query(ACLSOLVER_C_64F, 2);
    assert(unknownHostSize == ACLSOLVER_STATUS_SUCCESS && d == 0 && h == 64);
    unknownAddress = nullptr;
    assert(query(ACLSOLVER_C_64F, 2) == ACLSOLVER_STATUS_SUCCESS && d == 0 && h == 64);
    assert(query(ACLSOLVER_R_64F, 2) == ACLSOLVER_STATUS_SUCCESS && d == 0 && h == 32);
    assert(query(ACLSOLVER_C_32F, 2) == ACLSOLVER_STATUS_SUCCESS && d == 32 && h == 0);
    assert(query(ACLSOLVER_C_32F, INT64_MAX) == ACLSOLVER_STATUS_INVALID_VALUE && d == 32 && h == 0);
    assert(query(ACLSOLVER_R_32F, INT64_C(1) << 34) == ACLSOLVER_STATUS_SUCCESS && d == 16 && h == 0);
    assert(syncedStream == nullptr);
    g_attr.location.type = ACL_MEM_LOCATION_TYPE_DEVICE;
    int info = 42;
    float a[6]{}, scratch[4]{};
    auto run = [&](void* work, size_t bytes) {
        return aclsolverDnXtrtri(&launches, upper, unit, 2, ACLSOLVER_R_32F, a, 3, work, bytes, nullptr, 0, &info);
    };
    pendingInfo = &info;
    assert(run(a + 1, d) == ACLSOLVER_STATUS_INVALID_VALUE && info == -7 && syncedStream == &launches);
    failSync = true;
    assert(run(scratch, d - 1) == ACLSOLVER_STATUS_EXECUTION_FAILED && info == -7);
    failSync = false;
    assert(run(scratch, d - 1) == ACLSOLVER_STATUS_INVALID_VALUE && info == -8);
    assert(launches == 0);
    assert(run(scratch, d) == ACLSOLVER_STATUS_SUCCESS && launches == 1);
    g_launch_error = 1;
    assert(run(scratch, d) == ACLSOLVER_STATUS_EXECUTION_FAILED && launches == 2);
}
"""
    )
    compile_and_run(tmp_path / "host", compiler, "-std=c++17", *includes, probe)


@pytest.fixture(scope="module")
def host_cases(host_build, tmp_path_factory):
    compiler, includes = host_build
    exe = tmp_path_factory.mktemp("xtrtri") / "host_cases"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-DNDEBUG",
            *includes,
            Path(__file__).with_name("xtrtri_host_cases.cpp"),
            "-o",
            exe,
        ],
        check=True,
        timeout=60,
    )
    return exe


@pytest.mark.parametrize(
    "case",
    [
        "real_lower",
        "complex_upper_unit",
        "singular",
        "empty",
        "info_alias",
        "invalid_info",
        "invalid_matrix",
        "invalid_workspace",
        "device_instead_of_host",
        "short_host",
        "sync_failure",
        "read_failure",
        "write_failure",
        "info_failure",
        "unknown_device_size_output",
        "unknown_host_size_output",
        "unknown_host_workspace",
        "null_host_workspace",
        "misaligned_host_workspace",
    ],
)
def test_xtrtri_host_paths(host_cases, case):
    subprocess.run([host_cases, case], check=True, timeout=30)
