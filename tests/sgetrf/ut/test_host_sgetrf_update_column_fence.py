# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host tests: RealLuKernel::UpdateColumn emits V_S fence after vector Axpy."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
REAL_LU_HPP = ROOT / "src" / "utils" / "kernel" / "real_lu.hpp"

PREAMBLE = r"""#include <cassert>
#include <cmath>
#include <cstdint>
#include <vector>

#define __aicore__

constexpr float MIN_NORMAL_FLOAT = 0x1p-126f;

enum class HardEvent { S_V, V_S };

struct PendingAxpy {
    bool active = false;
    float* dst = nullptr;
    const float* src = nullptr;
    float alpha = 0.0f;
    int count = 0;
};

inline PendingAxpy g_pending{};
inline std::vector<const char*> g_trace;
inline std::vector<int> g_scalarWrites;

inline void CommitPendingAxpy() {
    if (!g_pending.active) {
        return;
    }
    for (int i = 0; i < g_pending.count; ++i) {
        g_pending.dst[i] += g_pending.alpha * g_pending.src[i];
    }
    g_pending.active = false;
}

template <HardEvent E>
inline void Fence() {
    if constexpr (E == HardEvent::S_V) {
        g_trace.push_back("S_V");
    } else {
        g_trace.push_back("V_S");
        CommitPendingAxpy();
    }
}

template <typename T>
struct LocalTensor {
    T* ptr = nullptr;
    LocalTensor operator[](int off) const { return {ptr + off}; }
    T GetValue(int i) const { return ptr[i]; }
    void SetValue(int i, T v) {
        // Writing on PIPE_S while a PIPE_V Axpy is still in flight is a WAW hazard.
        assert(!g_pending.active);
        g_scalarWrites.push_back(i);
        ptr[i] = v;
    }
};

inline void Axpy(LocalTensor<float> dst, LocalTensor<float> src, float alpha, int count) {
    g_trace.push_back("AXPY");
    g_pending = {true, dst.ptr, src.ptr, alpha, count};
}
"""

DRIVER = r"""
int main() {
    // 1. Normal vector Axpy path must emit V_S before restoring saved[start..k] and returning.
    {
        g_trace.clear();
        g_pending = {};
        std::vector<float> dst = {10.0f, 20.0f, 30.0f, 40.0f, 50.0f, 60.0f, 70.0f, 80.0f};
        std::vector<float> col = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
        UpdateColumn({dst.data()}, {col.data()}, 2, 8, 2.0f);
        assert(!g_pending.active);
        assert(g_trace.size() == 3);
        assert(std::string_view(g_trace[0]) == "S_V");
        assert(std::string_view(g_trace[1]) == "AXPY");
        assert(std::string_view(g_trace[2]) == "V_S");
        assert(dst[0] == 10.0f && dst[1] == 20.0f && dst[2] == 30.0f);
        assert(dst[3] == 32.0f && dst[4] == 40.0f && dst[7] == 64.0f);
    }

    // 2. Subnormal product scalar path preserves IEEE product and leaves dst[start..k] untouched.
    {
        g_trace.clear();
        g_scalarWrites.clear();
        g_pending = {};
        // All nonzero products are strictly below the smallest normal FP32 value.
        const float s = 0x1p-126f;
        std::vector<float> dst = {1.0f, 2.0f, 3.0f, 2.0f * s, 4.0f * s, 2.0f * s, 4.0f * s, 2.0f * s};
        std::vector<float> col = {0.75f, 0.25f, 0.5f, 0.5f, 0.25f, 0.5f, 0.25f, 0.5f};
        UpdateColumn({dst.data()}, {col.data()}, 2, 8, s);
        assert(!g_pending.active);
        for (const char* event : g_trace) {
            assert(std::string_view(event) != "AXPY");
        }
        const std::vector<int> expectedWrites = {3, 4, 5, 6, 7};
        assert(g_scalarWrites == expectedWrites);
        assert(dst[0] == 1.0f && dst[1] == 2.0f && dst[2] == 3.0f);
        assert(dst[3] == 1.5f * s && dst[5] == 1.5f * s && dst[7] == 1.5f * s);
        assert(dst[4] == 3.75f * s && dst[6] == 3.75f * s);
    }
    return 0;
}
"""


def _slice_function(path: Path, signature_prefix: str) -> str:
    """Extract a top-level function definition by brace matching."""
    lines = path.read_text(encoding="utf-8").splitlines()
    out, depth, started = [], 0, False
    for line in lines:
        if not started and signature_prefix in line:
            started = True
        if started:
            out.append(line)
            depth += line.count("{") - line.count("}")
            if depth == 0 and "}" in line:
                break
    assert out and depth == 0, f"Failed to slice {signature_prefix}"
    return "\n".join(out) + "\n"


def test_update_column_emits_vs_fence_after_axpy(tmp_path):
    """Verify UpdateColumn emits HardEvent::V_S after vector Axpy before PIPE_S writes."""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ required for UpdateColumn fence test")
    fn = _slice_function(REAL_LU_HPP, "void UpdateColumn(")
    src = tmp_path / "update_column_fence.cpp"
    exe = tmp_path / "update_column_fence"
    src.write_text(
        "#include <string_view>\n" + PREAMBLE + fn + DRIVER,
        encoding="utf-8",
    )
    subprocess.run([compiler, "-std=c++17", "-O2", str(src), "-o", str(exe)], check=True)
    subprocess.run([str(exe)], check=True)
