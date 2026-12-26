# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host C++17 regression tests for SmallInverse::InverseTwo off-diagonal scaling."""

from pathlib import Path
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[3]
HPP = ROOT / "src/utils/kernel/real_lu_small_inverse.hpp"


def _extract_block(text, signature):
    start = text.index(signature)
    brace_open = text.index("{", start)
    depth = 0
    for idx in range(brace_open, len(text)):
        ch = text[idx]
        depth += (ch == "{") - (ch == "}")
        if depth == 0:
            return text[start:idx + 1]
    raise AssertionError(f"unterminated block for {signature}")


def _build_host_source():
    text = HPP.read_text(encoding="utf-8")
    helper = _extract_block(text, "__aicore__ inline void SelectSafeOffDiagFallback(")
    fn = _extract_block(text, "__aicore__ inline void SmallInverse::InverseTwo()")
    return (helper + "\n\n" + fn).replace("__aicore__ ", "")


DRIVER_HEAD = r"""
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

namespace {
enum class CMPMODE { LT, LE, GT, GE, NE, EQ };
enum class SELMODE { VSEL_TENSOR_TENSOR_MODE };
enum PipeId { PIPE_V };

template <typename T>
struct LocalTensor {
    T* ptr = nullptr;
    LocalTensor() = default;
    explicit LocalTensor(T* p) : ptr(p) {}
    LocalTensor<T> operator[](int offset) const { return LocalTensor<T>(ptr + offset); }
};

template <PipeId>
inline void PipeBarrier() {}

inline void Abs(LocalTensor<float> dst, LocalTensor<float> src, int n) {
    for (int i = 0; i < n; ++i) dst.ptr[i] = std::fabs(src.ptr[i]);
}

inline void Compare(LocalTensor<uint8_t> mask, LocalTensor<float> a, LocalTensor<float> b, CMPMODE mode, int n) {
    for (int i = 0; i < n; ++i) {
        bool r = false;
        if (mode == CMPMODE::LT) r = a.ptr[i] < b.ptr[i];
        else if (mode == CMPMODE::GE) r = a.ptr[i] >= b.ptr[i];
        else if (mode == CMPMODE::NE) r = a.ptr[i] != b.ptr[i];
        else if (mode == CMPMODE::EQ) r = a.ptr[i] == b.ptr[i];
        mask.ptr[i] = r ? 1u : 0u;
    }
}

inline void CompareScalar(LocalTensor<uint8_t> mask, LocalTensor<float> a, float val, CMPMODE mode, int n) {
    for (int i = 0; i < n; ++i) {
        bool r = false;
        if (mode == CMPMODE::LT) r = a.ptr[i] < val;
        else if (mode == CMPMODE::LE) r = a.ptr[i] <= val;
        else if (mode == CMPMODE::GT) r = a.ptr[i] > val;
        else if (mode == CMPMODE::GE) r = a.ptr[i] >= val;
        else if (mode == CMPMODE::NE) r = a.ptr[i] != val;
        else if (mode == CMPMODE::EQ) r = a.ptr[i] == val;
        mask.ptr[i] = r ? 1u : 0u;
    }
}

inline void Select(LocalTensor<float> dst, LocalTensor<uint8_t> mask, LocalTensor<float> t, LocalTensor<float> f,
                   SELMODE, int n) {
    for (int i = 0; i < n; ++i) dst.ptr[i] = mask.ptr[i] ? t.ptr[i] : f.ptr[i];
}

inline void Mul(LocalTensor<float> dst, LocalTensor<float> a, LocalTensor<float> b, int n) {
    for (int i = 0; i < n; ++i) dst.ptr[i] = a.ptr[i] * b.ptr[i];
}

inline void Muls(LocalTensor<float> dst, LocalTensor<float> a, float val, int n) {
    for (int i = 0; i < n; ++i) dst.ptr[i] = a.ptr[i] * val;
}

inline void Sub(LocalTensor<float> dst, LocalTensor<float> a, LocalTensor<float> b, int n) {
    for (int i = 0; i < n; ++i) dst.ptr[i] = a.ptr[i] - b.ptr[i];
}

inline void Adds(LocalTensor<float> dst, LocalTensor<float> a, float val, int n) {
    for (int i = 0; i < n; ++i) dst.ptr[i] = a.ptr[i] + val;
}

struct SmallInverse {
    int n = 2;
    int lanes = 16;
    std::vector<float> luBuf, xBuf, tmpBuf, rawBuf, pivBuf;
    std::vector<uint8_t> maskBuf;
    LocalTensor<float> lu, x, tmp, raw, piv;
    LocalTensor<uint8_t> mask;

    SmallInverse()
        : luBuf(4 * lanes, 0.0f),
          xBuf(4 * lanes, 0.0f),
          tmpBuf(5 * lanes, 0.0f),
          rawBuf(8 * lanes, 0.0f),
          pivBuf(2 * lanes, 1.0f),
          maskBuf(2 * lanes, 0),
          lu(luBuf.data()),
          x(xBuf.data()),
          tmp(tmpBuf.data()),
          raw(rawBuf.data()),
          piv(pivBuf.data()),
          mask(maskBuf.data()) {}

    LocalTensor<float> L(int r, int c) { return lu[(r * 2 + c) * lanes]; }
    LocalTensor<float> X(int r, int c) { return x[(r * 2 + c) * lanes]; }

    void ReciprocalPair() {
        for (int i = 0; i < lanes; ++i) {
            X(0, 0).ptr[i] = 1.0f / L(0, 0).ptr[i];
            X(1, 1).ptr[i] = 1.0f / L(1, 1).ptr[i];
        }
    }

    inline void InverseTwo();
};
"""

DRIVER_TAIL = r"""
}  // namespace

struct Case {
    const char* name;
    float u00, u01, l10, u11, piv;
    bool expectInfX01;
};

int main() {
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const Case cases[16] = {
        {"normal_p1", 2.0f, 3.0f, 0.5f, 4.0f, 1.0f, false},
        {"normal_p2", 2.0f, 3.0f, 0.5f, 4.0f, 2.0f, false},
        {"ovf_a_l", 1.0e-20f, 1.0e20f, 0.5f, 1.0e20f, 1.0f, false},
        {"ovf_b_l", 1.0e20f, 1.0e20f, 0.5f, 1.0e-20f, 1.0f, false},
        {"ovf_a_0", 1.0e-20f, 1.0e20f, 0.0f, 1.0e20f, 1.0f, false},
        {"ovf_b_0", 1.0e20f, 1.0e20f, 0.0f, 1.0e-20f, 1.0f, false},
        {"udf_a_0", 1.0e25f, 1.0e-25f, 0.0f, 1.0e-25f, 1.0f, false},
        {"udf_b_0", 1.0e-25f, 1.0e-25f, 0.0f, 1.0e25f, 1.0f, false},
        {"udf_a_l", 1.0e25f, 1.0e-25f, 0.25f, 1.0e-25f, 1.0f, false},
        {"zero_l10_inf_x01", 1.0e-25f, 1.0e25f, 0.0f, 1.0e-25f, 1.0f, true},
        {"zero_u01", 2.0f, 0.0f, 0.5f, 4.0f, 1.0f, false},
        {"neg_signs", -2.0f, 3.0f, -0.5f, -4.0f, 1.0f, false},
        {"nan_u01", 2.0f, qnan, 0.5f, 4.0f, 1.0f, false},
        {"boundary_finite", 3.81e-38f, 4.0061096e-37f, 0.0f, 3.09e-38f, 1.0f, false},
        {"subnormal_raw_alt_ovf", 0x1.cp127f, 2.625f, 0.0f, 0x1p-127f, 1.0f, false},
        {"pad_3", 4.0f, -1.0f, 0.25f, 2.0f, 2.0f, false},
    };

    SmallInverse inv;
    for (int i = 0; i < 16; ++i) {
        inv.L(0, 0).ptr[i] = cases[i].u00;
        inv.L(0, 1).ptr[i] = cases[i].u01;
        inv.L(1, 0).ptr[i] = cases[i].l10;
        inv.L(1, 1).ptr[i] = cases[i].u11;
        inv.piv.ptr[i] = cases[i].piv;
    }

    inv.InverseTwo();

    int failures = 0;
    for (int i = 0; i < 16; ++i) {
        const auto& c = cases[i];
        float g00 = inv.X(0, 0).ptr[i], g01 = inv.X(0, 1).ptr[i];
        float g10 = inv.X(1, 0).ptr[i], g11 = inv.X(1, 1).ptr[i];
        if (std::isnan(c.u01)) {
            if (!std::isnan(g01)) {
                std::printf("FAIL %s: expected NaN g01=%g\n", c.name, g01);
                ++failures;
            }
            continue;
        }
        if (c.expectInfX01) {
            if (!std::isfinite(g00) || std::fabs(g00 - 1.0e25f) > 1.0e20f || !std::isinf(g01)) {
                std::printf("FAIL %s: g00=%g g01=%g\n", c.name, g00, g01);
                ++failures;
            }
            continue;
        }
        long double a00 = 1.0L / c.u00;
        long double a11 = 1.0L / c.u11;
        long double a01 = -(static_cast<long double>(c.u01) * a00 * a11);
        long double a10 = -(static_cast<long double>(c.l10) * a11);
        if (c.l10 != 0.0f) a00 -= a01 * c.l10;
        if (c.piv == 2.0f) {
            std::swap(a00, a01);
            std::swap(a10, a11);
        }
        auto check = [&](float got, long double exp, const char* elem) {
            if (!std::isfinite(got)) {
                std::printf("FAIL %s.%s: non-finite=%g\n", c.name, elem, got);
                ++failures;
                return;
            }
            long double tol = 1e-4L * std::fabs(exp) + 1e-36L;
            if (std::fabs(static_cast<long double>(got) - exp) > tol) {
                std::printf("FAIL %s.%s: got=%g exp=%Lg\n", c.name, elem, got, exp);
                ++failures;
            }
        };
        check(g00, a00, "x00");
        check(g01, a01, "x01");
        check(g10, a10, "x10");
        check(g11, a11, "x11");
    }
    return failures == 0 ? 0 : 1;
}
"""


@pytest.mark.parametrize("optimization", ("-O0", "-O2"))
def test_sgetri_batched_small_inv2_scale(optimization, tmp_path):
    compiler = shutil.which("clang++") or shutil.which("g++") or shutil.which("c++")
    if compiler is None:
        pytest.skip("a C++17 host compiler is required")

    driver = tmp_path / "driver.cpp"
    driver.write_text(DRIVER_HEAD + _build_host_source() + DRIVER_TAIL, encoding="utf-8")
    binary = tmp_path / "small_inv2_scale_test"

    compiled = subprocess.run(
        [compiler, "-std=c++17", optimization, str(driver), "-o", str(binary)],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert compiled.returncode == 0, compiled.stdout + compiled.stderr

    run = subprocess.run([str(binary)], capture_output=True, text=True, check=False, timeout=120)
    assert run.returncode == 0, run.stdout + run.stderr
