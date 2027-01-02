# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host C++17 regression tests for Cheevj SolveTinyHermitian linear pivot cutoff."""

from pathlib import Path
import shutil
import subprocess

import pytest

from cheevj_host_source import complete_function

ROOT = Path(__file__).resolve().parents[3]
HPP = ROOT / "src/cheevj/arch22/kernel/jacobi.hpp"
HELPERS = ROOT / "src/cheevj/arch22/kernel/jacobi_local_helpers.inc"

DRIVER_HEAD = r"""
#include <cassert>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>
#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#endif

namespace {
constexpr uint32_t QNAN_BITS = 0x7fc00000U;
constexpr uint32_t SNAN_BITS = (0x7f800000U | 1U);

struct Complex32 {
    float real;
    float imag;
};

inline float BitsToFloat(uint32_t bits)
{
    union {
        uint32_t b;
        float f;
    } raw{bits};
    return raw.f;
}

inline uint32_t FloatToBits(float f)
{
    union {
        float f;
        uint32_t b;
    } raw{f};
    return raw.b;
}

inline Complex32 MakeComplex(float r, float i) { return {r, i}; }
inline Complex32 ComplexConj(Complex32 z) { return {z.real, -z.imag}; }
inline float AbsFloat(float value) { return value >= 0.0f ? value : -value; }
inline float MaxFloat(float lhs, float rhs) { return lhs > rhs ? lhs : rhs; }
inline float SqrtApprox(float value) { return value > 0.0f ? std::sqrt(value) : 0.0f; }
inline bool IsLowerMode(int uplo) { return uplo == 0; }

template <typename T>
struct LocalTensor {
    T* data = nullptr;
    T GetValue(int idx) const { return data[idx]; }
    void SetValue(int idx, T val) const { data[idx] = val; }
};

inline Complex32 GetInputComplex(LocalTensor<float> buf, int row, int col, int n)
{
    const int idx = (col * n + row) * 2;
    return {buf.GetValue(idx), buf.GetValue(idx + 1)};
}

inline void SetOutputComplex(LocalTensor<float> buf, int row, int col, int n, Complex32 v)
{
    const int idx = (col * n + row) * 2;
    buf.SetValue(idx, v.real);
    buf.SetValue(idx + 1, v.imag);
}

inline void WriteTinyIdentity(LocalTensor<float> outLocal, int n)
{
    for (int i = 0; i < n * n * 2; ++i) outLocal.SetValue(i, 0.0f);
    SetOutputComplex(outLocal, 0, 0, n, {1.0f, 0.0f});
    SetOutputComplex(outLocal, 1, 1, n, {1.0f, 0.0f});
}

inline void WriteTinySwap(LocalTensor<float> outLocal, int n)
{
    for (int i = 0; i < n * n * 2; ++i) outLocal.SetValue(i, 0.0f);
    SetOutputComplex(outLocal, 1, 0, n, {1.0f, 0.0f});
    SetOutputComplex(outLocal, 0, 1, n, {1.0f, 0.0f});
}
"""

DRIVER_TAIL = r"""
}  // namespace

static void CheckClose(float actual, float expected, float relTol)
{
    assert(std::isfinite(actual));
    assert(std::fabs(actual / expected - 1.0f) <= relTol);
}

static void CheckOffDiagZeroDiag(float absB, int uplo)
{
    float inBuf[8] = {0.0f, 0.0f, absB, 0.0f, absB, 0.0f, 0.0f, 0.0f};
    float outBuf[8]{};
    float wBuf[2]{};
    SolveTinyHermitian({inBuf}, {outBuf}, {wBuf}, 2, true, uplo);
    CheckClose(wBuf[0], -absB, 1e-5f);
    CheckClose(wBuf[1], absB, 1e-5f);
    const float invSqrt2 = 1.0f / std::sqrt(2.0f);
    CheckClose(std::fabs(outBuf[0]), invSqrt2, 1e-5f);
    CheckClose(std::fabs(outBuf[2]), invSqrt2, 1e-5f);
    CheckClose(std::fabs(outBuf[4]), invSqrt2, 1e-5f);
    CheckClose(std::fabs(outBuf[6]), invSqrt2, 1e-5f);
}

static void RunSuite()
{
    CheckOffDiagZeroDiag(1.0e-11f, 0);
    CheckOffDiagZeroDiag(1.0e-11f, 1);
    CheckOffDiagZeroDiag(1.0e-19f, 0);
    CheckOffDiagZeroDiag(2.0e19f, 0);

    {
        float inBuf[8] = {1.0e-11f, 0.0f, 1.0e-11f, 0.0f, 1.0e-11f, 0.0f, -1.0e-11f, 0.0f};
        float outBuf[8]{};
        float wBuf[2]{};
        SolveTinyHermitian({inBuf}, {outBuf}, {wBuf}, 2, false, 0);
        const float expected = std::sqrt(2.0f) * 1.0e-11f;
        CheckClose(wBuf[0], -expected, 1e-5f);
        CheckClose(wBuf[1], expected, 1e-5f);
    }

    {
        const float abovePivot = std::nextafter(CHEEVJ_MIN_PIVOT, 1.0f);
        CheckOffDiagZeroDiag(abovePivot, 0);
        CheckOffDiagZeroDiag(abovePivot, 1);
    }

    {
        float inBuf[8] = {0.0f, 0.0f, CHEEVJ_MIN_PIVOT, 0.0f, CHEEVJ_MIN_PIVOT, 0.0f, 0.0f, 0.0f};
        float outBuf[8]{};
        float wBuf[2]{};
        SolveTinyHermitian({inBuf}, {outBuf}, {wBuf}, 2, true, 0);
        assert(wBuf[0] == 0.0f && wBuf[1] == 0.0f);
        assert(outBuf[0] == 1.0f && outBuf[6] == 1.0f);
        assert(outBuf[2] == 0.0f && outBuf[4] == 0.0f);
    }

    {
        float inBuf[8] = {3.0f, 0.0f, CHEEVJ_MIN_PIVOT, 0.0f, CHEEVJ_MIN_PIVOT, 0.0f, 1.0f, 0.0f};
        float outBuf[8]{};
        float wBuf[2]{};
        SolveTinyHermitian({inBuf}, {outBuf}, {wBuf}, 2, true, 0);
        assert(wBuf[0] == 1.0f && wBuf[1] == 3.0f);
        assert(outBuf[2] == 1.0f && outBuf[4] == 1.0f);
    }

    {
        float inBuf[8] = {3.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f};
        float outBuf[8]{};
        float wBuf[2]{};
        SolveTinyHermitian({inBuf}, {outBuf}, {wBuf}, 2, true, 0);
        assert(wBuf[0] == 1.0f && wBuf[1] == 3.0f);
        assert(outBuf[2] == 1.0f && outBuf[4] == 1.0f);
    }

    for (uint32_t badBits : {QNAN_BITS, SNAN_BITS})
    {
        const float bad = BitsToFloat(badBits);
        float inBuf[8] = {1.0f, 0.0f, bad, 0.0f, bad, 0.0f, 2.0f, 0.0f};
        float outBuf[8]{};
        float wBuf[2]{};
        SolveTinyHermitian({inBuf}, {outBuf}, {wBuf}, 2, true, 0);
        assert(std::isnan(wBuf[0]) && std::isnan(wBuf[1]));
        assert((FloatToBits(wBuf[0]) & 0x00400000U) != 0U);
        assert((FloatToBits(wBuf[1]) & 0x00400000U) != 0U);
        assert(std::isnan(outBuf[0]) && std::isnan(outBuf[4]));
    }
}

int main()
{
    RunSuite();
#if defined(__x86_64__) || defined(_M_X64)
    const unsigned int saved = _mm_getcsr();
    _mm_setcsr(saved | 0x8040U);
    volatile float probe = BitsToFloat(0x00600000U);
    volatile float zero = 0.0f;
    assert((probe + zero) == 0.0f);
    RunSuite();
    _mm_setcsr(saved);
#endif
    return 0;
}
"""


def _extract_min_pivot_decl():
    for line in HPP.read_text(encoding="utf-8").splitlines():
        if line.strip().startswith("constexpr float CHEEVJ_MIN_PIVOT ="):
            return line.strip()
    raise AssertionError("CHEEVJ_MIN_PIVOT definition not found in jacobi.hpp")


def _build_host_source():
    hpp = HPP.read_text(encoding="utf-8")
    helpers = HELPERS.read_text(encoding="utf-8")
    funcs = [
        complete_function(
            hpp, "__aicore__ inline float ComputeComplexMagnitude(float real, float imag)"
        ),
        complete_function(helpers, "__aicore__ inline void SolveTinyDiagonal("),
        complete_function(helpers, "__aicore__ inline void WriteTinyEigenvector("),
        complete_function(helpers, "__aicore__ inline void WriteTinyEigenvectors("),
        complete_function(helpers, "__aicore__ inline void SolveTinyHermitian("),
    ]
    return _extract_min_pivot_decl() + "\n\n" + "\n\n".join(funcs).replace("__aicore__ ", "")


@pytest.mark.parametrize("opt_flag", ("-O0", "-O2"))
def test_cheevj_tiny_hermitian_host(tmp_path, opt_flag):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        pytest.skip("C++17 host compiler required")
    src = tmp_path / "check_tiny_herm.cpp"
    exe = tmp_path / "check_tiny_herm"
    src.write_text(DRIVER_HEAD + _build_host_source() + DRIVER_TAIL, encoding="utf-8")
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            opt_flag,
            "-Wall",
            "-Wextra",
            "-Werror",
            str(src),
            "-o",
            str(exe),
        ],
        check=True,
    )
    subprocess.run([str(exe)], check=True)
