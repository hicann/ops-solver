# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host tests: cpotrf InvertTilesVF diagonal reciprocal guards zero and subnormal diagonals."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
NATIVE_CPP = ROOT / "src" / "cpotrf" / "arch35" / "cholesky_native.cpp"

PREAMBLE = r"""
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>

namespace {
// Parallel instantiation asserting that no division ever receives an unscaled
// subnormal operand: FTZ device arithmetic flushes or overflows such quotients.
// Multiplication stays unchecked because the prescale itself multiplies the
// subnormal denominator by 0x1p24f before the division (2bca59e caliber).
struct FtzFloat {
    float val;
    FtzFloat(float v) : val(v) {}
    bool operator==(float rhs) const { return val == rhs; }
    bool operator!=(float rhs) const { return val != rhs; }
    FtzFloat operator*(float rhs) const { return FtzFloat(val * rhs); }
    FtzFloat operator/(const FtzFloat& rhs) const { return FtzFloat(checked(val, rhs.val) / rhs.val); }
    static float checked(float a, float b) {
        if (std::isfinite(a) && a != 0.0f && std::fabs(a) < 0x1p-126f) {
            std::printf("FAIL ftz_dividend: %a\n", a);
            std::abort();
        }
        if (std::isfinite(b) && b != 0.0f && std::fabs(b) < 0x1p-126f) {
            std::printf("FAIL ftz_divisor: %a\n", b);
            std::abort();
        }
        return a;
    }
};

inline float FtzFabs(const FtzFloat& v) { return std::fabs(v.val); }

inline FtzFloat operator/(float lhs, const FtzFloat& rhs) {
    FtzFloat::checked(lhs, rhs.val);
    return FtzFloat(lhs / rhs.val);
}
"""

DRIVER_TEMPLATE = r"""
}  // namespace

static int Check(float diagonal, const char* name) {
    const float got = CALL(diagonal);
    if (diagonal == 0.0f) {
        if (!std::isnan(got)) {
            std::printf("FAIL %s: zero diagonal must return NaN, got=%a\n", name, got);
            return 1;
        }
        return 0;
    }
    const double expD = 1.0 / static_cast<double>(diagonal);
    const float expF = static_cast<float>(expD);
    if (!std::isfinite(expF)) {
        // Quotients beyond FLT_MAX overflow to Inf regardless of the guard; the
        // prescale must only preserve the exact sign of the mathematical result.
        if (std::isnan(got) || !std::isinf(got) || std::signbit(got) != std::signbit(expF)) {
            std::printf("FAIL %s: d=%a got=%a exp=%a\n", name, diagonal, got, expF);
            return 1;
        }
        return 0;
    }
    if (!std::isfinite(got) || std::fabs(got - expF) > 1e-6f * std::fabs(expF) + 0x1p-149f) {
        std::printf("FAIL %s: d=%a got=%a exp=%a\n", name, diagonal, got, expF);
        return 1;
    }
    return 0;
}

int main() {
    int bad = 0;
    bad += Check(1.0f, "one");
    bad += Check(2.0f, "two");
    bad += Check(0.25f, "quarter");
    bad += Check(-3.5f, "negative");
    bad += Check(3.0e38f, "huge");
    bad += Check(0x1p-126f, "min-normal");
    bad += Check(0x1p-125f, "above-min-normal");
    bad += Check(5.0e-40f, "subnormal-mid");
    bad += Check(0x1p-127f, "subnormal-half");
    bad += Check(0x1p-149f, "true-min");
    bad += Check(-5.0e-40f, "negative-subnormal");
    bad += Check(std::numeric_limits<float>::denorm_min(), "denorm-min");
    bad += Check(0.0f, "zero");
    bad += Check(-0.0f, "negative-zero");
    if (bad != 0) {
        return 1;
    }
    std::printf("OK\n");
    return 0;
}
"""

FTZ_DRIVER = DRIVER_TEMPLATE.replace("CALL(diagonal)", "InverseDiagonalReciprocalFtz(FtzFloat(diagonal)).val")
PLAIN_DRIVER = DRIVER_TEMPLATE.replace("CALL(diagonal)", "InverseDiagonalReciprocal(diagonal)")


def _extract_reciprocal() -> str:
    text = NATIVE_CPP.read_text(encoding="utf-8")
    signature = "inline float InverseDiagonalReciprocal(float diagonal)"
    start = text.index(signature)
    brace_open = text.index("{", start)
    depth = 0
    for idx in range(brace_open, len(text)):
        depth += (text[idx] == "{") - (text[idx] == "}")
        if depth == 0:
            return text[start:idx + 1] + "\n"
    raise AssertionError("unterminated InverseDiagonalReciprocal block")


def _build_ftz_source() -> str:
    source = (
        _extract_reciprocal()
        .replace("InverseDiagonalReciprocal(", "InverseDiagonalReciprocalFtz(")
        .replace("fabsf(", "FtzFabs(")
    )
    return re.sub(r"\bfloat\b", "FtzFloat", source)


def _compile_and_run(source, optimization, tmp_path, name):
    compiler = shutil.which("g++") or shutil.which("clang++") or shutil.which("c++")
    if compiler is None:
        pytest.skip("a C++17 host compiler is required")
    driver = tmp_path / f"{name}.cpp"
    driver.write_text(source, encoding="utf-8")
    binary = tmp_path / name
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


@pytest.mark.parametrize("optimization", ["-O0", "-O2"])
def test_inverse_diagonal_reciprocal_guards_zero_and_subnormal(tmp_path, optimization):
    """Zero diagonals return NaN and subnormal denominators stay scaled and finite."""
    tag = optimization.strip("-")
    _compile_and_run(PREAMBLE + _extract_reciprocal() + PLAIN_DRIVER, optimization, tmp_path, f"cpotrf_recip_{tag}")
    _compile_and_run(PREAMBLE + _build_ftz_source() + FTZ_DRIVER, optimization, tmp_path, f"cpotrf_recip_ftz_{tag}")


def test_load_inverse_diagonal_routes_through_guard():
    """InvertTilesVF's diagonal load must delegate to the guarded reciprocal."""
    text = NATIVE_CPP.read_text(encoding="utf-8")
    start = text.index("void LoadInverseDiagonal(")
    end = text.index("\n}\n", start)
    body = text[start:end]
    assert "InverseDiagonalReciprocal(" in body
    assert not re.search(r"1\.0f\s*/\s*d\[", body)
