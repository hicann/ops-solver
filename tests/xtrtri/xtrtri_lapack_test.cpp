/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "solver_test/device.h"
#include "solver_test/framework.h"
#include "solver_test/lapack_reference.h"
#include "solver_test/lu_checks.h"

// LP64 LAPACK. The last two arguments are the Fortran lengths of UPLO and DIAG.
static_assert(sizeof(int) == 4);
extern "C"
{
    void strtri_(const char*, const char*, int*, float*, int*, int*, size_t, size_t);
    void dtrtri_(const char*, const char*, int*, double*, int*, int*, size_t, size_t);
    void ctrtri_(const char*, const char*, int*, std::complex<float>*, int*, int*, size_t, size_t);
    void ztrtri_(const char*, const char*, int*, std::complex<double>*, int*, int*, size_t, size_t);
}

namespace
{
using namespace solver_test;
using namespace solver_test::device;
using ::testing::Test;

struct TrtriCase
{
    char type;
    char uplo;
    int n;
    std::string variant;
    int sample;

    int Lda() const { return n + (sample % 2 == 0 ? 5 : 0); }
    int Seed() const { return 202612 + 11 * n + 151 * type + uplo + sample * 797; }
    bool Unit() const { return variant == "Unit"; }
    bool InTriangle(int i, int j) const { return i < n && (uplo == 'U' ? i <= j : i >= j); }
    bool Stored(int i, int j) const { return InTriangle(i, j) && !(i == j && Unit()); }
    std::string Name() const
    {
        return std::string(1, type) + "_" + uplo + "_" + variant + "_N" + std::to_string(n) + "_S" +
               std::to_string(sample);
    }
};

void PrintTo(const TrtriCase& m, std::ostream* os) { *os << m.Name(); }

void RecordMetric(const std::string& key, double value)
{
    std::ostringstream stream;
    stream << std::setprecision(std::numeric_limits<double>::max_digits10) << value;
    Test::RecordProperty(key, stream.str());
}

template <class T>
std::vector<T> GenerateTriangle(const TrtriCase& m)
{
    // Leave an obvious sentinel in the unused triangle, padding and implicit unit diagonal.
    std::vector<T> a(m.Lda() * m.n, T(-91));
    Rng rng(m.Seed());
    const T scale(std::max(3.0, 2.0 * std::sqrt(m.n)));
    for (int j = 0; j < m.n; ++j)
    {
        for (int i = 0; i < m.n; ++i)
        {
            if (m.Stored(i, j))
            {
                a[i + j * m.Lda()] = rng.Next<T>() / scale + T(i == j ? 2 : 0);
            }
        }
    }
    if (m.variant == "Singular")
    {
        a[(m.n / 2) * (m.Lda() + 1)] = T{};
    }
    return a;
}

template <class T>
void CheckInverse(const TrtriCase& m, const std::vector<T>& a, const std::vector<T>& inverse, const char* key)
{
    using P = PromotedT<T>;
    const int n = m.n;
    std::vector<P> left(n * n);
    std::vector<P> right(n * n);
    std::vector<P> error(n * n);
    for (int j = 0; j < n; ++j)
    {
        for (int i = 0; i < n; ++i)
        {
            if (m.InTriangle(i, j))
            {
                left[i + j * n] = m.Stored(i, j) ? P(a[i + j * m.Lda()]) : P(1);
                right[i + j * n] = m.Stored(i, j) ? P(inverse[i + j * m.Lda()]) : P(1);
            }
        }
    }
    for (int j = 0; j < n; ++j)
    {
        for (int i = 0; i < n; ++i)
        {
            if (!m.InTriangle(i, j))
            {
                continue;
            }
            P sum{};
            for (int k = std::min(i, j); k <= std::max(i, j); ++k)
            {
                sum += left[i + k * n] * right[k + j * n];
            }
            error[i + j * n] = sum - P(i == j);
        }
    }
    // Normalize ||A * inv(A) - I||_1 and apply the framework's LAPACK acceptance threshold.
    ASSERT_TRUE(AllFinite(error));
    const double scale = OneNorm(left, n, n, n) * OneNorm(right, n, n, n);
    ASSERT_TRUE(std::isfinite(scale));
    ASSERT_GT(scale, 0.0);
    const double eps = std::numeric_limits<typename TypeTraits<T>::Real>::epsilon();
    const double residual = OneNorm(error, n, n, n) / (n * eps * scale);
    RecordMetric(key, residual);
    EXPECT_LT(residual, checks::kLuResidualThreshold) << key;
}

template <class T>
void CheckOutput(const TrtriCase& m, const std::vector<T>& a, const std::vector<T>& out, const std::vector<T>& ref)
{
    ASSERT_TRUE(AllFinite(out));
    ASSERT_TRUE(AllFinite(ref));
    double diff = 0.0;
    double scale = 0.0;
    for (int j = 0; j < m.n; ++j)
    {
        for (int i = 0; i < m.Lda(); ++i)
        {
            const int p = i + j * m.Lda();
            if (!m.Stored(i, j))
            {
                ASSERT_EQ(out[p], a[p]) << i << ", " << j;
            }
            else
            {
                diff = std::max(diff, std::abs(PromotedT<T>(out[p]) - PromotedT<T>(ref[p])));
                scale = std::max(scale, std::abs(PromotedT<T>(ref[p])));
            }
        }
    }
    // A singular input has no inverse. Only info and the guard regions are checked.
    if (m.variant == "Singular")
    {
        return;
    }
    const double rel = diff / std::max(1.0, scale);
    const double nEps = m.n * std::numeric_limits<typename TypeTraits<T>::Real>::epsilon();
    RecordMetric("max_scaled_difference", rel);
    RecordMetric("difference_in_n_eps", rel / nEps);
    EXPECT_LE(rel, 64 * nEps);
    CheckInverse(m, a, out, "acl_residual");
    CheckInverse(m, a, ref, "lapack_residual");
}

template <class T, class Lapack>
void RunTrtri(const TrtriCase& m, aclsolverDataType_t type, Lapack lapack)
{
    const auto a = GenerateTriangle<T>(m);
    auto ref = a;
    int n = m.n;
    int lda = m.Lda();
    const char diagonal = m.Unit() ? 'U' : 'N';
    int expected = -1;
    lapack(&m.uplo, &diagonal, &n, ref.data(), &lda, &expected, 1, 1);
    Test::RecordProperty("lapack_info", expected);
    ASSERT_EQ(expected, m.variant == "Singular" ? m.n / 2 + 1 : 0);

    const auto uplo = m.uplo == 'U' ? ACLSOLVER_FILL_MODE_UPPER : ACLSOLVER_FILL_MODE_LOWER;
    const auto diag = m.Unit() ? ACLSOLVER_DIAG_UNIT : ACLSOLVER_DIAG_NON_UNIT;
    Session session(DeviceIdFromEnvironment());
    Buffer matrix(a.size() * sizeof(T));
    Buffer info(sizeof(int));
    UploadVector(matrix, a);
    UploadVector(info, std::vector<int>{-1});
    size_t devBytes = 0;
    size_t hostBytes = 0;
    ASSERT_EQ(
        aclsolverDnXtrtri_bufferSize(session.Handle(), uplo, diag, n, type, matrix.Get(), lda, &devBytes, &hostBytes),
        ACLSOLVER_STATUS_SUCCESS);
    const size_t matrixBytes = sizeof(T) * n * n;
    constexpr bool onHost = sizeof(typename TypeTraits<T>::Real) == sizeof(double);
    ASSERT_EQ(devBytes, onHost ? 0U : matrixBytes);
    ASSERT_EQ(hostBytes, onHost ? matrixBytes : 0U);
    Buffer work(devBytes);
    std::vector<double> host((hostBytes + sizeof(double) - 1) / sizeof(double));
    ASSERT_EQ(aclsolverDnXtrtri(session.Handle(), uplo, diag, n, type, matrix.Get(), lda, work.Get(), devBytes,
                                host.data(), hostBytes, info.As<int>()),
              ACLSOLVER_STATUS_SUCCESS);
    session.Synchronize();
    const int result = DownloadVector<int>(info, 1).front();
    Test::RecordProperty("dtype", TypeTraits<T>::kName);
    Test::RecordProperty("acl_info", result);
    Test::RecordProperty("workspace_device_bytes", std::to_string(devBytes));
    Test::RecordProperty("workspace_host_bytes", std::to_string(hostBytes));
    ASSERT_EQ(result, expected);
    CheckOutput(m, a, DownloadVector<T>(matrix, a.size()), ref);
}

class TrtriLapack : public ::testing::TestWithParam<TrtriCase>
{
};

TEST_P(TrtriLapack, Compare)
{
    const auto& m = GetParam();
    RecordProperty("lapack", reference::GetLapackVersion().ToString());
    RecordProperty("routine", m.Name());
    RecordProperty("seed", m.Seed());
    RecordProperty("lda", m.Lda());
    switch (m.type)
    {
        case 'S':
            RunTrtri<float>(m, ACLSOLVER_R_32F, strtri_);
            break;
        case 'D':
            RunTrtri<double>(m, ACLSOLVER_R_64F, dtrtri_);
            break;
        case 'C':
            RunTrtri<std::complex<float>>(m, ACLSOLVER_C_32F, ctrtri_);
            break;
        case 'Z':
            RunTrtri<std::complex<double>>(m, ACLSOLVER_C_64F, ztrtri_);
            break;
        default:
            FAIL() << "Invalid TRTRI type " << m.type;
    }
}

std::vector<TrtriCase> TrtriCases()
{
    std::vector<TrtriCase> cases;
    for (char type : {'S', 'D', 'C', 'Z'})
    {
        for (char uplo : {'L', 'U'})
        {
            for (int n : {1, 2, 5, 17, 33, 65, 129, 257})
            {
                for (auto variant : {"NonUnit", "Unit"})
                {
                    cases.push_back({type, uplo, n, variant, 0});
                    cases.push_back({type, uplo, n, variant, 1});
                }
                cases.push_back({type, uplo, n, "Singular", 0});
            }
        }
    }
    return cases;
}

std::string CaseName(const ::testing::TestParamInfo<TrtriCase>& p) { return p.param.Name(); }

#include "st/xtrtri_cases.inc"

INSTANTIATE_TEST_SUITE_P(Reference, TrtriLapack, ::testing::ValuesIn(TrtriCases()), CaseName);
}  // namespace
