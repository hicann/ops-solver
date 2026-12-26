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
#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

#include "solver_test/device.h"

namespace
{
using namespace solver_test::device;
constexpr auto kSuccess = ACLSOLVER_STATUS_SUCCESS;
constexpr auto kLower = ACLSOLVER_FILL_MODE_LOWER;
constexpr auto kUpper = ACLSOLVER_FILL_MODE_UPPER;

template <class T>
constexpr aclsolverDataType_t MatrixType()
{
    if constexpr (std::is_same_v<T, float>)
    {
        return ACLSOLVER_R_32F;
    }
    if constexpr (std::is_same_v<T, double>)
    {
        return ACLSOLVER_R_64F;
    }
    return std::is_same_v<T, std::complex<float>> ? ACLSOLVER_C_32F : ACLSOLVER_C_64F;
}

template <class T>
T Entry(double real, double imag)
{
    if constexpr (std::is_floating_point_v<T>)
    {
        return static_cast<T>(real);
    }
    else
    {
        using Real = typename T::value_type;
        return T(static_cast<Real>(real), static_cast<Real>(imag));
    }
}

template <class T>
class Xtrtri : public ::testing::Test
{
   protected:
    Session session{DeviceIdFromEnvironment()};

    template <class Stored>
    static void FillTriangle(int n, int lda, Stored stored, std::vector<T>& input)
    {
        for (int j = 0; j < n; ++j)
        {
            for (int i = 0; i < n; ++i)
            {
                if (stored(i, j))
                {
                    input[i + j * lda] =
                        i == j ? Entry<T>(2 + i % 3, -0.25) : Entry<T>(((i + 3 * j) % 7 - 3) / 64.0, 1.0 / 32);
                }
            }
        }
    }

    void CheckInverse(int n, aclsolverFillMode_t uplo, aclsolverDiagType_t diag)
    {
        // Poison the unused triangle, padding and implicit diagonal with a non-unit sentinel.
        const int lda = n + 3;
        const T sentinel = Entry<T>(-91, 7);
        std::vector<T> input(lda * n, sentinel);
        auto stored = [=](int i, int j)
        { return i < n && ((uplo == kLower ? i > j : i < j) || (i == j && diag == ACLSOLVER_DIAG_NON_UNIT)); };
        FillTriangle(n, lda, stored, input);
        Buffer matrix(input.size() * sizeof(T));
        Buffer info(sizeof(int));
        UploadVector(matrix, input);
        size_t devBytes = 0;
        size_t hostBytes = 0;
        ASSERT_EQ(aclsolverDnXtrtri_bufferSize(session.Handle(), uplo, diag, n, MatrixType<T>(), matrix.Get(), lda,
                                               &devBytes, &hostBytes),
                  kSuccess);
        Buffer work(devBytes);
        std::vector<double> host((hostBytes + sizeof(double) - 1) / sizeof(double));
        ASSERT_EQ(aclsolverDnXtrtri(session.Handle(), uplo, diag, n, MatrixType<T>(), matrix.Get(), lda, work.Get(),
                                    devBytes, host.data(), hostBytes, info.As<int>()),
                  kSuccess);
        session.Synchronize();
        ASSERT_EQ(DownloadVector<int>(info, 1).front(), 0);
        const auto inverse = DownloadVector<T>(matrix, input.size());
        using Real = decltype(std::abs(T{}));
        const auto tolerance = 32 * n * std::numeric_limits<Real>::epsilon();
        for (int j = 0; j < n; ++j)
        {
            for (int i = 0; i < lda; ++i)
            {
                if (!stored(i, j))
                {
                    ASSERT_EQ(inverse[i + j * lda], sentinel);
                    continue;
                }
                T product{};
                for (int k = std::min(i, j); k <= std::max(i, j); ++k)
                {
                    const T a = stored(i, k) ? input[i + k * lda] : T{1};
                    const T b = stored(k, j) ? inverse[k + j * lda] : T{1};
                    product += a * b;
                }
                ASSERT_LE(std::abs(product - T(i == j)), tolerance) << i << ", " << j;
            }
        }
    }
};

using Types = ::testing::Types<float, double, std::complex<float>, std::complex<double>>;
TYPED_TEST_SUITE(Xtrtri, Types);

TYPED_TEST(Xtrtri, InvertsPaddedTriangles)
{
    for (auto uplo : {kLower, kUpper})
    {
        for (auto diag : {ACLSOLVER_DIAG_NON_UNIT, ACLSOLVER_DIAG_UNIT})
        {
            for (int n : {1, 5, 33})
            {
                SCOPED_TRACE(::testing::Message() << "n=" << n << " uplo=" << uplo << " diag=" << diag);
                this->CheckInverse(n, uplo, diag);
            }
        }
    }
    if constexpr (sizeof(decltype(std::abs(TypeParam{}))) == sizeof(float))
    {
        // Exercise the second group of rows handled by each SIMT lane.
        this->CheckInverse(257, kLower, ACLSOLVER_DIAG_NON_UNIT);
    }
}

TYPED_TEST(Xtrtri, ReportsFirstZeroDiagonal)
{
    Session& session = this->session;
    const std::vector<TypeParam> input{1, 2, 3, 0, 0, 1, 0, 0, 0};
    Buffer a(input.size() * sizeof(TypeParam));
    Buffer info(sizeof(int));
    UploadVector(a, input);
    size_t dev = 0;
    size_t host = 0;
    constexpr auto type = MatrixType<TypeParam>();
    constexpr auto diag = ACLSOLVER_DIAG_NON_UNIT;
    ASSERT_EQ(aclsolverDnXtrtri_bufferSize(session.Handle(), kLower, diag, 3, type, a.Get(), 3, &dev, &host), kSuccess);
    Buffer workspace(dev);
    std::vector<double> scratch((host + 7) / 8);
    ASSERT_EQ(aclsolverDnXtrtri(session.Handle(), kLower, diag, 3, type, a.Get(), 3, workspace.Get(), dev,
                                scratch.data(), host, info.As<int>()),
              kSuccess);
    session.Synchronize();
    EXPECT_EQ(DownloadVector<int>(info, 1).front(), 2);
    EXPECT_EQ(DownloadVector<TypeParam>(a, input.size()), input);
}

TEST(XtrtriBufferSize, ValidatesDimensionsAndOutputs)
{
    Session session(DeviceIdFromEnvironment());
    size_t device = 99;
    size_t host = 99;
    auto query = [&](int64_t n, int64_t lda, size_t* d, size_t* h)
    {
        return aclsolverDnXtrtri_bufferSize(session.Handle(), kLower, ACLSOLVER_DIAG_NON_UNIT, n, ACLSOLVER_R_32F,
                                            nullptr, lda, d, h);
    };
    EXPECT_NE(query(-1, 1, &device, &host), kSuccess);
    EXPECT_NE(query(3, 2, &device, &host), kSuccess);
    EXPECT_NE(query(1, 1, nullptr, &host), kSuccess);
    EXPECT_NE(query(1, 1, &device, nullptr), kSuccess);
    EXPECT_NE(query(INT64_MAX, INT64_MAX, &device, &host), kSuccess);
    ASSERT_EQ(query(0, 1, &device, &host), kSuccess);
    EXPECT_EQ(device, 0U);
    EXPECT_EQ(host, 0U);
}

TEST(XtrtriArguments, EmptyProblemAndShortWorkspace)
{
    Session session(DeviceIdFromEnvironment());
    Buffer info(sizeof(int));
    const int pending = 99;
    info.Upload(&pending, sizeof(pending));
    const auto diag = ACLSOLVER_DIAG_NON_UNIT;
    ASSERT_EQ(aclsolverDnXtrtri(session.Handle(), kUpper, diag, 0, ACLSOLVER_R_32F, nullptr, 1, nullptr, 0, nullptr, 0,
                                info.As<int>()),
              kSuccess);
    session.Synchronize();
    EXPECT_EQ(DownloadVector<int>(info, 1).front(), 0);
    Buffer a(4 * sizeof(double));
    for (auto type : {ACLSOLVER_R_32F, ACLSOLVER_R_64F})
    {
        size_t dev = 0;
        size_t host = 0;
        ASSERT_EQ(aclsolverDnXtrtri_bufferSize(session.Handle(), kLower, diag, 2, type, a.Get(), 2, &dev, &host),
                  kSuccess);
        ASSERT_GT(dev + host, 0U);
        Buffer workspace(dev);
        std::vector<double> scratch((host + 7) / 8);
        EXPECT_NE(aclsolverDnXtrtri(session.Handle(), kLower, diag, 2, type, a.Get(), 2, workspace.Get(),
                                    dev > 0 ? dev - 1 : 0, scratch.data(), host > 0 ? host - 1 : 0, info.As<int>()),
                  kSuccess);
        session.Synchronize();
    }
}
}  // namespace
