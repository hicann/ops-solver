/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include <memory>
#include <vector>

#include <gtest/gtest.h>

#include "solver_test/device.h"

namespace
{
using namespace solver_test::device;

class XtrtriBoundary : public ::testing::Test
{
   protected:
    static void SetUpTestSuite() { session_ = std::make_unique<Session>(DeviceIdFromEnvironment()); }
    static void TearDownTestSuite() { session_.reset(); }

    void SetUp() override
    {
        UploadVector(matrix_, original_);
        UploadVector(status_, std::vector<int>{kPending});
    }

    void Check(int expectedInfo, aclsolverStatus_t expected = ACLSOLVER_STATUS_INVALID_VALUE)
    {
        const auto result = aclsolverDnXtrtri(handle_, uplo_, diag_, n_, type_, a_, lda_, deviceWork_, deviceBytes_,
                                              hostWork_, hostBytes_, info_);
        session_->Synchronize();
        EXPECT_EQ(result, expected);
        EXPECT_EQ(DownloadVector<int>(status_, 1).front(), expectedInfo);
        EXPECT_EQ(DownloadVector<unsigned char>(matrix_, original_.size()), original_);
    }

    void Empty()
    {
        n_ = 0;
        deviceWork_ = nullptr;
        size_t device = 71;
        size_t host = 73;
        ASSERT_EQ(aclsolverDnXtrtri_bufferSize(handle_, uplo_, diag_, n_, type_, a_, lda_, &device, &host),
                  ACLSOLVER_STATUS_SUCCESS);
        ASSERT_EQ(device, 0U);
        ASSERT_EQ(host, 0U);
        deviceBytes_ = device;
        hostBytes_ = host;
        Check(0, ACLSOLVER_STATUS_SUCCESS);
    }

    // Reserve enough storage for either complex precision. Even a write through an aliased info is detectable.
    static constexpr int kPending = 71;
    inline static std::unique_ptr<Session> session_;
    const std::vector<unsigned char> original_ = std::vector<unsigned char>(8 * sizeof(double), 0x3f);
    Buffer matrix_{original_.size()};
    Buffer status_{sizeof(int)};
    Buffer work_{8 * sizeof(float)};
    aclsolverHandle_t handle_ = session_->Handle();
    aclsolverFillMode_t uplo_ = ACLSOLVER_FILL_MODE_UPPER;
    aclsolverDiagType_t diag_ = ACLSOLVER_DIAG_NON_UNIT;
    aclsolverDataType_t type_ = ACLSOLVER_C_32F;
    int64_t n_ = 2;
    int64_t lda_ = 2;
    void* a_ = matrix_.Get();
    int* info_ = status_.As<int>();
    void* deviceWork_ = work_.Get();
    size_t deviceBytes_ = work_.Bytes();
    void* hostWork_ = nullptr;
    size_t hostBytes_ = 0;
};

TEST_F(XtrtriBoundary, L0_EmptyUnitDiagonal)
{
    diag_ = ACLSOLVER_DIAG_UNIT;
    lda_ = 1;
    a_ = nullptr;
    Empty();
}

TEST_F(XtrtriBoundary, L1_EmptyPaddedDouble)
{
    type_ = ACLSOLVER_C_64F;
    uplo_ = ACLSOLVER_FILL_MODE_LOWER;
    lda_ = 257;
    Empty();
}

TEST_F(XtrtriBoundary, L2_NullHandle)
{
    handle_ = nullptr;
    Check(kPending, ACLSOLVER_STATUS_HANDLE_IS_NULLPTR);
}

TEST_F(XtrtriBoundary, L2_UnboundHandle)
{
    handle_ = nullptr;
    ASSERT_EQ(aclsolverCreate(&handle_), ACLSOLVER_STATUS_SUCCESS);
    size_t device = 0;
    size_t host = 71;
    EXPECT_EQ(aclsolverDnXtrtri_bufferSize(handle_, uplo_, diag_, n_, type_, a_, lda_, &device, &host),
              ACLSOLVER_STATUS_SUCCESS);
    EXPECT_EQ(device, deviceBytes_);
    EXPECT_EQ(host, 0U);
    Check(kPending);
    EXPECT_EQ(aclsolverDestroy(handle_), ACLSOLVER_STATUS_SUCCESS);
}

TEST_F(XtrtriBoundary, L2_NegativeOrder)
{
    n_ = -1;
    Check(-3);
}

TEST_F(XtrtriBoundary, L2_OverflowingWorkspace)
{
    // 8 * 2^31 * 2^31 exceeds the range of a 64-bit byte count.
    n_ = INT64_C(1) << 31;
    lda_ = n_;
    Check(-3);
}

TEST_F(XtrtriBoundary, L2_ShortLeadingDimension)
{
    lda_ = 1;
    Check(-6);
}

TEST_F(XtrtriBoundary, L2_NullMatrix)
{
    a_ = nullptr;
    Check(-5);
}

TEST_F(XtrtriBoundary, L2_MisalignedMatrix)
{
    a_ = matrix_.As<unsigned char>() + 1;
    Check(-5);
}

TEST_F(XtrtriBoundary, L2_OverlappingDeviceWorkspace)
{
    deviceWork_ = matrix_.As<unsigned char>() + sizeof(float);
    Check(-7);
}

TEST_F(XtrtriBoundary, L2_ShortDeviceWorkspace)
{
    --deviceBytes_;
    Check(-8);
}

TEST_F(XtrtriBoundary, L2_DevicePointerAsHostWorkspace)
{
    type_ = ACLSOLVER_C_64F;
    Buffer other(original_.size());
    deviceWork_ = nullptr;
    deviceBytes_ = 0;
    hostWork_ = other.Get();
    hostBytes_ = other.Bytes();
    Check(-9);
}

TEST_F(XtrtriBoundary, L2_ShortHostWorkspace)
{
    type_ = ACLSOLVER_C_64F;
    std::vector<double> host(8);
    deviceWork_ = nullptr;
    deviceBytes_ = 0;
    hostWork_ = host.data();
    hostBytes_ = host.size() * sizeof(double) - 1;
    Check(-10);
}

TEST_F(XtrtriBoundary, L2_InfoOverlapsMatrix)
{
    info_ = matrix_.As<int>();
    Check(kPending);
}

TEST_F(XtrtriBoundary, L2_EmptyRequiresInfo)
{
    n_ = 0;
    lda_ = 1;
    a_ = nullptr;
    deviceWork_ = nullptr;
    deviceBytes_ = 0;
    info_ = nullptr;
    Check(kPending);
}

TEST_F(XtrtriBoundary, L2_AliasedSizeOutputs)
{
    size_t bytes = 71;
    EXPECT_EQ(aclsolverDnXtrtri_bufferSize(handle_, uplo_, diag_, n_, type_, a_, lda_, &bytes, &bytes),
              ACLSOLVER_STATUS_INVALID_VALUE);
    EXPECT_EQ(bytes, 71U);
    EXPECT_EQ(DownloadVector<unsigned char>(matrix_, original_.size()), original_);
}
}  // namespace
