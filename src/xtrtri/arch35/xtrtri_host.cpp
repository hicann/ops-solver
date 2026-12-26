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
#include <limits>

#include "../../utils/complex_solver_host.h"
#include "../kernel/xtrtri_double.h"
#include "../kernel/xtrtri_launch.h"

namespace
{
constexpr const char* OP_NAME = "aclsolverDnXtrtri";

struct Plan
{
    XtrtriShape shape{};
    size_t matrixBytes = 0;
    size_t deviceBytes = 0;
    size_t hostBytes = 0;
};

// Argument indices follow the generic API and exclude the handle.
int MakePlan(aclsolverFillMode_t uplo, aclsolverDiagType_t diag, int64_t n, aclsolverDataType_t type, int64_t lda,
             Plan& plan)
{
    if (uplo != ACLSOLVER_FILL_MODE_LOWER && uplo != ACLSOLVER_FILL_MODE_UPPER) return 1;
    if (diag != ACLSOLVER_DIAG_NON_UNIT && diag != ACLSOLVER_DIAG_UNIT) return 2;
    if (n < 0) return 3;
    bool fp64 = type == ACLSOLVER_R_64F || type == ACLSOLVER_C_64F;
    if (!fp64 && type != ACLSOLVER_R_32F && type != ACLSOLVER_C_32F) return 4;
    bool isComplex = type == ACLSOLVER_C_32F || type == ACLSOLVER_C_64F;
    size_t width = (fp64 ? sizeof(double) : sizeof(float)) * (isComplex ? 2 : 1);
    // Check before multiplying. Even the smallest n-by-n storage format bounds n
    // by INT_MAX on a 64-bit platform. lda and all matrix offsets stay 64-bit.
    const size_t capacity = std::numeric_limits<size_t>::max() / width;
    if (n > 0 && static_cast<uint64_t>(n) > capacity / n) return 3;
    if (lda < std::max<int64_t>(1, n) || (n > 0 && static_cast<uint64_t>(lda) > capacity / n)) return 6;
    plan.shape = {static_cast<uint64_t>(lda), static_cast<uint32_t>(n), uplo == ACLSOLVER_FILL_MODE_LOWER,
                  diag == ACLSOLVER_DIAG_UNIT, isComplex};
    plan.matrixBytes = width * n * lda;
    size_t scratch = width * n * n;
    plan.deviceBytes = fp64 ? 0 : scratch;
    plan.hostBytes = fp64 ? scratch : 0;
    return 0;
}

aclsolverStatus_t Reject(int argument, int* info = nullptr, aclrtStream stream = nullptr)
{
    OP_LOGE(OP_NAME, "invalid argument %d", argument);
    if (info != nullptr)
    {
        // Earlier work on this stream may still be writing the same Device info.
        int value = -argument;
        if (aclrtSynchronizeStream(stream) != ACL_SUCCESS ||
            aclrtMemcpy(info, sizeof(int), &value, sizeof(int), ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS)
        {
            return ACLSOLVER_STATUS_EXECUTION_FAILED;
        }
    }
    return argument == 4 ? ACLSOLVER_STATUS_NOT_SUPPORTED : ACLSOLVER_STATUS_INVALID_VALUE;
}

bool HostAddress(const void* ptr, size_t alignment)
{
    return alignment != 0 && reinterpret_cast<uintptr_t>(ptr) % alignment == 0 && ComplexSolver::HostOutput(ptr);
}

int InvalidBuffer(const Plan& plan, void* a, void* device, size_t deviceBytes, void* host, size_t hostBytes, int* info)
{
    if (ComplexSolver::Overlap(a, plan.matrixBytes, info, sizeof(int)) ||
        (plan.deviceBytes && ComplexSolver::Overlap(device, plan.deviceBytes, info, sizeof(int))))
    {
        return 11;
    }
    size_t alignment = plan.hostBytes ? alignof(double) : alignof(float);
    if (ComplexSolver::DeviceSpan(a, plan.matrixBytes, alignment, OP_NAME, 5) != ACLSOLVER_STATUS_SUCCESS)
    {
        return 5;
    }
    if (plan.deviceBytes)
    {
        if (device == nullptr || ComplexSolver::Overlap(a, plan.matrixBytes, device, plan.deviceBytes))
        {
            return 7;
        }
        if (deviceBytes < plan.deviceBytes) return 8;
        if (ComplexSolver::DeviceSpan(device, plan.deviceBytes, alignment, OP_NAME, 7) != ACLSOLVER_STATUS_SUCCESS)
        {
            return 7;
        }
    }
    else
    {
        if (!HostAddress(host, alignment) ||
            plan.hostBytes > std::numeric_limits<uintptr_t>::max() - reinterpret_cast<uintptr_t>(host))
        {
            return 9;
        }
        if (hostBytes < plan.hostBytes) return 10;
    }
    return 0;
}
}  // namespace

extern "C" aclsolverStatus_t aclsolverDnXtrtri_bufferSize(aclsolverHandle_t handle, aclsolverFillMode_t uplo,
                                                          aclsolverDiagType_t diag, int64_t n,
                                                          aclsolverDataType_t dataTypeA, void* A, int64_t lda,
                                                          size_t* workspaceInBytesOnDevice,
                                                          size_t* workspaceInBytesOnHost)
{
    (void)A;
    aclrtStream stream = nullptr;
    uint32_t blocks = 0;
    auto status = ComplexSolver::Context(handle, stream, blocks, OP_NAME, false);
    if (status != ACLSOLVER_STATUS_SUCCESS) return status;
    Plan plan;
    int bad = MakePlan(uplo, diag, n, dataTypeA, lda, plan);
    if (bad != 0) return Reject(bad);
    if (!HostAddress(workspaceInBytesOnDevice, alignof(size_t))) return Reject(7);
    if (!HostAddress(workspaceInBytesOnHost, alignof(size_t)) || workspaceInBytesOnDevice == workspaceInBytesOnHost)
    {
        return Reject(8);
    }
    *workspaceInBytesOnDevice = plan.deviceBytes;
    *workspaceInBytesOnHost = plan.hostBytes;
    return ACLSOLVER_STATUS_SUCCESS;
}

extern "C" aclsolverStatus_t aclsolverDnXtrtri(aclsolverHandle_t handle, aclsolverFillMode_t uplo,
                                               aclsolverDiagType_t diag, int64_t n, aclsolverDataType_t dataTypeA,
                                               void* A, int64_t lda, void* bufferOnDevice,
                                               size_t workspaceInBytesOnDevice, void* bufferOnHost,
                                               size_t workspaceInBytesOnHost, int* info)
{
    aclrtStream stream = nullptr;
    uint32_t blocks = 0;
    auto status = ComplexSolver::Context(handle, stream, blocks, OP_NAME);
    if (status != ACLSOLVER_STATUS_SUCCESS) return status;
    if (ComplexSolver::DeviceSpan(info, sizeof(int), alignof(int), OP_NAME, 11) != ACLSOLVER_STATUS_SUCCESS)
    {
        return Reject(11);
    }
    Plan plan;
    int bad = MakePlan(uplo, diag, n, dataTypeA, lda, plan);
    if (bad != 0) return Reject(bad, info, stream);
    if (n == 0)
    {
        return aclrtMemsetAsync(info, sizeof(int), 0, sizeof(int), stream) == ACL_SUCCESS
                   ? ACLSOLVER_STATUS_SUCCESS
                   : ACLSOLVER_STATUS_EXECUTION_FAILED;
    }
    bad = InvalidBuffer(plan, A, bufferOnDevice, workspaceInBytesOnDevice, bufferOnHost, workspaceInBytesOnHost, info);
    if (bad != 0) return Reject(bad, bad == 11 ? nullptr : info, stream);
    if (dataTypeA == ACLSOLVER_R_64F)
    {
        return Xtrtri::HostTriangle<double>(plan.shape, bufferOnHost).Run(A, info, stream);
    }
    if (dataTypeA == ACLSOLVER_C_64F)
    {
        return Xtrtri::HostTriangle<std::complex<double>>(plan.shape, bufferOnHost).Run(A, info, stream);
    }
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    LaunchXtrtri(plan.shape, A, bufferOnDevice, info, std::min(blocks, plan.shape.n), stream);
    return ComplexSolver::LaunchStatus(OP_NAME);
}
