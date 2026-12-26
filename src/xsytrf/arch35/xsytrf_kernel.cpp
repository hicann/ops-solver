/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "kernel_operator.h"
#include "simt_api/asc_simt.h"
#include "../kernel/xsytrf_launch.h"

#define OPS_SOLVER_XSYTRF_SIMT
#include "../kernel/xsytrf_factor.hpp"

namespace Xsytrf
{
namespace
{
constexpr int LANES = 128;

// A single cooperative block owns all pivot steps. A row belongs to one lane during each rank update.
template <bool Complex>
__simt_vf__ __aicore__ LAUNCH_BOUND(LANES) void FactorVf(__gm__ float* a, __gm__ int64_t* ipiv, __gm__ int* info,
                                                         int64_t n, int64_t lda, bool upper)
{
    const Triangle<float, Complex, __gm__ float*> matrix{a, n, lda, upper};
    const int result = matrix.Factor(ipiv, threadIdx.x, LANES);
    if (threadIdx.x == 0)
    {
        *info = result;
    }
}

__global__ __aicore__ void XsytrfKernel(__gm__ float* a, __gm__ int64_t* ipiv, __gm__ int* info, int64_t n, int64_t lda,
                                        bool upper, bool complexData)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (complexData)
    {
        asc_vf_call<FactorVf<true>>(dim3{LANES, 1, 1}, a, ipiv, info, n, lda, upper);
    }
    else
    {
        asc_vf_call<FactorVf<false>>(dim3{LANES, 1, 1}, a, ipiv, info, n, lda, upper);
    }
}
}  // namespace

void Launch(void* stream, bool upper, bool complexData, int64_t n, float* a, int64_t lda, int64_t* ipiv, int* info)
{
    XsytrfKernel<<<1, nullptr, stream>>>(a, ipiv, info, n, lda, upper, complexData);
}
}  // namespace Xsytrf
