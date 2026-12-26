/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Included by each arch35 kernel translation unit after defining GESVDJ_KERNEL, GESVDJ_LAUNCHER and GESVDJ_COMPLEX.
#include "gesvdj_device.h"

#define GESVDJ_KERNEL_ARGS                                                                                        \
    GM_ADDR a, GM_ADDR s, GM_ADDR u, GM_ADDR v, GM_ADDR work, GM_ADDR info, int32_t m, int32_t n, int32_t lda,    \
        int32_t ldu, int32_t ldv, int32_t uCols, int32_t vCols, int32_t maxSweeps, float tolerance, int32_t sort, \
        bool vectors, bool batched, int32_t batch, int64_t rightOffset, int64_t controlOffset, int64_t workPerMatrix
#define GESVDJ_KERNEL_VALUES                                                                                        \
    a, s, u, v, work, info, m, n, lda, ldu, ldv, uCols, vCols, maxSweeps, tolerance, sort, vectors, batched, batch, \
        rightOffset, controlOffset, workPerMatrix
#define GESVDJ_LAUNCHER_ARGS                                                                                     \
    void *stream, GM_ADDR a, GM_ADDR s, GM_ADDR u, GM_ADDR v, GM_ADDR work, GM_ADDR info, int32_t m, int32_t n,  \
        int32_t lda, int32_t ldu, int32_t ldv, int32_t uCols, int32_t vCols, int32_t maxSweeps, float tolerance, \
        int32_t sort, bool vectors, bool batched, int32_t batch, int64_t rightOffset, int64_t controlOffset,     \
        int64_t workPerMatrix

extern "C" __global__ __aicore__ __vector__ void GESVDJ_KERNEL(GESVDJ_KERNEL_ARGS)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GesvdjDevice::Run<GESVDJ_COMPLEX>(GESVDJ_KERNEL_VALUES);
}

void GESVDJ_LAUNCHER(GESVDJ_LAUNCHER_ARGS)
{
    GESVDJ_KERNEL<<<1, nullptr, stream>>>(GESVDJ_KERNEL_VALUES);
}

#undef GESVDJ_LAUNCHER_ARGS
#undef GESVDJ_KERNEL_VALUES
#undef GESVDJ_KERNEL_ARGS
#undef GESVDJ_LAUNCHER
#undef GESVDJ_KERNEL
#undef GESVDJ_COMPLEX
