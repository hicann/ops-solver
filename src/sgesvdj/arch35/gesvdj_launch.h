/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ACLSOLVER_SGESVDJ_ARCH35_GESVDJ_LAUNCH_H
#define ACLSOLVER_SGESVDJ_ARCH35_GESVDJ_LAUNCH_H

#include <cstdint>

#include "../../utils/gm_addr.h"

#define GESVDJ_LAUNCH_ARGS                                                                                       \
    void *stream, GM_ADDR a, GM_ADDR s, GM_ADDR u, GM_ADDR v, GM_ADDR work, GM_ADDR info, int32_t m, int32_t n,  \
        int32_t lda, int32_t ldu, int32_t ldv, int32_t uCols, int32_t vCols, int32_t maxSweeps, float tolerance, \
        int32_t sort, bool vectors, bool batched, int32_t batch, int64_t rightOffset, int64_t controlOffset,     \
        int64_t workPerMatrix

void sgesvdj_kernel_do(GESVDJ_LAUNCH_ARGS);
void cgesvdj_kernel_do(GESVDJ_LAUNCH_ARGS);
void sgesvdj_batched_kernel_do(GESVDJ_LAUNCH_ARGS);
void cgesvdj_batched_kernel_do(GESVDJ_LAUNCH_ARGS);

#undef GESVDJ_LAUNCH_ARGS

#endif  // ACLSOLVER_SGESVDJ_ARCH35_GESVDJ_LAUNCH_H
