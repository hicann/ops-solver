/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gesvdj_host.h"
#include "gesvdj_launch.h"

extern "C"
{
    aclsolverStatus_t aclsolverDnSgesvdj_bufferSize(aclsolverHandle_t handle, aclsolverEigMode_t jobz, int econ, int m,
                                                    int n, const float* a, int lda, const float* s, const float* u,
                                                    int ldu, const float* v, int ldv, int* lwork,
                                                    aclsolverGesvdjInfo_t params)
    {
        (void)a;
        (void)s;
        (void)u;
        (void)v;
        return GesvdjHost::QueryWorkspace(handle, jobz, econ, m, n, lda, ldu, ldv, lwork, params, 1, false);
    }

    aclsolverStatus_t aclsolverDnSgesvdj(aclsolverHandle_t handle, aclsolverEigMode_t jobz, int econ, int m, int n,
                                         float* a, int lda, float* s, float* u, int ldu, float* v, int ldv, float* work,
                                         int lwork, int* info, aclsolverGesvdjInfo_t params)
    {
        return GesvdjHost::Execute<float>(
            handle, jobz, econ, m, n, a, lda, s, u, ldu, v, ldv, work, lwork, info, params, 1, false,
            [&](aclrtStream stream, const GesvdjHost::Plan& plan, float tolerance, int maxSweeps, int sort)
            {
                sgesvdj_kernel_do(stream, reinterpret_cast<GM_ADDR>(a), reinterpret_cast<GM_ADDR>(s),
                                  reinterpret_cast<GM_ADDR>(u), reinterpret_cast<GM_ADDR>(v),
                                  reinterpret_cast<GM_ADDR>(work), reinterpret_cast<GM_ADDR>(info), plan.m, plan.n, lda,
                                  ldu, ldv, plan.uCols, plan.vCols, maxSweeps, tolerance, sort, plan.vectors,
                                  plan.batched, plan.batch, plan.rightOffset, plan.controlOffset, plan.workPerMatrix);
            });
    }
}  // extern "C"
