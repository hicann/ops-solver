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
#include "../../utils/complex_solver_kernel.hpp"
#include "../kernel/xtrtri_launch.h"

#if __NPU_ARCH__ == 3510
namespace
{
using namespace ComplexSolverKernel;

__simt_callee__ __aicore__ inline aclFloatComplex ReadEntry(__gm__ const float* data, uint64_t index, bool isComplex)
{
    if (isComplex) return {data[2 * index], data[2 * index + 1]};
    return {data[index], 0.0f};
}

__simt_callee__ __aicore__ inline void WriteEntry(__gm__ float* data, uint64_t index, bool isComplex,
                                                  aclFloatComplex value)
{
    if (isComplex)
    {
        data[2 * index] = value.real;
        data[2 * index + 1] = value.imag;
    }
    else
    {
        data[index] = value.real;
    }
}

// Complete the diagonal check before writing any part of the inverse.
__simt_vf__ __aicore__ LAUNCH_BOUND(THREADS) inline void CheckDiagonal(XtrtriShape shape, __gm__ const float* matrix,
                                                                       __gm__ int* info)
{
    __ubuf__ uint32_t first[THREADS];
    uint32_t result = shape.n;
    if (!shape.unit)
    {
        for (uint32_t i = threadIdx.x; i < shape.n; i += blockDim.x)
        {
            if (Zero(ReadEntry(matrix, i * (shape.lda + 1), shape.isComplex)))
            {
                result = i;
                break;
            }
        }
    }
    first[threadIdx.x] = result;
    asc_syncthreads();
    for (uint32_t stride = blockDim.x / 2; stride != 0; stride /= 2)
    {
        if (threadIdx.x < stride && first[threadIdx.x + stride] < first[threadIdx.x])
        {
            first[threadIdx.x] = first[threadIdx.x + stride];
        }
        asc_syncthreads();
    }
    if (threadIdx.x == 0) *info = first[0] == shape.n ? 0 : static_cast<int>(first[0] + 1);
}

__simt_callee__ __aicore__ inline aclFloatComplex SolvePivot(XtrtriShape shape, __gm__ const float* matrix, uint32_t j,
                                                             aclFloatComplex x)
{
    if (shape.unit) return x;
    auto diagonal = ReadEntry(matrix, j * (shape.lda + 1), shape.isComplex);
    if (shape.isComplex) return DivideByPivot(x, diagonal);
    x.real /= diagonal.real;
    return x;
}

// Solve A*x=e_col independently for each column. A lane owns the same residual
// throughout a solve. Alternating the shared pivot slots keeps the next writer
// from replacing a value while other lanes are still updating their rows.
__simt_vf__ __aicore__ LAUNCH_BOUND(THREADS) inline void SolveColumns(XtrtriShape shape, __gm__ const float* matrix,
                                                                      __gm__ float* work, __gm__ const int* info)
{
    if (*info != 0) return;
    __ubuf__ float pivotReal[2];
    __ubuf__ float pivotImag[2];
    for (uint32_t col = blockIdx.x; col < shape.n; col += gridDim.x)
    {
        uint64_t base = static_cast<uint64_t>(col) * shape.n;
        uint32_t count = shape.lower ? shape.n - col : col + 1;
        for (uint32_t k = 0; k < count; ++k)
        {
            uint32_t j = shape.lower ? col + k : col - k;
            if (threadIdx.x == k % blockDim.x)
            {
                aclFloatComplex x = {1.0f, 0.0f};
                if (k != 0) x = ReadEntry(work, base + k, shape.isComplex);
                x = SolvePivot(shape, matrix, j, x);
                pivotReal[k % 2] = x.real;
                pivotImag[k % 2] = x.imag;
                WriteEntry(work, base + k, shape.isComplex, x);
            }
            asc_syncthreads();
            aclFloatComplex x = {pivotReal[k % 2], pivotImag[k % 2]};
            uint32_t first = k - k % blockDim.x + threadIdx.x;
            if (first <= k) first += blockDim.x;
            for (uint32_t i = first; i < count; i += blockDim.x)
            {
                uint32_t row = shape.lower ? col + i : col - i;
                auto a = ReadEntry(matrix, j * shape.lda + row, shape.isComplex);
                aclFloatComplex residual = {0.0f, 0.0f};
                if (k != 0) residual = ReadEntry(work, base + i, shape.isComplex);
                if (shape.isComplex)
                    residual = SubMul(residual, a, x);
                else
                    residual.real = fmaf(-a.real, x.real, residual.real);
                WriteEntry(work, base + i, shape.isComplex, residual);
            }
        }
        asc_syncthreads();
    }
}

__simt_vf__ __aicore__ LAUNCH_BOUND(THREADS) inline void CopyColumns(XtrtriShape shape, __gm__ float* matrix,
                                                                     __gm__ const float* work, __gm__ const int* info)
{
    if (*info != 0) return;
    for (uint32_t col = blockIdx.x; col < shape.n; col += gridDim.x)
    {
        uint32_t count = shape.lower ? shape.n - col : col + 1;
        uint64_t base = static_cast<uint64_t>(col) * shape.n;
        for (uint32_t i = threadIdx.x + (shape.unit ? 1U : 0U); i < count; i += blockDim.x)
        {
            uint32_t row = shape.lower ? col + i : col - i;
            WriteEntry(matrix, col * shape.lda + row, shape.isComplex, ReadEntry(work, base + i, shape.isComplex));
        }
    }
}
}  // namespace
#endif

__global__ __aicore__ void xtrtri_check(XtrtriShape shape, __gm__ float* matrix, __gm__ int* info)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if __NPU_ARCH__ == 3510
    asc_vf_call<CheckDiagonal>(dim3{ComplexSolverKernel::THREADS, 1, 1}, shape, matrix, info);
#endif
}

__global__ __aicore__ void xtrtri_solve(XtrtriShape shape, __gm__ float* matrix, __gm__ float* work, __gm__ int* info)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if __NPU_ARCH__ == 3510
    asc_vf_call<SolveColumns>(dim3{ComplexSolverKernel::THREADS, 1, 1}, shape, matrix, work, info);
#endif
}

__global__ __aicore__ void xtrtri_copy(XtrtriShape shape, __gm__ float* matrix, __gm__ float* work, __gm__ int* info)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if __NPU_ARCH__ == 3510
    asc_vf_call<CopyColumns>(dim3{ComplexSolverKernel::THREADS, 1, 1}, shape, matrix, work, info);
#endif
}

void LaunchXtrtri(XtrtriShape shape, void* matrix, void* workspace, int* info, uint32_t blocks, void* stream)
{
    auto a = reinterpret_cast<__gm__ float*>(reinterpret_cast<uintptr_t>(matrix));
    auto work = reinterpret_cast<__gm__ float*>(reinterpret_cast<uintptr_t>(workspace));
    auto status = reinterpret_cast<__gm__ int*>(reinterpret_cast<uintptr_t>(info));
    xtrtri_check<<<1, nullptr, stream>>>(shape, a, status);
    if (aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL) != ACL_SUCCESS) return;
    xtrtri_solve<<<blocks, nullptr, stream>>>(shape, a, work, status);
    if (aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL) != ACL_SUCCESS) return;
    xtrtri_copy<<<blocks, nullptr, stream>>>(shape, a, work, status);
}
