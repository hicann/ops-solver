/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include <algorithm>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "cann_ops_solver.h"
#include "xtrtri_launch.h"

namespace Xtrtri
{
// FP64 keeps both the matrix values and the arithmetic in double precision.
// The caller provides raw Host workspace, so access it as bytes rather than
// assuming it already contains an array of live std::complex<double> objects.
template <typename T>
class HostTriangle
{
    static_assert(std::is_trivially_copyable_v<T>);

   public:
    HostTriangle(XtrtriShape shape, void* work) : shape_(shape), work_(static_cast<uint8_t*>(work)) {}

    aclsolverStatus_t Run(void* matrix, int* info, aclrtStream stream)
    {
        if (aclrtSynchronizeStream(stream) != ACL_SUCCESS || !Transfer(matrix, ACL_MEMCPY_DEVICE_TO_HOST))
        {
            return ACLSOLVER_STATUS_EXECUTION_FAILED;
        }
        int result = FirstZero();
        if (result == 0)
        {
            Invert();
            if (!Transfer(matrix, ACL_MEMCPY_HOST_TO_DEVICE)) return ACLSOLVER_STATUS_EXECUTION_FAILED;
        }
        return aclrtMemcpy(info, sizeof(int), &result, sizeof(int), ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS
                   ? ACLSOLVER_STATUS_SUCCESS
                   : ACLSOLVER_STATUS_EXECUTION_FAILED;
    }

   private:
    bool Transfer(void* matrix, aclrtMemcpyKind kind)
    {
        for (uint32_t col = 0; col < shape_.n; ++col)
        {
            const size_t first = shape_.lower ? col + shape_.unit : 0;
            const size_t end = shape_.lower ? shape_.n : col + !shape_.unit;
            if (first == end) continue;
            const size_t bytes = (end - first) * sizeof(T);
            auto* device = static_cast<uint8_t*>(matrix) + (col * shape_.lda + first) * sizeof(T);
            auto* host = work_ + (static_cast<size_t>(col) * shape_.n + first) * sizeof(T);
            aclError error = kind == ACL_MEMCPY_DEVICE_TO_HOST ? aclrtMemcpy(host, bytes, device, bytes, kind)
                                                               : aclrtMemcpy(device, bytes, host, bytes, kind);
            if (error != ACL_SUCCESS) return false;
        }
        return true;
    }

    T Read(size_t row, size_t col) const
    {
        T value;
        std::copy_n(work_ + (col * shape_.n + row) * sizeof(T), sizeof(T), reinterpret_cast<uint8_t*>(&value));
        return value;
    }

    void Write(size_t row, size_t col, T value)
    {
        std::copy_n(reinterpret_cast<const uint8_t*>(&value), sizeof(T), work_ + (col * shape_.n + row) * sizeof(T));
    }

    int FirstZero() const
    {
        if (shape_.unit) return 0;
        for (uint32_t i = 0; i < shape_.n; ++i)
        {
            if (Read(i, i) == T{}) return static_cast<int>(i + 1);
        }
        return 0;
    }

    // Visit lower columns from left to right, upper columns in reverse.
    // Subsequent solves reference only columns that still hold the original A.
    void Invert()
    {
        const int64_t step = shape_.lower ? 1 : -1;
        const int64_t end = shape_.lower ? static_cast<int64_t>(shape_.n) : -1;
        const int64_t start = shape_.lower ? 0 : shape_.n - 1;
        for (int64_t col = start; col != end; col += step)
        {
            T diagonal{1};
            if (!shape_.unit)
            {
                diagonal /= Read(col, col);
                Write(col, col, diagonal);
            }
            for (int64_t row = col + step; row != end; row += step)
            {
                Write(row, col, -Read(row, col) * diagonal);
            }
            for (int64_t k = col + step; k != end; k += step)
            {
                T x = Read(k, col);
                if (!shape_.unit)
                {
                    x /= Read(k, k);
                    Write(k, col, x);
                }
                for (int64_t row = k + step; row != end; row += step)
                {
                    Write(row, col, Read(row, col) - Read(row, k) * x);
                }
            }
        }
    }

    const XtrtriShape shape_;
    uint8_t* const work_;
};
}  // namespace Xtrtri
