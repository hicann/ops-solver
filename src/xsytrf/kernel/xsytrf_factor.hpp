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

#include <cfloat>
#include <cstdint>

#ifdef OPS_SOLVER_XSYTRF_SIMT
#define XSYTRF_INLINE __simt_callee__ inline
#else
#define XSYTRF_INLINE inline
#endif

namespace Xsytrf
{
XSYTRF_INLINE void Barrier()
{
#ifdef OPS_SOLVER_XSYTRF_SIMT
    asc_syncthreads();
#endif
}

template <typename T>
XSYTRF_INLINE T Abs(T x)
{
    return x < 0 ? -x : x;
}

// Real and interleaved complex arithmetic. Symmetric rank updates use a transpose, never an adjoint.
template <typename T, bool Complex>
struct Value
{
    T re;
    T im;

    static constexpr T MAX_VALUE = sizeof(T) == sizeof(float) ? FLT_MAX : DBL_MAX;

    XSYTRF_INLINE T Magnitude() const
    {
        if constexpr (!Complex)
        {
            return Abs(re);
        }
        // Use half the complex 1-norm for every pivot comparison. Halve before adding
        // only when necessary, so equal subnormal components still produce a nonzero norm.
        const T x = Abs(re);
        const T y = Abs(im);
        if (x > MAX_VALUE / 2 || y > MAX_VALUE / 2)
        {
            return x / 2 + y / 2;
        }
        const T sum = x + y;
        const T halfSum = sum / 2;
        return halfSum == 0 ? sum : halfSum;
    }

    XSYTRF_INLINE Value operator-(Value b) const { return {re - b.re, im - b.im}; }

    XSYTRF_INLINE Value operator*(Value b) const
    {
        if constexpr (Complex)
        {
            return {re * b.re - im * b.im, re * b.im + im * b.re};
        }
        return {re * b.re, 0};
    }

    // PrepareBlock checks the pivot and scaled determinant before any row is updated.
    XSYTRF_INLINE Value DivideBy(Value b) const
    {
        if constexpr (!Complex)
        {
            return {re / b.re, 0};
        }
        // Smith's division avoids squaring the pivot, but its component sums can still
        // overflow. A common power of two also leaves headroom for a normal reciprocal.
        const T scale = Magnitude() > MAX_VALUE / 16 || b.Magnitude() > MAX_VALUE / 16 ? T(0.0625) : T(1);
        const T ar = re * scale;
        const T ai = im * scale;
        b.re *= scale;
        b.im *= scale;
        if (Abs(b.re) >= Abs(b.im))
        {
            const T ratio = b.im / b.re;
            const T denominator = b.re + b.im * ratio;
            return {(ar + ai * ratio) / denominator, (ai - ar * ratio) / denominator};
        }
        const T ratio = b.re / b.im;
        const T denominator = b.im + b.re * ratio;
        return {(ar * ratio + ai) / denominator, (ai * ratio - ar) / denominator};
    }
};

struct Pivot
{
    int64_t index;
    int64_t width;
};

// Reversing both axes of an upper triangle gives a lower triangle with the same packing rules.
template <typename T, bool Complex, typename Pointer>
struct Triangle
{
    using Scalar = Value<T, Complex>;
    Pointer data;
    int64_t n;
    int64_t lda;
    bool upper;

    XSYTRF_INLINE int64_t Physical(int64_t i) const { return upper ? n - 1 - i : i; }

    XSYTRF_INLINE Scalar Load(int64_t row, int64_t col) const
    {
        const int64_t index = Physical(row) + Physical(col) * lda;
        if constexpr (Complex)
        {
            return {data[2 * index], data[2 * index + 1]};
        }
        return {data[index], 0};
    }

    XSYTRF_INLINE void Store(int64_t row, int64_t col, Scalar value) const
    {
        const int64_t index = Physical(row) + Physical(col) * lda;
        if constexpr (Complex)
        {
            data[2 * index] = value.re;
            data[2 * index + 1] = value.im;
        }
        else
        {
            data[index] = value.re;
        }
    }

    XSYTRF_INLINE Pivot Choose(int64_t k, bool pivoting) const
    {
        if (!pivoting || k + 1 == n)
        {
            return {k, 1};
        }
        constexpr T alpha = static_cast<T>(0.6403882032022076);  // (1 + sqrt(17)) / 8
        const T diagonal = Load(k, k).Magnitude();
        T columnMax = 0;
        int64_t p = k;
        for (int64_t i = k + 1; i < n; ++i)
        {
            const T candidate = Load(i, k).Magnitude();
            // Resolve ties in the original column order, also for an upper factorization.
            if (candidate > columnMax || (upper && candidate == columnMax))
            {
                p = i;
                columnMax = candidate;
            }
        }
        if (columnMax == 0 || diagonal >= alpha * columnMax)
        {
            return {k, 1};
        }
        T rowMax = columnMax;
        for (int64_t j = k + 1; j < n; ++j)
        {
            if (j != p)
            {
                const T candidate = (j < p ? Load(p, j) : Load(j, p)).Magnitude();
                rowMax = candidate > rowMax ? candidate : rowMax;
            }
        }
        if (diagonal >= alpha * columnMax * (columnMax / rowMax))
        {
            return {k, 1};
        }
        return {p, Load(p, p).Magnitude() >= alpha * rowMax ? 1 : 2};
    }

    XSYTRF_INLINE void Exchange(int64_t r1, int64_t c1, int64_t r2, int64_t c2) const
    {
        const Scalar first = Load(r1, c1);
        Store(r1, c1, Load(r2, c2));
        Store(r2, c2, first);
    }

    // Interchange only the active submatrix. Earlier columns keep their LAPACK packed multipliers.
    XSYTRF_INLINE void Interchange(int64_t k, Pivot pivot) const
    {
        const int64_t q = k + pivot.width - 1;
        const int64_t p = pivot.index;
        if (q == p)
        {
            return;
        }
        Exchange(q, q, p, p);
        if (pivot.width == 2)
        {
            Exchange(q, k, p, k);
        }
        for (int64_t i = q + 1; i < p; ++i)
        {
            Exchange(i, q, p, i);
        }
        for (int64_t i = p + 1; i < n; ++i)
        {
            Exchange(i, q, i, p);
        }
    }

    struct PivotBlock
    {
        Scalar divisor;
        Scalar first;
        Scalar second;
        Scalar determinant;
    };

    // All lanes must agree on singularity before entering the update and its barrier.
    XSYTRF_INLINE bool PrepareBlock(int64_t k, int64_t width, PivotBlock& block) const
    {
        block.divisor = Load(k + width - 1, k);
        if (block.divisor.Magnitude() == 0)
        {
            return false;
        }
        if (width == 1)
        {
            return true;
        }
        // Scale the 2x2 block by its off-diagonal entry before forming the determinant.
        block.first = Load(k, k).DivideBy(block.divisor);
        block.second = Load(k + 1, k + 1).DivideBy(block.divisor);
        block.determinant = block.first * block.second - Scalar{1, 0};
        return block.determinant.Magnitude() != 0;
    }

    XSYTRF_INLINE void Multipliers(int64_t k, int64_t width, int64_t row, const PivotBlock& block, Scalar& x,
                                   Scalar& y) const
    {
        const Scalar u = Load(row, k);
        if (width == 1)
        {
            x = u.DivideBy(block.divisor);
            return;
        }
        const Scalar v = Load(row, k + 1);
        x = (block.second * u - v).DivideBy(block.determinant).DivideBy(block.divisor);
        y = (block.first * v - u).DivideBy(block.determinant).DivideBy(block.divisor);
    }

    XSYTRF_INLINE void Update(int64_t k, int64_t width, const PivotBlock& block, int lane, int lanes) const
    {
        const int64_t start = k + width;
        for (int64_t row = start + lane; row < n; row += lanes)
        {
            Scalar x{}, y{};
            Multipliers(k, width, row, block, x, y);
            for (int64_t col = start; col <= row; ++col)
            {
                Scalar value = Load(row, col) - x * Load(col, k);
                if (width == 2)
                {
                    value = value - y * Load(col, k + 1);
                }
                Store(row, col, value);
            }
        }
        // All rows in the Schur update need the original pivot columns.
        Barrier();
        for (int64_t row = start + lane; row < n; row += lanes)
        {
            Scalar x{}, y{};
            Multipliers(k, width, row, block, x, y);
            Store(row, k, x);
            if (width == 2)
            {
                Store(row, k + 1, y);
            }
        }
    }

    template <typename Indices>
    XSYTRF_INLINE int Factor(Indices ipiv, int lane, int lanes) const
    {
        int info = 0;
        for (int64_t k = 0; k < n;)
        {
            const Pivot pivot = Choose(k, ipiv != nullptr);
            Barrier();
            if (lane == 0)
            {
                Interchange(k, pivot);
                if (ipiv != nullptr)
                {
                    const int64_t index = Physical(pivot.index) + 1;
                    ipiv[Physical(k)] = pivot.width == 1 ? index : -index;
                    if (pivot.width == 2)
                    {
                        ipiv[Physical(k + 1)] = -index;
                    }
                }
            }
            Barrier();
            PivotBlock block{};
            if (!PrepareBlock(k, pivot.width, block))
            {
                if (info == 0)
                {
                    info = static_cast<int>(Physical(k) + 1);
                }
            }
            else
            {
                Update(k, pivot.width, block, lane, lanes);
            }
            Barrier();
            k += pivot.width;
        }
        return info;
    }
};
}  // namespace Xsytrf

#undef XSYTRF_INLINE
