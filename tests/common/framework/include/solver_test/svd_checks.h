/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
 * an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
 * specific language governing permissions and limitations under the License.
 */

/*!
 * \file svd_checks.h
 * \brief SVD 一致性的与设备无关的数学检查：奇异值、半酉性/酉性、A = U·Σ·V^H 重构。
 *
 * 所有计算都在 CPU 上提升到 double / complex<double> 精度进行，避免检查代码自身的舍入误差。
 * 矩阵均以列主序存储并支持独立的 leading dimension（用于覆盖设备侧 padding 不干扰有效数据）。
 */

#ifndef TESTS_COMMON_FRAMEWORK_INCLUDE_SOLVER_TEST_SVD_CHECKS_H
#define TESTS_COMMON_FRAMEWORK_INCLUDE_SOLVER_TEST_SVD_CHECKS_H

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

#include "solver_test/framework.h"

namespace solver_test::checks
{
// 单精度 Jacobi SVD 的一致性容差：收敛判据在设备上以 float 计算（默认容差为 FLT_EPSILON），
// 这里留出约 1e-3 量级的裕量，用于覆盖不同旋转顺序及零奇异值补空间带来的差异。
constexpr double kSvdRelativeTolerance = 1.0e-3;

namespace detail
{
inline double Conj(double value) { return value; }
inline std::complex<double> Conj(const std::complex<double>& value) { return std::conj(value); }
}  // namespace detail

// max_{i,j} | (Q^H·Q)_{i,j} - δ_{i,j} |，其中 Q 为 rows×cols（前导维 ldq）。
// rows == cols 时即判断方阵是否酉（正交），cols <= rows 时判断列是否半酉（标准正交）。
template <typename T>
double UnitarityDefect(const std::vector<T>& q, std::size_t ldq, std::size_t rows, std::size_t cols)
{
    using P = PromotedT<T>;
    double worst = 0.0;
    for (std::size_t j = 0; j < cols; ++j)
    {
        for (std::size_t i = 0; i < cols; ++i)
        {
            P dot{};
            for (std::size_t r = 0; r < rows; ++r)
            {
                dot += detail::Conj(ReadElement<T>(q, ldq, r, i)) * ReadElement<T>(q, ldq, r, j);
            }
            const double error = std::abs(dot - (i == j ? P{1} : P{}));
            if (std::isnan(error))
            {
                return std::numeric_limits<double>::quiet_NaN();
            }
            worst = std::max(worst, error);
        }
    }
    return worst;
}

// 计算 A 与 U(:,0:k)·diag(S)·V(:,0:k)^H（k = min(m, n)）之间的 Frobenius 相对误差；
// 原矩阵为零矩阵时返回绝对误差 ‖A − UΣV^H‖_F。只读取前 k 列 U 与前 k 列 V，
// 因此同时适用于 full（econ=0，U 为 m×m、V 为 n×n）与 econ（econ=1）输出。
template <typename T>
double ReconstructionRelativeError(const std::vector<T>& a, std::size_t lda, std::size_t m, std::size_t n,
                                   const std::vector<T>& u, std::size_t ldu,
                                   const std::vector<typename TypeTraits<T>::Real>& s, const std::vector<T>& v,
                                   std::size_t ldv)
{
    using P = PromotedT<T>;
    using R = typename TypeTraits<T>::Real;
    const std::size_t k = std::min(m, n);
    if (s.size() < k)
    {
        return std::numeric_limits<double>::infinity();
    }
    double diffNorm2 = 0.0;
    double aNorm2 = 0.0;
    for (std::size_t col = 0; col < n; ++col)
    {
        for (std::size_t row = 0; row < m; ++row)
        {
            P reconstructed{};
            for (std::size_t j = 0; j < k; ++j)
            {
                const P sigma = static_cast<R>(s[j]);
                reconstructed += ReadElement<T>(u, ldu, row, j) * sigma * detail::Conj(ReadElement<T>(v, ldv, col, j));
            }
            const P original = ReadElement<T>(a, lda, row, col);
            const double diffMagnitude = std::abs(reconstructed - original);
            const double originalMagnitude = std::abs(original);
            diffNorm2 += diffMagnitude * diffMagnitude;
            aNorm2 += originalMagnitude * originalMagnitude;
        }
    }
    const double diffNorm = std::sqrt(diffNorm2);
    if (std::isnan(diffNorm))
    {
        return diffNorm;
    }
    return aNorm2 > 0.0 ? diffNorm / std::sqrt(aNorm2) : diffNorm;
}

// 奇异值数组是否非递增（降序）。允许 1e-12 的浮点抖动。
template <typename Real>
bool IsDescendingSingularValues(const std::vector<Real>& s)
{
    for (std::size_t i = 1; i < s.size(); ++i)
    {
        if (s[i] > s[i - 1] + Real{1e-12})
        {
            return false;
        }
    }
    return true;
}
}  // namespace solver_test::checks

#endif  // TESTS_COMMON_FRAMEWORK_INCLUDE_SOLVER_TEST_SVD_CHECKS_H
