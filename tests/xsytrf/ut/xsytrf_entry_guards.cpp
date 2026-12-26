/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "cann_ops_solver.h"
#include "xsytrf/kernel/xsytrf_factor.hpp"
#include "xsytrf/kernel/xsytrf_launch.h"

#include <iostream>
#include <stdexcept>
#include <string>

namespace
{
void Require(bool condition, const char* message)
{
    if (!condition)
    {
        throw std::runtime_error(message);
    }
}
}  // namespace

extern "C" int CheckInvalidEnum(aclsolverHandle_t handle, void* matrix, int* info, int invalidUplo);

extern "C" aclsolverStatus_t aclsolverGetStream(aclsolverHandle_t, aclrtStream* stream)
{
    if (Mock::failGetStream)
    {
        return ACLSOLVER_STATUS_INTERNAL_ERROR;
    }
    *stream = Mock::stream;
    return ACLSOLVER_STATUS_SUCCESS;
}

void Xsytrf::Launch(void* stream, bool, bool, int64_t, float*, int64_t, int64_t*, int*)
{
    Require(stream == Mock::stream, "unexpected launch stream");
    ++Mock::launches;
}

namespace
{
using namespace Mock;
alignas(void*) int handle;
constexpr auto LOWER = ACLSOLVER_FILL_MODE_LOWER;
constexpr auto OK = ACLSOLVER_STATUS_SUCCESS;
constexpr auto INVALID = ACLSOLVER_STATUS_INVALID_VALUE;
constexpr auto FP32 = ACLSOLVER_R_32F;
constexpr auto FP64 = ACLSOLVER_R_64F;

void Query()
{
    size_t device = 33;
    size_t host = 44;
    stream = nullptr;
    auto query = [&](aclsolverDataType_t type, int64_t lda, const int64_t* ipiv) {
        return aclsolverDnXsytrf_bufferSize(&handle, nullptr, LOWER, 2, type, nullptr, lda, ipiv, type, &device, &host);
    };
    Require(query(FP64, INT64_MAX, pivots) == INVALID, "accepted overflowing matrix span");
    Require(device == 33 && host == 44, "failed query modified workspace sizes");
    Require(query(FP64, 5, nullptr) == OK && host == 4 * sizeof(double) && device == 0, "unexpected FP64 workspace");
    Require(query(ACLSOLVER_C_64F, 5, pivots) == OK && host == sizeof(matrix) + sizeof(pivots),
            "unexpected complex FP64 workspace");
    Require(query(FP32, 2, pivots) == OK && host == 0 && device == 0, "unexpected FP32 workspace");
    const auto mixed =
        aclsolverDnXsytrf_bufferSize(&handle, nullptr, LOWER, 2, FP32, nullptr, 2, nullptr, FP64, &device, &host);
    Require(mixed == ACLSOLVER_STATUS_NOT_SUPPORTED, "accepted mixed precision");
    const auto aliased =
        aclsolverDnXsytrf_bufferSize(&handle, nullptr, LOWER, 2, FP32, nullptr, 2, nullptr, FP32, &host, &host);
    Require(aliased == INVALID, "accepted aliased workspace outputs");
    const auto noDevice =
        aclsolverDnXsytrf_bufferSize(&handle, nullptr, LOWER, 2, FP32, nullptr, 2, nullptr, FP32, nullptr, &host);
    const auto noHost =
        aclsolverDnXsytrf_bufferSize(&handle, nullptr, LOWER, 2, FP32, nullptr, 2, nullptr, FP32, &device, nullptr);
    Require(noDevice == INVALID && noHost == INVALID, "accepted a missing workspace output");
}

void QueryNoContext()
{
    size_t device = 33;
    size_t host = 44;
    hasContext = false;
    const auto status =
        aclsolverDnXsytrf_bufferSize(&handle, nullptr, LOWER, 2, FP64, nullptr, 2, pivots, FP64, &device, &host);
    Require(status == ACLSOLVER_STATUS_NOT_INITIALIZED, "query ignored missing context");
    Require(device == 33 && host == 44, "failed environment check changed workspace sizes");
}

void WorkspaceLimit(aclsolverDataType_t type, int64_t n, size_t elementBytes)
{
    // n is the largest order whose matrix alone fits in PTRDIFF_MAX. Query only, no allocation.
    size_t device = 33;
    size_t host = 44;
    auto query = [&](int64_t order, const int64_t* ipiv)
    {
        return aclsolverDnXsytrf_bufferSize(&handle, nullptr, LOWER, order, type, nullptr, order, ipiv, type, &device,
                                            &host);
    };
    const size_t matrixBytes = static_cast<size_t>(n) * n * elementBytes;
    const size_t pivotBytes = static_cast<size_t>(n) * sizeof(int64_t);
    Require(query(n, nullptr) == OK && device == 0 && host == matrixBytes, "wrong maximum matrix size");
    Require(query(n + 1, nullptr) == INVALID && device == 0 && host == matrixBytes, "accepted oversized matrix");
    device = 33;
    host = 44;
    const auto status = query(n, pivots);
    // Only complex FP64 on a 32-bit Host crosses this limit when the pivots are added.
    if (PTRDIFF_MAX == INT32_MAX && type == ACLSOLVER_C_64F)
    {
        Require(status == INVALID && device == 33 && host == 44, "accepted overflowing pivot workspace");
        return;
    }
    Require(status == OK && device == 0 && host == matrixBytes + pivotBytes, "wrong maximum pivot workspace");
}

void Params()
{
    aclsolverParams_t params = nullptr;
    size_t device = 0;
    size_t host = 0;
    auto query = [&]() {
        return aclsolverDnXsytrf_bufferSize(&handle, params, LOWER, 1, FP32, nullptr, 1, nullptr, FP32, &device, &host);
    };
    Require(aclsolverDnCreateParams(&params) == OK, "create params failed");
    Require(query() == OK, "query rejected valid params");
    Require(aclsolverDnDestroyParams(params) == OK, "destroy params failed");
    Require(query() == INVALID, "query accepted destroyed params");
}

template <typename T>
void LargeComplexPivot(T large)
{
    using Scalar = Xsytrf::Value<T, true>;
    T data[8] = {large, large, large / 2, large / 2, 0, 0, 0, 0};
    const Xsytrf::Triangle<T, true, T*> lower{data, 2, 2, false};
    int64_t indices[2]{};
    Require(lower.Factor(indices, 0, 1) == 0, "large complex pivot factorization failed");
    Require(indices[0] == 1 && indices[1] == 2, "unexpected pivot indices");
    Require(data[2] == T(0.5) && data[3] == 0, "incorrect multiplier");
    Require(data[6] == -large / 4 && data[7] == -large / 4, "incorrect trailing diagonal");

    // A large numerator can overflow independently of the denominator.
    const Scalar quotient = Scalar{large, large}.DivideBy({large / 2, large / 2});
    Require(quotient.re == 2 && quotient.im == 0, "incorrect complex quotient");

    // Both unscaled norms would be infinite, hiding the need for a 2x2 pivot.
    lower.Store(1, 0, {Scalar::MAX_VALUE, Scalar::MAX_VALUE});
    lower.Store(1, 1, {});
    Require(lower.Choose(0, true).width == 2, "expected a 2x2 pivot");
}

void HostFactor(const std::string& scenario)
{
    double work[6]{};
    // Lower triangle of [[4,2],[2,3]] with a sentinel in the unused half.
    matrix[0] = 4;
    matrix[1] = 2;
    matrix[2] = 91;
    matrix[3] = 3;
    if (scenario == "read_failure")
        failCopyTo = work;
    else if (scenario == "write_failure")
        failCopyTo = matrix;
    else if (scenario == "pivot_failure")
        failCopyTo = pivots;
    else if (scenario == "info_failure")
        failCopyTo = &info;
    else if (scenario == "unknown_workspace")
        failAttributesFor = work;
    else
        Require(scenario == "real_lower", "unknown transfer scenario");

    const auto status = aclsolverDnXsytrf(&handle, nullptr, LOWER, 2, FP64, matrix, 2, pivots, FP64, nullptr, 0, work,
                                          sizeof(work), &info);
    Require(launches == 0 && matrix[2] == 91, "unexpected launch or upper triangle write");
    if (failCopyTo != nullptr)
    {
        Require(status == ACLSOLVER_STATUS_EXECUTION_FAILED && info == 99, "copy failure not propagated");
        Require(pivots[0] == (scenario == "info_failure" ? 1 : 0), "unexpected pivot write");
        Require(matrix[1] == (scenario == "read_failure" || scenario == "write_failure" ? 2 : 0.5),
                "incorrect transfer order");
        return;
    }
    Require(status == OK && info == 0, "real factorization failed");
    Require(matrix[0] == 4 && matrix[1] == 0.5 && matrix[3] == 2, "wrong real factors");
    Require(pivots[0] == 1 && pivots[1] == 2, "wrong pivots");
}

void QueryAddress(const std::string& scenario)
{
    size_t device = 33;
    size_t host = 44;
    if (scenario == "query_unknown_handle")
        failAttributesFor = &handle;
    else if (scenario == "query_unknown_device_size")
        failAttributesFor = &device;
    else if (scenario == "query_unknown_host_size")
        failAttributesFor = &host;
    else if (scenario == "query_handle_on_device")
        deviceAddress = &handle;
    else if (scenario == "query_device_size_on_device")
        deviceAddress = &device;
    else if (scenario == "query_host_size_on_device")
        deviceAddress = &host;
    else
        throw std::runtime_error("unknown query address scenario");

    const auto status =
        aclsolverDnXsytrf_bufferSize(&handle, nullptr, LOWER, 2, FP64, nullptr, 2, pivots, FP64, &device, &host);
    if (deviceAddress != nullptr)
    {
        Require(status == INVALID && device == 33 && host == 44, "accepted Device pointer in Host query");
        return;
    }
    Require(status == OK && device == 0 && host == 4 * sizeof(double) + sizeof(pivots), "wrong Host query result");
    if (scenario == "query_unknown_handle") HostFactor("real_lower");
}

void RejectAddress(const std::string& scenario)
{
    alignas(double) unsigned char storage[4 * sizeof(double) + 1]{};
    void* work = storage;
    int expectedInfo = -11;
    if (scenario == "reject_device_workspace")
        deviceAddress = work;
    else if (scenario == "reject_misaligned_workspace")
    {
        work = storage + 1;
        failAttributesFor = work;
    }
    else
    {
        Require(scenario == "reject_unknown_matrix", "unknown address rejection scenario");
        failAttributesFor = matrix;
        expectedInfo = -5;
    }
    const auto status = aclsolverDnXsytrf(&handle, nullptr, LOWER, 2, FP64, matrix, 2, nullptr, FP64, nullptr, 0, work,
                                          4 * sizeof(double), &info);
    Require(status == INVALID && info == expectedInfo && launches == 0, "wrong address rejection result");
}

void ComplexUpper()
{
    // With an ordinary transpose the Schur complement is 3 - (2i)^2 / 4.
    const double input[] = {3, 0, 91, 92, 0, 2, 4, 0};
    const double expected[] = {4, 0, 91, 92, 0, 0.5, 4, 0};
    std::copy_n(input, 8, matrix);
    double work[8]{};
    constexpr auto type = ACLSOLVER_C_64F;
    const auto status = aclsolverDnXsytrf(&handle, nullptr, ACLSOLVER_FILL_MODE_UPPER, 2, type, matrix, 2, nullptr,
                                          type, nullptr, 0, work, sizeof(work), &info);
    Require(status == OK && info == 0 && launches == 0, "complex factorization failed");
    Require(std::equal(expected, expected + 8, matrix), "wrong transpose or unused triangle write");
}

void PivotBlock(const std::string& scenario)
{
    using Lower = Xsytrf::Triangle<double, true, double*>;
    double data[18]{};
    const Lower lower{data, 3, 3, false};
    int64_t indices[3]{};
    if (scenario == "degenerate_block")
    {
        Lower::PivotBlock block{};
        Require(!lower.PrepareBlock(0, 1, block), "accepted a zero scalar pivot");
        Require(!lower.PrepareBlock(0, 2, block), "accepted a zero off-diagonal");
        lower.Store(0, 0, {1, 0});
        lower.Store(1, 0, {1, 0});
        lower.Store(1, 1, {1, 0});
        Require(!lower.PrepareBlock(0, 2, block), "accepted a zero determinant");
        return;
    }
    // The first interchange moves row 3 to position 2. The trailing multiplier is i / (2i).
    lower.Store(2, 0, {0, 2});
    lower.Store(2, 1, {0, 1});
    lower.Store(1, 1, {4, 0});
    Require(lower.Factor(indices, 0, 1) == 0, "2x2 pivot failed");
    Require(indices[0] == -3 && indices[1] == -3 && indices[2] == 3, "wrong paired pivot");
    const auto x = lower.Load(2, 0);
    Require(x.re == 0.5 && x.im == 0 && lower.Load(2, 1).Magnitude() == 0, "wrong block multipliers");
    Require(lower.Load(2, 2).re == 4, "wrong trailing update");
}

void ComplexRowMax()
{
    // First column maximum is 2, but the corresponding row maximum is 4.
    // Retain the first pivot, then exchange the two remaining diagonal entries.
    float data[18]{};
    const Xsytrf::Triangle<float, true, float*> lower{data, 3, 3, false};
    lower.Store(0, 0, {1, 0});
    lower.Store(1, 0, {0, 2});
    lower.Store(1, 1, {-4, 0});
    lower.Store(2, 1, {0, 4});
    lower.Store(2, 2, {8, 0});
    int64_t indices[3]{};
    Require(lower.Factor(indices, 0, 1) == 0, "complex row maximum factorization failed");
    Require(indices[0] == 1 && indices[1] == 3 && indices[2] == 3, "wrong pivot retention or interchange");
    const float expected[] = {1, 0, 0, 2, 0, 0, 0, 0, 8, 0, 0, 0.5F, 0, 0, 0, 0, 2, 0};
    Require(std::equal(data, data + 18, expected), "wrong complex factors after interchange");
}

void RealPivot(const std::string& scenario)
{
    double data[16]{};
    const Xsytrf::Triangle<double, false, double*> lower{data, 4, 4, false};
    if (scenario == "singular")
    {
        data[0] = 1;
        data[10] = 2;
        Require(lower.Factor(static_cast<int64_t*>(nullptr), 0, 1) == 2, "first zero pivot was not reported");
        return;
    }
    Require(scenario == "swap", "unknown real pivot scenario");
    data[2] = 2;
    data[5] = 3;
    data[10] = 4;
    data[15] = 6;
    int64_t indices[4]{};
    const int64_t expected[] = {3, 2, 3, 4};
    Require(lower.Factor(indices, 0, 1) == 0, "nonadjacent interchange failed");
    Require(std::equal(indices, indices + 4, expected), "unexpected real pivots");
    Require(data[0] == 4 && data[2] == 0.5 && data[5] == 3 && data[10] == -1 && data[15] == 6, "wrong factors");
}

void GuardFailure(const std::string& scenario)
{
    double work[6]{};
    auto expected = INVALID;
    int expectedInfo = 99;
    if (scenario == "no_context")
    {
        hasContext = false;
        expected = ACLSOLVER_STATUS_NOT_INITIALIZED;
    }
    else if (scenario == "wrong_soc")
    {
        soc = "Ascend910B";
        expected = ACLSOLVER_STATUS_ARCH_MISMATCH;
    }
    else if (scenario == "null_handle")
        expected = ACLSOLVER_STATUS_HANDLE_IS_NULLPTR;
    else if (scenario == "negative_n")
        expectedInfo = -3;
    else if (scenario == "short_lda")
        expectedInfo = -6;
    else if (scenario == "missing_work")
        expectedInfo = -11;
    else if (scenario == "get_stream")
    {
        failGetStream = true;
        expected = ACLSOLVER_STATUS_INTERNAL_ERROR;
    }
    else if (scenario == "range")
    {
        failRangeFor = matrix;
        expectedInfo = -5;
    }
    else
        Require(scenario == "host_info", "unknown guard scenario");
    int hostInfo = 89;
    const auto status = aclsolverDnXsytrf(
        scenario == "null_handle" ? nullptr : &handle, nullptr, LOWER, scenario == "negative_n" ? -1 : 2, FP64, matrix,
        scenario == "short_lda" ? 1 : 2, pivots, FP64, nullptr, 0, scenario == "missing_work" ? nullptr : work,
        sizeof(work), scenario == "host_info" ? &hostInfo : &info);
    Require(status == expected && info == expectedInfo && hostInfo == 89 && launches == 0, "wrong guard result");
}

void Execute(const std::string& scenario)
{
    double work[6]{};
    auto run = [&](aclsolverDataType_t type, int64_t n, void* a, int64_t* ipiv, size_t bytes)
    {
        return aclsolverDnXsytrf(&handle, nullptr, LOWER, n, type, a, n == 0 ? 1 : n, ipiv, type, nullptr, 0, work,
                                 bytes, &info);
    };
    if (scenario == "stream")
    {
        stream = nullptr;
        Require(run(FP32, 2, matrix, pivots, 0) == INVALID && info == 99, "unexpected null stream result");
    }
    else if (scenario == "size")
    {
        Require(run(FP64, 2, matrix, pivots, sizeof(work) - 1) == INVALID && info == -12, "short workspace");
    }
    else if (scenario == "address")
    {
        Require(run(FP32, 2, work, nullptr, 0) == INVALID && info == -5, "host matrix");
        Require(run(FP32, 5, matrix, nullptr, 0) == INVALID && info == -5, "short matrix");
        Require(run(FP32, 3, matrix, pivots, 0) == INVALID && info == -7, "short pivot array");
        Require(run(FP32, 2, matrix, reinterpret_cast<int64_t*>(matrix), 0) == INVALID && info == -7,
                "matrix overlaps pivots");
        Require(run(FP32, 2, &info, nullptr, 0) == INVALID && info == -7, "aliased info was modified");
    }
    else if (scenario == "empty")
    {
        Require(run(FP64, 0, nullptr, nullptr, 0) == OK && info == 0, "empty problem failed");
    }
    else if (scenario == "launch")
    {
        launchError = 1;
        Require(run(FP32, 2, matrix, pivots, 0) == ACLSOLVER_STATUS_EXECUTION_FAILED && launches == 1,
                "unexpected launch failure result");
        return;
    }
    else
    {
        Require(scenario == "sync", "unknown scenario");
        syncError = 1;
        Require(run(FP64, 2, matrix, pivots, sizeof(work)) == ACLSOLVER_STATUS_EXECUTION_FAILED && info == 99,
                "unexpected synchronization failure result");
        Require(run(FP64, -1, matrix, pivots, sizeof(work)) == ACLSOLVER_STATUS_EXECUTION_FAILED && info == 99,
                "argument error overwrote info after a failed synchronization");
    }
    Require(launches == 0, "unexpected kernel launch");
}
void RunCase(const std::string& scenario)
{
    if (scenario == "query")
        Query();
    else if (scenario == "query_no_context")
        QueryNoContext();
    else if (scenario.rfind("query_", 0) == 0)
        QueryAddress(scenario);
    else if (scenario.rfind("reject_", 0) == 0)
        RejectAddress(scenario);
    else if (scenario == "workspace_limit")
    {
        WorkspaceLimit(FP64, PTRDIFF_MAX == INT32_MAX ? 16383 : 1073741823, sizeof(double));
        WorkspaceLimit(ACLSOLVER_C_64F, PTRDIFF_MAX == INT32_MAX ? 11585 : 759250124, 2 * sizeof(double));
    }
    else if (scenario == "invalid_uplo" || scenario == "invalid_type")
    {
        const int valid = CheckInvalidEnum(&handle, matrix, &info, scenario == "invalid_uplo");
        Require(valid && launches == 0, "wrong invalid enum result");
    }
    else if (scenario == "params")
        Params();
    else if (scenario == "large_complex_pivot")
    {
        LargeComplexPivot(2.0e38f);
        LargeComplexPivot(1.0e308);
    }
    else if (scenario == "complex_upper")
        ComplexUpper();
    else if (scenario == "complex_row_max")
        ComplexRowMax();
    else if (scenario == "block_swap" || scenario == "degenerate_block")
        PivotBlock(scenario);
    else if (scenario.rfind("real_", 0) == 0)
        RealPivot(scenario.substr(5));
    else if (scenario.rfind("guard_", 0) == 0)
        GuardFailure(scenario.substr(6));
    else if (scenario.rfind("host_", 0) == 0)
        HostFactor(scenario.substr(5));
    else
        Execute(scenario);
}
}  // namespace

int main(int argc, char** argv)
{
    try
    {
        Require(argc == 2, "expected one scenario");
        RunCase(argv[1]);
    }
    catch (const std::runtime_error& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
