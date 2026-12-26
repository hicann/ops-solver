/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <array>
#include <complex>
#include <string_view>

#include "src/xtrtri/arch35/xtrtri_host.cpp"

namespace
{
int launches = 0;
constexpr auto LOWER = ACLSOLVER_FILL_MODE_LOWER;
constexpr auto NON_UNIT = ACLSOLVER_DIAG_NON_UNIT;
constexpr auto SUCCESS = ACLSOLVER_STATUS_SUCCESS;
constexpr auto INVALID = ACLSOLVER_STATUS_INVALID_VALUE;
constexpr auto FAILED = ACLSOLVER_STATUS_EXECUTION_FAILED;

bool UnknownSizeOutput(bool deviceSize)
{
    size_t device = 33;
    size_t host = 44;
    g_attr.location.type = 1;
    unknownAddress = deviceSize ? &device : &host;
    const auto status =
        aclsolverDnXtrtri_bufferSize(&launches, LOWER, NON_UNIT, 2, ACLSOLVER_R_64F, nullptr, 2, &device, &host);
    return status == SUCCESS && device == 0 && host == 4 * sizeof(double) && syncedStream == nullptr;
}

bool InvalidHostWorkspace(bool misaligned)
{
    alignas(double) unsigned char buffer[sizeof(double) + 1]{};
    void* work = misaligned ? buffer + 1 : nullptr;
    unknownAddress = work;
    double value = 4;
    int info = 99;
    const auto status = aclsolverDnXtrtri(&launches, LOWER, NON_UNIT, 1, ACLSOLVER_R_64F, &value, 1, nullptr, 0, work,
                                          sizeof(double), &info);
    return status == INVALID && info == -9 && value == 4;
}

// Use exact binary fractions and compare the entire padded, column-major allocation.
bool RealLower(std::string_view test)
{
    const bool singular = test == "singular";
    std::array<double, 12> a{2, 4, 0, 91, 92, 2, 2, 93, 94, 95, 1, 96};
    if (singular)
    {
        a[5] = 0;
        a[10] = 0;
    }
    const std::array<double, 12> inverse{0.5, -1, 2, 91, 92, 0.5, -1, 93, 94, 95, 1, 96};
    const auto expected = singular ? a : inverse;
    double work[9]{};
    if (test == "unknown_host_workspace")
        unknownAddress = work;
    else
        hostWorkspace = work;
    int info = -1;
    auto status = aclsolverDnXtrtri(&launches, LOWER, NON_UNIT, 3, ACLSOLVER_R_64F, a.data(), 4, nullptr, 0, work,
                                    sizeof(work), &info);
    return status == SUCCESS && info == (singular ? 2 : 0) && a == expected && syncedStream == &launches;
}

bool ComplexUpperUnit()
{
    using Z = std::complex<double>;
    std::array<Z, 12> a{91, 92, 93, 94, Z{0, 1}, 95, 96, 97, 2, Z{1, 1}, 98, 99};
    const std::array<Z, 12> inverse{91, 92, 93, 94, Z{0, -1}, 95, 96, 97, Z{-3, 1}, Z{-1, -1}, 98, 99};
    Z work[9]{};
    hostWorkspace = work;
    int info = -1;
    auto status = aclsolverDnXtrtri(&launches, ACLSOLVER_FILL_MODE_UPPER, ACLSOLVER_DIAG_UNIT, 3, ACLSOLVER_C_64F,
                                    a.data(), 4, nullptr, 0, work, sizeof(work), &info);
    return status == SUCCESS && info == 0 && a == inverse && syncedStream == &launches;
}

bool HostFailure(std::string_view test)
{
    double value = 4;
    double work = 0;
    int info = 99;
    hostWorkspace = &work;
    size_t bytes = sizeof(work);
    if (test == "device_instead_of_host")
        hostWorkspace = nullptr;
    else if (test == "short_host")
        --bytes;
    else if (test == "sync_failure")
        failSync = true;
    else if (test == "read_failure")
        failedDestination = &work;
    else if (test == "write_failure")
        failedDestination = &value;
    else if (test == "info_failure")
        failedDestination = &info;
    else
        return false;

    auto status =
        aclsolverDnXtrtri(&launches, LOWER, NON_UNIT, 1, ACLSOLVER_R_64F, &value, 1, nullptr, 0, &work, bytes, &info);
    if (test == "device_instead_of_host" || test == "short_host")
    {
        return status == INVALID && info == (test == "short_host" ? -10 : -9) && value == 4;
    }
    return status == FAILED && info == 99 && value == (test == "info_failure" ? 0.25 : 4.0);
}

bool Check(std::string_view test)
{
    if (test == "unknown_device_size_output" || test == "unknown_host_size_output")
        return UnknownSizeOutput(test == "unknown_device_size_output");
    if (test == "null_host_workspace" || test == "misaligned_host_workspace")
        return InvalidHostWorkspace(test == "misaligned_host_workspace");
    if (test == "real_lower" || test == "singular" || test == "unknown_host_workspace") return RealLower(test);
    if (test == "complex_upper_unit") return ComplexUpperUnit();
    int info = 99;
    float a = 4;
    float work = 0;
    if (test == "empty")
    {
        auto status = aclsolverDnXtrtri(&launches, LOWER, NON_UNIT, 0, ACLSOLVER_R_32F, nullptr, 1, nullptr, 0, nullptr,
                                        0, &info);
        return status == SUCCESS && info == 0;
    }
    if (test == "invalid_matrix")
        unknownAddress = &a;
    else if (test == "invalid_workspace")
        unknownAddress = &work;
    else if (test == "invalid_info")
        unknownAddress = &info;
    else if (test != "info_alias")
        return HostFailure(test);
    void* matrix = test == "info_alias" ? static_cast<void*>(&info) : static_cast<void*>(&a);
    auto status = aclsolverDnXtrtri(&launches, LOWER, NON_UNIT, 1, ACLSOLVER_R_32F, matrix, 1, &work, sizeof(work),
                                    nullptr, 0, &info);
    int expected = test == "invalid_matrix" ? -5 : (test == "invalid_workspace" ? -7 : 99);
    return status == INVALID && info == expected && a == 4;
}
}  // namespace

void LaunchXtrtri(XtrtriShape, void*, void*, int*, uint32_t, void*) { ++launches; }

extern "C" aclsolverStatus_t aclsolverGetStream(aclsolverHandle_t handle, aclrtStream* stream)
{
    *stream = handle;
    return SUCCESS;
}

int main(int argc, char** argv) { return argc == 2 && Check(argv[1]) && launches == 0 ? 0 : 1; }
