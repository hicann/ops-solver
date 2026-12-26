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

#ifndef TESTS_COMMON_GESVDJ_CONTRACT_TEST_H
#define TESTS_COMMON_GESVDJ_CONTRACT_TEST_H
#include "gesvdj_lapack_test.h"

namespace solver_test::gesvdj_test
{
// 初始（尚未求解）时 GetResidual / GetSweeps 返回 0；求解后返回有限残差与不超过 maxSweeps 的步数。
template <typename T>
void RunSingleResidualSweepsTest(device::Session& session)
{
    using Api = GesvdjApi<T>;
    InfoGuard params;
    double residual = -1.0;
    int sweeps = -1;
    ASSERT_EQ(aclsolverDnXgesvdjGetResidual(session.Handle(), params.Get(), &residual), ACLSOLVER_STATUS_SUCCESS);
    ASSERT_EQ(aclsolverDnXgesvdjGetSweeps(session.Handle(), params.Get(), &sweeps), ACLSOLVER_STATUS_SUCCESS);
    EXPECT_EQ(residual, 0.0);
    EXPECT_EQ(sweeps, 0);

    constexpr int m = 5;
    constexpr int n = 4;
    constexpr int lda = m + 1;
    constexpr int ldu = m + 2;
    constexpr int ldv = n + 1;
    constexpr int maxSweeps = 200;
    ASSERT_EQ(aclsolverDnXgesvdjSetMaxSweeps(params.Get(), maxSweeps), ACLSOLVER_STATUS_SUCCESS);

    const std::vector<T> compact = MakeInput<T>(InputKind::kRandom, m, n, 777U);
    std::vector<T> hostA(lda * n, Sentinel<T>());
    for (int col = 0; col < n; ++col)
    {
        for (int row = 0; row < m; ++row)
        {
            hostA[row + lda * col] = compact[row + m * col];
        }
    }
    device::Buffer bufA(hostA.size() * sizeof(T));
    device::Buffer bufS(n * sizeof(float));
    device::Buffer bufU(ldu * m * sizeof(T));
    device::Buffer bufV(ldv * n * sizeof(T));
    device::Buffer bufInfo(sizeof(int));
    device::UploadVector(bufA, hostA);
    int lwork = 0;
    ASSERT_EQ(Api::BufferSize(session.Handle(), ACLSOLVER_EIG_MODE_VECTOR, 1, m, n, AsDeviceConst<T>(bufA.Get()), lda,
                              nullptr, AsDeviceConst<T>(bufU.Get()), ldu, AsDeviceConst<T>(bufV.Get()), ldv, &lwork,
                              params.Get()),
              ACLSOLVER_STATUS_SUCCESS);
    device::Buffer bufWork(static_cast<std::size_t>(lwork) * sizeof(T));

    ASSERT_EQ(Api::Execute(session.Handle(), ACLSOLVER_EIG_MODE_VECTOR, 1, m, n, AsDevice<T>(bufA.Get()), lda,
                           static_cast<float*>(bufS.Get()), AsDevice<T>(bufU.Get()), ldu, AsDevice<T>(bufV.Get()), ldv,
                           AsDevice<T>(bufWork.Get()), lwork, static_cast<int*>(bufInfo.Get()), params.Get()),
              ACLSOLVER_STATUS_SUCCESS);

    ASSERT_EQ(aclsolverDnXgesvdjGetResidual(session.Handle(), params.Get(), &residual), ACLSOLVER_STATUS_SUCCESS);
    ASSERT_EQ(aclsolverDnXgesvdjGetSweeps(session.Handle(), params.Get(), &sweeps), ACLSOLVER_STATUS_SUCCESS);
    EXPECT_TRUE(std::isfinite(residual) && residual >= 0.0 && residual < 0.1);
    EXPECT_GE(sweeps, 0);
    EXPECT_LE(sweeps, maxSweeps);
    EXPECT_EQ(device::DownloadVector<int>(bufInfo, 1).at(0), 0);
}

// maxSweeps=0（或过小）导致不收敛：返回 SUCCESS，info=min(m,n)+1，sweeps 不超过 maxSweeps。
template <typename T>
void RunSingleNonConvergenceTest(device::Session& session, int m, int n, int maxSweeps, int expectedSweepsCheck)
{
    using Api = GesvdjApi<T>;
    const int k = std::min(m, n);
    InfoGuard params;
    ASSERT_EQ(aclsolverDnXgesvdjSetMaxSweeps(params.Get(), maxSweeps), ACLSOLVER_STATUS_SUCCESS);

    const std::vector<T> compact = MakeInput<T>(InputKind::kRandom, m, n, 4242U);
    std::vector<T> hostA(compact);
    device::Buffer bufA(hostA.size() * sizeof(T));
    device::Buffer bufS(k * sizeof(float));
    device::Buffer bufU(m * m * sizeof(T));
    device::Buffer bufV(n * n * sizeof(T));
    device::Buffer bufInfo(sizeof(int));
    device::UploadVector(bufA, hostA);
    int lwork = 0;
    ASSERT_EQ(Api::BufferSize(session.Handle(), ACLSOLVER_EIG_MODE_VECTOR, 0, m, n, AsDeviceConst<T>(bufA.Get()), m,
                              static_cast<const float*>(bufS.Get()), AsDeviceConst<T>(bufU.Get()), m,
                              AsDeviceConst<T>(bufV.Get()), n, &lwork, params.Get()),
              ACLSOLVER_STATUS_SUCCESS);
    device::Buffer bufWork(static_cast<std::size_t>(lwork) * sizeof(T));

    ASSERT_EQ(Api::Execute(session.Handle(), ACLSOLVER_EIG_MODE_VECTOR, 0, m, n, AsDevice<T>(bufA.Get()), m,
                           static_cast<float*>(bufS.Get()), AsDevice<T>(bufU.Get()), m, AsDevice<T>(bufV.Get()), n,
                           AsDevice<T>(bufWork.Get()), lwork, static_cast<int*>(bufInfo.Get()), params.Get()),
              ACLSOLVER_STATUS_SUCCESS);
    session.Synchronize();

    EXPECT_EQ(device::DownloadVector<int>(bufInfo, 1).at(0), k + 1);
    double residual = -1.0;
    int sweeps = -1;
    ASSERT_EQ(aclsolverDnXgesvdjGetResidual(session.Handle(), params.Get(), &residual), ACLSOLVER_STATUS_SUCCESS);
    ASSERT_EQ(aclsolverDnXgesvdjGetSweeps(session.Handle(), params.Get(), &sweeps), ACLSOLVER_STATUS_SUCCESS);
    EXPECT_TRUE(std::isfinite(residual) && residual >= 0.0);
    EXPECT_EQ(sweeps, expectedSweepsCheck);
}

template <typename T>
void CheckShortWorkspaceAlias(device::Session& session, InfoGuard& params, device::Buffer& bufA, device::Buffer& bufS)
{
    using Api = GesvdjApi<T>;
    // The last required element still belongs to work when lwork is one short.
    int required = 0;
    ASSERT_EQ(Api::BufferSize(session.Handle(), ACLSOLVER_EIG_MODE_NOVECTOR, 0, 2, 2, nullptr, 2, nullptr, nullptr, 2,
                              nullptr, 2, &required, params.Get()),
              ACLSOLVER_STATUS_SUCCESS);
    ASSERT_GT(required, 0);
    device::Buffer shortWork(required * sizeof(T));
    const std::vector<T> sentinel(required, Sentinel<T>());
    device::UploadVector(shortWork, sentinel);
    auto* tail = AsDevice<T>(shortWork.Get()) + required - 1;
    for (auto config : {params.Get(), static_cast<aclsolverGesvdjInfo_t>(nullptr)})
    {
        EXPECT_EQ(Api::Execute(session.Handle(), ACLSOLVER_EIG_MODE_NOVECTOR, 0, 2, 2, AsDevice<T>(bufA.Get()), 2,
                               static_cast<float*>(bufS.Get()), nullptr, 2, nullptr, 2, AsDevice<T>(shortWork.Get()),
                               required - 1, reinterpret_cast<int*>(tail), config),
                  ACLSOLVER_STATUS_INVALID_VALUE);
        EXPECT_EQ(device::DownloadVector<T>(shortWork, required), sentinel);
    }
}

// jobz=N 时 U/V 允许传 nullptr（不写入向量）。
template <typename T>
void RunSingleValuesOnlyNullUVTest(device::Session& session)
{
    using Api = GesvdjApi<T>;
    constexpr int m = 5;
    constexpr int n = 3;
    InfoGuard params;
    const std::vector<T> a = MakeInput<T>(InputKind::kRandom, m, n, 8888U);
    device::Buffer bufA(a.size() * sizeof(T));
    device::Buffer bufS(n * sizeof(float));
    device::Buffer bufInfo(sizeof(int));
    device::UploadVector(bufA, a);

    int lwork = 0;
    // 查询允许 A/S/U/V 传 nullptr。
    ASSERT_EQ(Api::BufferSize(session.Handle(), ACLSOLVER_EIG_MODE_NOVECTOR, 1, m, n, nullptr, m, nullptr, nullptr, m,
                              nullptr, n, &lwork, params.Get()),
              ACLSOLVER_STATUS_SUCCESS);
    ASSERT_GT(lwork, 0);
    device::Buffer bufWork(static_cast<std::size_t>(lwork) * sizeof(T));
    ASSERT_NO_FATAL_FAILURE(CheckShortWorkspaceAlias<T>(session, params, bufA, bufS));
    EXPECT_EQ(Api::Execute(session.Handle(), ACLSOLVER_EIG_MODE_NOVECTOR, 1, m, n, AsDevice<T>(bufA.Get()), m,
                           static_cast<float*>(bufS.Get()), nullptr, m, nullptr, n, AsDevice<T>(bufWork.Get()), lwork,
                           static_cast<int*>(bufA.Get()), params.Get()),
              ACLSOLVER_STATUS_INVALID_VALUE);
    EXPECT_EQ(device::DownloadVector<T>(bufA, a.size()), a);
    ASSERT_EQ(Api::Execute(session.Handle(), ACLSOLVER_EIG_MODE_NOVECTOR, 1, m, n, AsDevice<T>(bufA.Get()), m,
                           static_cast<float*>(bufS.Get()), nullptr, m, nullptr, n, AsDevice<T>(bufWork.Get()), lwork,
                           static_cast<int*>(bufInfo.Get()), params.Get()),
              ACLSOLVER_STATUS_SUCCESS);
    session.Synchronize();
    EXPECT_EQ(device::DownloadVector<int>(bufInfo, 1).at(0), 0);
    const auto ref = reference::Gesvd<T>(a, m, n, reference::SvdJob::kNoVectors);
    const std::vector<float> s = device::DownloadVector<float>(bufS, n);
    for (int i = 0; i < n; ++i)
    {
        EXPECT_NEAR(s[i], ref.s[i], 0.01F * ref.s[0]);
    }
}

// 不绑定 stream 的句柄也能执行工作区查询；params 必须为非空 Host 指针。
template <typename T>
void RunWorkspaceQueryContractTest(device::Session& session)
{
    using Api = GesvdjApi<T>;
    (void)session;
    int lwork = -1;
    {
        InfoGuard params;
        // 新建一个未绑定 stream 的句柄；查询不应要求 stream，也不应读取任何数据指针。
        aclsolverHandle_t unboundHandle = nullptr;
        ASSERT_EQ(aclsolverCreate(&unboundHandle), ACLSOLVER_STATUS_SUCCESS);
        ASSERT_NE(unboundHandle, nullptr);
        EXPECT_EQ(Api::BufferSize(unboundHandle, ACLSOLVER_EIG_MODE_VECTOR, 1, 5, 3, nullptr, 5, nullptr, nullptr, 5,
                                  nullptr, 3, &lwork, params.Get()),
                  ACLSOLVER_STATUS_SUCCESS);
        EXPECT_GT(lwork, 0);
        EXPECT_EQ(Api::BufferSize(unboundHandle, ACLSOLVER_EIG_MODE_NOVECTOR, 0, 3, 6, nullptr, 3, nullptr, nullptr, 3,
                                  nullptr, 6, &lwork, params.Get()),
                  ACLSOLVER_STATUS_SUCCESS);
        EXPECT_GT(lwork, 0);
        aclsolverDestroy(unboundHandle);
    }
    // 参数校验：空 handle / 空 params 查询。
    EXPECT_EQ(Api::BufferSize(nullptr, ACLSOLVER_EIG_MODE_VECTOR, 0, 4, 4, nullptr, 4, nullptr, nullptr, 4, nullptr, 4,
                              &lwork, nullptr),
              ACLSOLVER_STATUS_HANDLE_IS_NULLPTR);
}

// batchSize=0：不访问数据/info 指针（全部可传 nullptr），成功后查询结果返回 NOT_SUPPORTED。
template <typename T>
void RunBatchedZeroBatchTest(device::Session& session)
{
    using Api = GesvdjApi<T>;
    InfoGuard params;
    int lwork = -1;
    ASSERT_EQ(Api::BatchedBufferSize(session.Handle(), ACLSOLVER_EIG_MODE_VECTOR, 4, 3, nullptr, 4, nullptr, nullptr, 4,
                                     nullptr, 3, &lwork, params.Get(), 0),
              ACLSOLVER_STATUS_SUCCESS);
    EXPECT_EQ(lwork, 0);

    ASSERT_EQ(Api::BatchedExecute(session.Handle(), ACLSOLVER_EIG_MODE_VECTOR, 4, 3, nullptr, 4, nullptr, nullptr, 4,
                                  nullptr, 3, nullptr, 0, nullptr, params.Get(), 0),
              ACLSOLVER_STATUS_SUCCESS);
    double residual = -1.0;
    int sweeps = -1;
    EXPECT_EQ(aclsolverDnXgesvdjGetResidual(session.Handle(), params.Get(), &residual), ACLSOLVER_STATUS_NOT_SUPPORTED);
    EXPECT_EQ(aclsolverDnXgesvdjGetSweeps(session.Handle(), params.Get(), &sweeps), ACLSOLVER_STATUS_NOT_SUPPORTED);

    device::Buffer bufInfo(sizeof(int));
    const int sentinel = 9876;
    bufInfo.Upload(&sentinel, sizeof(int));
    const auto execute = [&](int rows, aclsolverGesvdjInfo_t config, int batch)
    {
        return Api::BatchedExecute(session.Handle(), ACLSOLVER_EIG_MODE_VECTOR, rows, 3, nullptr, 4, nullptr, nullptr,
                                   4, nullptr, 3, nullptr, 0, static_cast<int*>(bufInfo.Get()), config, batch);
    };
    EXPECT_EQ(execute(4, nullptr, 0), ACLSOLVER_STATUS_INVALID_VALUE);
    EXPECT_EQ(device::DownloadVector<int>(bufInfo, 1).at(0), sentinel);
    EXPECT_EQ(execute(-1, params.Get(), 0), ACLSOLVER_STATUS_INVALID_VALUE);
    EXPECT_EQ(device::DownloadVector<int>(bufInfo, 1).at(0), sentinel);

    // 负 batchSize 在工作区查询与执行入口都应被 INVALID_VALUE 拒绝。
    EXPECT_EQ(Api::BatchedBufferSize(session.Handle(), ACLSOLVER_EIG_MODE_VECTOR, 4, 3, nullptr, 4, nullptr, nullptr, 4,
                                     nullptr, 3, &lwork, params.Get(), -1),
              ACLSOLVER_STATUS_INVALID_VALUE);
    EXPECT_EQ(execute(4, params.Get(), -1), ACLSOLVER_STATUS_INVALID_VALUE);
    EXPECT_EQ(device::DownloadVector<int>(bufInfo, 1).at(0), -15);
}

template <typename T>
std::vector<T> MakeAlternatingBatch(int m, int n, int batch)
{
    std::vector<T> hostA(m * n * batch, T{});
    for (int b = 0; b < batch; ++b)
    {
        if (b % 2 == 0)
        {
            const std::vector<T> diag = MakeInput<T>(InputKind::kDiagonal, m, n, 300U + static_cast<std::uint64_t>(b));
            std::copy(diag.begin(), diag.end(), hostA.begin() + static_cast<std::ptrdiff_t>(b * m * n));
        }
        else
        {
            const std::vector<T> dense = MakeInput<T>(InputKind::kRandom, m, n, 500U + static_cast<std::uint64_t>(b));
            std::copy(dense.begin(), dense.end(), hostA.begin() + static_cast<std::ptrdiff_t>(b * m * n));
        }
    }
    return hostA;
}

// 逐批 info：混合对角矩阵（0 sweep 即收敛，info=0）与非对角随机矩阵（info=min(m,n)+1）。
template <typename T>
void RunBatchedPerMatrixInfoTest(device::Session& session)
{
    using Api = GesvdjApi<T>;
    constexpr int m = 3;
    constexpr int n = 3;
    constexpr int batch = 4;
    constexpr int k = 3;

    InfoGuard params;
    ASSERT_EQ(aclsolverDnXgesvdjSetMaxSweeps(params.Get(), 0), ACLSOLVER_STATUS_SUCCESS);
    ASSERT_EQ(aclsolverDnXgesvdjSetSortEig(params.Get(), 1), ACLSOLVER_STATUS_SUCCESS);

    const auto hostA = MakeAlternatingBatch<T>(m, n, batch);
    device::Buffer bufA(hostA.size() * sizeof(T));
    device::Buffer bufS(k * batch * sizeof(float));
    device::Buffer bufU(m * m * batch * sizeof(T));
    device::Buffer bufV(n * n * batch * sizeof(T));
    device::Buffer bufInfo(batch * sizeof(int));
    device::UploadVector(bufA, hostA);
    std::vector<int> hostInfo(batch, -999);
    device::UploadVector(bufInfo, hostInfo);

    int lwork = 0;
    ASSERT_EQ(Api::BatchedBufferSize(session.Handle(), ACLSOLVER_EIG_MODE_VECTOR, m, n, nullptr, m, nullptr, nullptr, m,
                                     nullptr, n, &lwork, params.Get(), batch),
              ACLSOLVER_STATUS_SUCCESS);
    ASSERT_GT(lwork, 0);
    device::Buffer bufWork(static_cast<std::size_t>(lwork) * sizeof(T));

    ASSERT_EQ(
        Api::BatchedExecute(session.Handle(), ACLSOLVER_EIG_MODE_VECTOR, m, n, AsDevice<T>(bufA.Get()), m,
                            static_cast<float*>(bufS.Get()), AsDevice<T>(bufU.Get()), m, AsDevice<T>(bufV.Get()), n,
                            AsDevice<T>(bufWork.Get()), lwork, static_cast<int*>(bufInfo.Get()), params.Get(), batch),
        ACLSOLVER_STATUS_SUCCESS);
    session.Synchronize();

    const std::vector<int> infos = device::DownloadVector<int>(bufInfo, batch);
    ASSERT_EQ(infos.size(), static_cast<std::size_t>(batch));
    for (int b = 0; b < batch; ++b)
    {
        EXPECT_EQ(infos[static_cast<std::size_t>(b)], b % 2 == 0 ? 0 : k + 1) << "batch index " << b;
    }

    double residual = 0.0;
    int sweeps = 0;
    EXPECT_EQ(aclsolverDnXgesvdjGetResidual(session.Handle(), params.Get(), &residual), ACLSOLVER_STATUS_NOT_SUPPORTED);
    EXPECT_EQ(aclsolverDnXgesvdjGetSweeps(session.Handle(), params.Get(), &sweeps), ACLSOLVER_STATUS_NOT_SUPPORTED);
}

// batched 工作区按 batchSize 成比例提供总工作区：batch=1 与 batch=N 查询后均能按返回值执行成功。
template <typename T>
void RunBatchedWorkspaceScalingTest(device::Session& session)
{
    using Api = GesvdjApi<T>;
    InfoGuard params;
    int lwork1 = 0;
    int lwork3 = 0;
    ASSERT_EQ(Api::BatchedBufferSize(session.Handle(), ACLSOLVER_EIG_MODE_VECTOR, 4, 3, nullptr, 4, nullptr, nullptr, 4,
                                     nullptr, 3, &lwork1, params.Get(), 1),
              ACLSOLVER_STATUS_SUCCESS);
    ASSERT_EQ(Api::BatchedBufferSize(session.Handle(), ACLSOLVER_EIG_MODE_VECTOR, 4, 3, nullptr, 4, nullptr, nullptr, 4,
                                     nullptr, 3, &lwork3, params.Get(), 3),
              ACLSOLVER_STATUS_SUCCESS);
    ASSERT_GT(lwork1, 0);
    ASSERT_EQ(lwork3, 3 * lwork1);
}

}  // namespace solver_test::gesvdj_test
#endif  // TESTS_COMMON_GESVDJ_CONTRACT_TEST_H
