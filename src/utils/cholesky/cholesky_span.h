/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// 复数 Cholesky 五接口（Cpotrf/Cpotri/Cpotrs/CpotrfBatched/CpotrsBatched）数据缓冲的
// 设备归属与容量校验（issue #1212）。仅 Host 侧使用：依赖 ACLRT 查询与 ComplexSolver
// 家族口径，不得被设备侧翻译单元包含（cholesky.h 会被 cholesky_device.h 引入）。

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <new>
#include <vector>

#include "../complex_solver_host.h"
#include "../host_common.h"
#include "cholesky.h"

namespace Cholesky
{
// 列主序数据缓冲的逻辑足迹（列数 × leading dimension × 元素大小）：列数为 0 的缓冲不产生
// 设备访存、足迹按 0 跳过校验；leading dimension 非正与乘法溢出按 SIZE_MAX 饱和，交由
// DeviceSpan 拒绝（对齐 complex_qr Host Footprint 与实数 batched 家族 footprint 口径）。
inline uint64_t DataFootprint(uint64_t columns, int leading)
{
    if (columns == 0)
    {
        return 0;
    }
    if (leading <= 0)
    {
        return SIZE_MAX;
    }
    const uint64_t rows = static_cast<uint64_t>(leading);
    return columns > SIZE_MAX / sizeof(aclsolverFloatComplex) / rows ? SIZE_MAX
                                                                     : columns * rows * sizeof(aclsolverFloatComplex);
}

// 单矩阵数据缓冲设备归属与容量校验（issue #1212，对齐复数 QR CheckDataSpans 家族口径）：
// kernel 按设备地址语义访存数据缓冲，Host 指针或容量不足须在 kernel 下发前拒绝。pointer
// 为空或足迹为 0 的视图不产生访存、直接放行；失败返回 DeviceSpan 原码（INVALID_VALUE /
// INTERNAL_ERROR），由调用方在下发前透传。
inline aclsolverStatus_t CheckDataSpan(const void* pointer, uint64_t bytes, const char* op, int argument)
{
    if (!pointer || bytes == 0)
    {
        return ACLSOLVER_STATUS_SUCCESS;
    }
    return ComplexSolver::DeviceSpan(pointer, bytes, alignof(aclsolverFloatComplex), op, argument);
}

// Cpotrf/Cpotri 单矩阵入口的 A/work 统一校验（issue #1212，对齐复数 QR CheckDataSpans 家族口径）：
// A 按列主序足迹 n×lda，work 按 bufferSize 查询值字节计（inverse 取 InverseWorkspace、分解取
// FactorWorkspace，与 kernel 实际访存一致）；任一失败返回原码，全过返回 SUCCESS。独立成函数
// 保持入口圈复杂度增量在阈值内（同 !201 整改口径）。
inline aclsolverStatus_t CheckSingleMatrixSpans(const void* a, int n, int lda, const void* work, bool inverse)
{
    const char* op = inverse ? "aclsolverCpotri" : "aclsolverCpotrf";
    auto spanA = CheckDataSpan(a, DataFootprint(n, lda), op, 3);
    if (spanA != ACLSOLVER_STATUS_SUCCESS)
    {
        return spanA;
    }
    auto workBytes =
        static_cast<uint64_t>(inverse ? InverseWorkspace(n) : FactorWorkspace(n)) * sizeof(aclsolverFloatComplex);
    return CheckDataSpan(work, workBytes, op, 5);
}

// 批量入口 info 表设备范围守卫（issue #1212 收敛入口函数规模）：Finish 预写 info[0]，
// batch>0 时后续 Factor/Solve 路径按 batch 全量写 info，故 count 按 max(batch,1) 计；
// info 为空放行（由后续 Finish/入参校验兜底），失败返回 DeviceSpan 原码（对齐实数
// spotrfBatched 的 CheckInfoSpan 与复数单矩阵 #670 口径）。
inline aclsolverStatus_t CheckInfoTableSpan(int* info, int batch, const char* op, int argument)
{
    if (!info)
    {
        return ACLSOLVER_STATUS_SUCCESS;
    }
    return ComplexSolver::DeviceSpan(info, static_cast<uint64_t>(batch > 0 ? batch : 1) * sizeof(int), alignof(int), op,
                                     argument);
}

// 批量指针数组视图（issue #1212）：array 为指针表本身，argument 为指针表归参序号（与各入口
// FactorArg/SolveArg 的编号一致），footprint 为元素矩阵逻辑足迹字节数（DataFootprint 口径；
// 0 表示该视图缺省、跳过容量层），readOnly 标记只读元素矩阵视图（同向读-读重叠不构成
// 竞态，对齐实数族 #1181 口径）。
struct BatchedPointerView
{
    const void* array;
    int argument;
    uint64_t footprint;
    bool readOnly;
};

// 批量重叠比对区间（issue #1767，对齐实数族 cholesky_host.cpp #1181 的 BatchedInterval）：
// begin/end 为半开地址区间，view 为所属视图序号（同 begin 平局排序键），readOnly 标记
// 只读区间，argument 为重叠拒绝时的归参序号。
struct BatchedInterval
{
    uintptr_t begin;
    uintptr_t end;
    size_t view;
    bool readOnly;
    int argument;
};

// 从已下载槽位收集非空元素矩阵区间（issue #1767，对齐实数族 CollectIntervals 口径；模板
// 兼容实数族 BatchedArrayView 与本头文件 BatchedPointerView 两种视图类型）：任一区间上界
// 加法发生 uintptr_t 回绕时置 *bad 并返回 false，否则按序追加并返回 true。
template <typename View>
inline bool CollectBatchedSlotIntervals(const uint64_t* slots, int batch, const View* views, size_t viewCount,
                                        std::vector<BatchedInterval>& intervals, int* bad)
{
    for (size_t v = 0; v < viewCount; ++v)
    {
        if (views[v].footprint == 0)
        {
            continue;
        }
        const uint64_t* view = slots + static_cast<size_t>(v) * batch;
        for (int i = 0; i < batch; ++i)
        {
            if (view[i] == 0)
            {
                continue;
            }
            const auto begin = static_cast<uintptr_t>(view[i]);
            if (views[v].footprint > std::numeric_limits<uintptr_t>::max() - begin)
            {
                *bad = views[v].argument;
                return false;
            }
            intervals.push_back({begin, begin + views[v].footprint, v, views[v].readOnly, views[v].argument});
        }
    }
    return true;
}

// 重叠区间排序扫掠（issue #1767，对齐实数族 OverlapBadSlot 的 #1181 全量口径）：区间按
// begin 排序后线性扫掠，读-读同向重叠不构成竞态放行，读写/写写重叠拒绝（归参取后一
// 区间的视图 argument），无重叠返回 SUCCESS；排序扫掠保证大批量（count 无上限）下复杂度
// O(n log n)，不退化为平方级 Host 阻塞。
inline aclsolverStatus_t SweepBatchedIntervals(std::vector<BatchedInterval>& intervals, int* bad)
{
    std::sort(intervals.begin(), intervals.end(), [](const BatchedInterval& x, const BatchedInterval& y)
              { return x.begin < y.begin || (x.begin == y.begin && x.view < y.view); });
    uintptr_t readEnd = 0;
    uintptr_t writeEnd = 0;
    for (const auto& span : intervals)
    {
        if (span.readOnly)
        {
            if (span.begin < writeEnd)
            {
                *bad = span.argument;
                return ACLSOLVER_STATUS_INVALID_VALUE;
            }
            readEnd = std::max(readEnd, span.end);
        }
        else
        {
            if (span.begin < readEnd || span.begin < writeEnd)
            {
                *bad = span.argument;
                return ACLSOLVER_STATUS_INVALID_VALUE;
            }
            writeEnd = std::max(writeEnd, span.end);
        }
    }
    return ACLSOLVER_STATUS_SUCCESS;
}

// 批量入口重叠校验（issue #1767，对齐 a283023 复数 LU 批量指针表口径与 #1181 全量口径）：
// 指针表自身按 batch*8 字节作为只读区间参与比对（kernel 仅按 uint64_t 解引用读取，元素
// 矩阵写入落在指针表上会破坏后续批次的指针值），元素矩阵槽位按 readOnly/写入语义经共享
// 收集与扫掠比对；重叠拒绝返回 INVALID_VALUE 不下发 kernel（info 维持 Finish 既有回写），
// 区间上界回绕同样拒绝。
inline aclsolverStatus_t CheckBatchedOverlaps(const uint64_t* slots, const BatchedPointerView* views, size_t viewCount,
                                              int batch, const char* op)
{
    std::vector<BatchedInterval> intervals;
    int bad = 0;
    const auto pointerBytes = static_cast<uint64_t>(batch) * sizeof(uint64_t);
    intervals.reserve(viewCount * (static_cast<size_t>(batch) + 1));
    for (size_t v = 0; v < viewCount; ++v)
    {
        if (views[v].array != nullptr && pointerBytes != 0)
        {
            const auto begin = reinterpret_cast<uintptr_t>(views[v].array);
            if (pointerBytes > std::numeric_limits<uintptr_t>::max() - begin)
            {
                OP_LOGE(op, "batch matrix footprint of argument %d wraps address range", views[v].argument);
                return ACLSOLVER_STATUS_INVALID_VALUE;
            }
            intervals.push_back({begin, begin + pointerBytes, v, true, views[v].argument});
        }
    }
    if (!CollectBatchedSlotIntervals(slots, batch, views, viewCount, intervals, &bad))
    {
        OP_LOGE(op, "batch matrix footprint of argument %d wraps address range", bad);
        return ACLSOLVER_STATUS_INVALID_VALUE;
    }
    auto status = SweepBatchedIntervals(intervals, &bad);
    if (status != ACLSOLVER_STATUS_SUCCESS)
    {
        OP_LOGE(op, "batch matrix footprint of argument %d overlaps another matrix", bad);
    }
    return status;
}

// 指针表下载（issue #1212，对齐 ReadPointerArrays 口径）：缓冲先清零防部分下载失败时
// 残留值参与比对；仅在至少一次异步拷贝成功入队后同步 stream，若同步失败则置空 *slots
// 滞留仍在途 D2H DMA 的 pinned Host 缓冲以防 UAF（对齐 #958 口径）；失败属执行层
// 故障返回 EXECUTION_FAILED，成功经 slots 带回下载结果。
inline aclsolverStatus_t DownloadPointerArrays(const BatchedPointerView* views, size_t viewCount, int batch,
                                               aclrtStream stream, const char* op, uint64_t** slots)
{
    const size_t pointerBytes = static_cast<size_t>(batch) * sizeof(uint64_t);
    if (aclrtMallocHost(reinterpret_cast<void**>(slots), pointerBytes * viewCount) != ACL_SUCCESS)
    {
        OP_LOGE(op, "pointer metadata allocation failed");
        return ACLSOLVER_STATUS_ALLOC_FAILED;
    }
    std::fill_n(*slots, pointerBytes * viewCount / sizeof(uint64_t), 0U);
    aclError copy = ACL_SUCCESS;
    bool enqueued = false;
    for (size_t v = 0; copy == ACL_SUCCESS && v < viewCount; ++v)
    {
        copy = aclrtMemcpyAsync(*slots + static_cast<size_t>(v) * batch, pointerBytes, views[v].array, pointerBytes,
                                ACL_MEMCPY_DEVICE_TO_HOST, stream);
        if (copy == ACL_SUCCESS)
        {
            enqueued = true;
        }
    }
    const aclError sync = enqueued ? aclrtSynchronizeStream(stream) : ACL_SUCCESS;
    if (copy != ACL_SUCCESS || sync != ACL_SUCCESS)
    {
        OP_LOGE(op, "pointer metadata copy/sync failed: %d/%d", copy, sync);
        if (enqueued && sync != ACL_SUCCESS)
        {
            *slots = nullptr;
        }
        return ACLSOLVER_STATUS_EXECUTION_FAILED;
    }
    return ACLSOLVER_STATUS_SUCCESS;
}

// 非空槽容量层校验（issue #1212，对齐复数 LU MatrixAllocation 家族口径）：按逻辑足迹校验
// 元素矩阵的设备归属与容量；空槽维持现状放行（Device 侧按 info 负值语义逐矩阵回写）；
// 矩阵足迹重叠校验由 CheckBatchedOverlaps 按 #1181 全量口径承接（issue #1767）。元数据
// 缓存分配失败由调用方按 ALLOC_FAILED 归类。
inline aclsolverStatus_t CheckPointerSlotCapacities(const uint64_t* slots, const BatchedPointerView* views,
                                                    size_t viewCount, int batch, const char* op)
{
    std::map<uintptr_t, size_t> allocations;
    for (size_t v = 0; v < viewCount; ++v)
    {
        if (views[v].footprint == 0)
        {
            continue;
        }
        const uint64_t* view = slots + static_cast<size_t>(v) * batch;
        for (int i = 0; i < batch; ++i)
        {
            if (view[i] != 0)
            {
                auto status =
                    ComplexSolver::MatrixAllocation(view[i], views[v].footprint, allocations, op, views[v].argument);
                if (status != ACLSOLVER_STATUS_SUCCESS)
                {
                    return status;
                }
            }
        }
    }
    return ACLSOLVER_STATUS_SUCCESS;
}

// 批量指针数组防御校验（issue #1212，对齐实数 batched 家族 CheckBatchedArrays 与复数 LU
// ReadPointerArrays/MatrixAllocation 家族口径）：先按 batch*8 字节校验指针表本身的设备归属
// 与容量，再下载全部元素，对非空槽按逻辑足迹做容量层校验，最后经 CheckBatchedOverlaps
// 做指针表与元素矩阵的全区间重叠校验（issue #1767）。校验失败原码透传（Host 指针/容量
// 不足或足迹重叠为 INVALID_VALUE），不再下发 kernel。
inline aclsolverStatus_t CheckBatchedArraySpans(const BatchedPointerView* views, size_t viewCount, int batch,
                                                aclrtStream stream, const char* op)
{
    for (size_t v = 0; v < viewCount; ++v)
    {
        auto span = ComplexSolver::DeviceSpan(views[v].array, static_cast<uint64_t>(batch) * sizeof(uint64_t),
                                              alignof(uint64_t), op, views[v].argument);
        if (span != ACLSOLVER_STATUS_SUCCESS)
        {
            return span;
        }
    }
    uint64_t* slots = nullptr;
    auto status = DownloadPointerArrays(views, viewCount, batch, stream, op, &slots);
    if (status == ACLSOLVER_STATUS_SUCCESS)
    {
        try
        {
            status = CheckPointerSlotCapacities(slots, views, viewCount, batch, op);
            if (status == ACLSOLVER_STATUS_SUCCESS)
            {
                status = CheckBatchedOverlaps(slots, views, viewCount, batch, op);
            }
        }
        catch (const std::bad_alloc&)
        {
            OP_LOGE(op, "matrix metadata allocation failed");
            status = ACLSOLVER_STATUS_ALLOC_FAILED;
        }
    }
    if (slots != nullptr && aclrtFreeHost(slots) != ACL_SUCCESS)
    {
        // 释放失败只记日志、不覆盖已确定的业务错误码（issue #310 口径）。
        OP_LOGE(op, "pointer metadata release failed");
    }
    return status;
}

// 批量入口守卫统一入口（issue #1212）：先取流（守卫口径与 AcquireScratch 一致：未绑定流
// 拒绝、GetStream 失败透传，错误话术对齐 cpotrf 单矩阵），再对指针表视图做设备归属与容量
// 校验（kernel 下发前拒绝，失败原码透传）。封装为单一入口压缩两个批量入口函数规模，并
// 避免同构守卫块重复（CodeCheck 重复代码口径）。
inline aclsolverStatus_t CheckBatchedSpans(aclsolverHandle_t handle, aclrtStream& stream,
                                           const BatchedPointerView* views, size_t viewCount, int batch, const char* op)
{
    auto status = ResolveEntryStream(handle, stream);
    if (status != ACLSOLVER_STATUS_SUCCESS)
    {
        return ReportError(status, status == ACLSOLVER_STATUS_INVALID_VALUE ? "Cholesky handle has no bound stream"
                                                                            : "cannot obtain Cholesky stream");
    }
    return CheckBatchedArraySpans(views, viewCount, batch, stream, op);
}
}  // namespace Cholesky
