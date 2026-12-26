# DnXtrtri_bufferSize

## 产品支持情况

| **产品**                          | **是否支持** |
| :------------------------------ | :------: |
| Atlas 200I/500 A2 推理产品          |     ×    |
| Atlas 推理系列产品                    |     ×    |
| Atlas 训练系列产品                    |     ×    |
| Atlas A3 训练系列产品/Atlas A3 推理系列产品 |     ×    |
| Atlas A2 训练系列产品/Atlas A2 推理系列产品 |     ×    |
| Ascend 950PR/Ascend 950DT       |     √    |

## 上下游接口

调用 [aclsolverDnXtrtri](xtrtri.md) 前，用相同的输入参数查询工作区大小。

## 功能说明

返回三角矩阵求逆所需的 Device 和 Host 工作区大小，单位均为字节。查询不读取或修改矩阵元素。

工作区大小取决于矩阵阶数和元素类型。使用 `n` 计算工作区大小，列间填充不计入工作区。

## 函数原型

**函数定义**

```c
aclsolverStatus_t aclsolverDnXtrtri_bufferSize(
    aclsolverHandle_t handle,
    aclsolverFillMode_t uplo,
    aclsolverDiagType_t diag,
    int64_t n,
    aclsolverDataType_t dataTypeA,
    void* A,
    int64_t lda,
    size_t* workspaceInBytesOnDevice,
    size_t* workspaceInBytesOnHost);
```

接口声明见 [cann_ops_solver.h](../../include/cann_ops_solver.h)，类型定义见 [cann_ops_solver_common.h](../../include/cann_ops_solver_common.h)。

**参数说明**

| 参数名 | 输入输出 | 描述 |
| --- | --- | --- |
| `handle` | 输入 | 通过 `aclsolverCreate` 创建的句柄。 |
| `uplo` | 输入 | `ACLSOLVER_FILL_MODE_LOWER` 选择下三角，`ACLSOLVER_FILL_MODE_UPPER` 选择上三角。 |
| `diag` | 输入 | `ACLSOLVER_DIAG_NON_UNIT` 使用实际对角值，`ACLSOLVER_DIAG_UNIT` 将对角元素视为 1。 |
| `n` | 输入 | 矩阵阶数，`n >= 0`。 |
| `dataTypeA` | 输入 | 矩阵 `A` 的元素类型，支持下表中的四种类型。 |
| `A` | 输入 | Device 矩阵地址，查询时可传 `nullptr`。 |
| `lda` | 输入 | 相邻两列起始位置之间的元素数，须满足 `lda >= max(1, n)`。 |
| `workspaceInBytesOnDevice` | 输出 | 可写的 Host 变量地址，接收 Device 工作区字节数。 |
| `workspaceInBytesOnHost` | 输出 | 可写的 Host 变量地址，接收 Host 工作区字节数。 |

**算子约束**

| `dataTypeA` | 元素布局 | 每个元素的字节数 | Device 工作区（字节） | Host 工作区（字节） |
| --- | --- | --- | --- | --- |
| `ACLSOLVER_R_32F` | FP32 实数 | 4 | `4 * n * n` | 0 |
| `ACLSOLVER_R_64F` | FP64 实数 | 8 | 0 | `8 * n * n` |
| `ACLSOLVER_C_32F` | 实部和虚部依次为两个 FP32 | 8 | `8 * n * n` | 0 |
| `ACLSOLVER_C_64F` | 实部和虚部依次为两个 FP64 | 16 | 0 | `16 * n * n` |

当 `n = 0` 时，两个输出均为 0。即使某一工作区大小为 0，也要为两个结果分别提供有效的 Host 变量地址。矩阵和工作区的字节数均须在可表示范围内。

**调用实现**

在 Ascend 950 上初始化 ACL 并创建句柄后，即可在 Host 侧同步查询工作区大小。查询无需绑定计算流。

## 返回值

| `aclsolverStatus_t` | 说明 |
| --- | --- |
| `ACLSOLVER_STATUS_SUCCESS` | 两个工作区的字节数已写入输出变量。 |
| `ACLSOLVER_STATUS_HANDLE_IS_NULLPTR` | `handle` 为空。 |
| `ACLSOLVER_STATUS_INVALID_VALUE` | 输入参数或输出地址无效，或字节数计算溢出。 |
| `ACLSOLVER_STATUS_NOT_SUPPORTED` | 矩阵数据类型不受支持。 |
| `ACLSOLVER_STATUS_ARCH_MISMATCH` | 当前设备不受支持。 |
| `ACLSOLVER_STATUS_INTERNAL_ERROR` | 获取运行时信息失败。 |

## 调用示例

查询二阶 FP32 下三角矩阵求逆所需的工作区。成功时 `deviceBytes = 16`，`hostBytes = 0`。

```cpp
#include "cann_ops_solver.h"

aclsolverStatus_t QueryInverse(aclsolverHandle_t handle, size_t& deviceBytes, size_t& hostBytes)
{
    return aclsolverDnXtrtri_bufferSize(handle, ACLSOLVER_FILL_MODE_LOWER, ACLSOLVER_DIAG_NON_UNIT,
                                       2, ACLSOLVER_R_32F, nullptr, 2, &deviceBytes, &hostBytes);
}
```
