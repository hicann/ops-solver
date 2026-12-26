# DnXtrtri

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

先调用 [aclsolverDnXtrtri_bufferSize](xtrtri_buffer_size.md) 查询 Device 和 Host 工作区的字节数，再按查询结果准备工作区。

## 功能说明

对 $n \times n$ 上三角或下三角矩阵 $A$ 原地求逆。设输入三角矩阵为 $T$，输出为 $X$，则

$$
X = T^{-1}, \qquad TX = XT = I_n.
$$

`uplo` 指定的三角区域保存逆矩阵。另一侧三角和每列末尾的填充保持不变。选择单位对角时，对角元素按 1 处理，原对角存储保持不变。

## 函数原型

**函数定义**

```c
aclsolverStatus_t aclsolverDnXtrtri(
    aclsolverHandle_t handle,
    aclsolverFillMode_t uplo,
    aclsolverDiagType_t diag,
    int64_t n,
    aclsolverDataType_t dataTypeA,
    void* A,
    int64_t lda,
    void* bufferOnDevice,
    size_t workspaceInBytesOnDevice,
    void* bufferOnHost,
    size_t workspaceInBytesOnHost,
    int* info);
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
| `A` | 输入输出 | Device 侧列主序矩阵，至少包含 `lda * n` 个元素。计算结果覆盖所选三角。 |
| `lda` | 输入 | 相邻两列起始位置之间的元素数，须满足 `lda >= max(1, n)`。 |
| `bufferOnDevice` | 输入输出 | Device 工作区。查询结果为 0 字节时可传 `nullptr`。 |
| `workspaceInBytesOnDevice` | 输入 | Device 工作区实际字节数，不得小于查询值。 |
| `bufferOnHost` | 输入输出 | Host 工作区。查询结果为 0 字节时可传 `nullptr`。 |
| `workspaceInBytesOnHost` | 输入 | Host 工作区实际字节数，不得小于查询值。 |
| `info` | 输出 | Device 侧的一个 `int`，记录计算结果状态。 |

**算子约束**

| `dataTypeA` | 元素布局 | 每个元素的字节数 |
| --- | --- | --- |
| `ACLSOLVER_R_32F` | FP32 实数 | 4 |
| `ACLSOLVER_R_64F` | FP64 实数 | 8 |
| `ACLSOLVER_C_32F` | 实部和虚部依次为两个 FP32 | 8 |
| `ACLSOLVER_C_64F` | 实部和虚部依次为两个 FP64 | 16 |

当 `n = 0` 时，`A` 和工作区可为空。仍须提供 Device `info`，并在流同步后读取 `info = 0`。

各缓冲区不得重叠。Device 缓冲区须属于当前设备。FP32 实数和复数的矩阵及 Device 工作区须按 4 字节对齐，FP64 实数和复数的矩阵及 Host 工作区须按 8 字节对齐。`info` 须按 4 字节对齐。

**调用实现**

计算前通过 `aclsolverSetStream` 将非空计算流绑定到 `handle`。

FP32 实数和复数在 AI Core 上异步计算。读取结果或释放缓冲区前，须同步计算流。FP64 实数和复数在同步计算流后，通过 Host 工作区以双精度计算，结果写回 Device。

## 返回值

| `aclsolverStatus_t` | 说明 |
| --- | --- |
| `ACLSOLVER_STATUS_SUCCESS` | 接口调用成功。 |
| `ACLSOLVER_STATUS_HANDLE_IS_NULLPTR` | `handle` 为空。 |
| `ACLSOLVER_STATUS_INVALID_VALUE` | 未绑定计算流，或枚举值、尺寸、地址或工作区无效。 |
| `ACLSOLVER_STATUS_NOT_SUPPORTED` | 矩阵数据类型不受支持。 |
| `ACLSOLVER_STATUS_ARCH_MISMATCH` | 当前设备不受支持。 |
| `ACLSOLVER_STATUS_INTERNAL_ERROR` | 获取运行时信息失败。 |
| `ACLSOLVER_STATUS_EXECUTION_FAILED` | 任务执行、流同步或数据传输失败。 |

先检查接口返回值。调用成功后，须根据 Device 侧的 `info` 判断求逆是否成功。若句柄为空、未绑定流或 `info` 地址无效，接口不写入 `info`。

| `info` | 含义 |
| --- | --- |
| `0` | 求逆成功。 |
| `i > 0` | 非单位对角矩阵的首个零对角元素位于 `A(i,i)`，下标从 1 开始。矩阵保持不变。 |
| `-i < 0` | 若能写入 `info`，参数错误时记录第 `i` 个参数的位置，从 1 开始且不计 `handle`。 |

## 调用示例

假设句柄已绑定计算流，`a`、`work` 和 `info` 均为 Device 指针，`work` 的大小已按查询结果分配。若按列存储的 `a` 初值为 `[2, 4, 9, 4]`，则同步后 `info = 0`，`a` 变为 `[0.5, -0.5, 9, 0.25]`。上三角中的 9 保持不变。

```cpp
#include "cann_ops_solver.h"

aclsolverStatus_t InvertLower(aclsolverHandle_t handle, float* a, void* work, size_t deviceBytes, int* info)
{
    return aclsolverDnXtrtri(handle, ACLSOLVER_FILL_MODE_LOWER, ACLSOLVER_DIAG_NON_UNIT,
                            2, ACLSOLVER_R_32F, a, 2, work, deviceBytes, nullptr, 0, info);
}
```
