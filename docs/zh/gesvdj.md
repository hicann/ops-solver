# Jacobi单矩阵奇异值分解

## 功能说明

`aclsolverDnSgesvdj`和`aclsolverDnCgesvdj`使用单边Jacobi方法计算列主序矩阵的奇异值分解：

\[
A=U\Sigma V^H
\]

实数接口中\(V^H\)即\(V^T\)。奇异值非负并按降序排列，接口返回**V**，而非`V^H`。Ascend 950提供实现；其他SoC构建保留相同ABI，非空handle返回`ACLSOLVER_STATUS_ARCH_MISMATCH`。

| 接口 | A/U/V | S | 说明 |
|---|---|---|---|
| `aclsolverDnSgesvdj` | `float` | `float` | 实数单精度SVD |
| `aclsolverDnCgesvdj` | `aclsolverFloatComplex` | `float` | 复数单精度SVD，奇异值仍为实数 |

## 函数原型

```cpp
aclsolverStatus_t aclsolverDnSgesvdj_bufferSize(
    aclsolverHandle_t handle, aclsolverEigMode_t jobz, int econ, int m, int n,
    const float* A, int lda, const float* S, const float* U, int ldu,
    const float* V, int ldv, int* lwork, aclsolverGesvdjInfo_t params);

aclsolverStatus_t aclsolverDnSgesvdj(
    aclsolverHandle_t handle, aclsolverEigMode_t jobz, int econ, int m, int n,
    float* A, int lda, float* S, float* U, int ldu, float* V, int ldv,
    float* work, int lwork, int* info, aclsolverGesvdjInfo_t params);

aclsolverStatus_t aclsolverDnCgesvdj_bufferSize(
    aclsolverHandle_t handle, aclsolverEigMode_t jobz, int econ, int m, int n,
    const aclsolverFloatComplex* A, int lda, const float* S,
    const aclsolverFloatComplex* U, int ldu,
    const aclsolverFloatComplex* V, int ldv,
    int* lwork, aclsolverGesvdjInfo_t params);

aclsolverStatus_t aclsolverDnCgesvdj(
    aclsolverHandle_t handle, aclsolverEigMode_t jobz, int econ, int m, int n,
    aclsolverFloatComplex* A, int lda, float* S,
    aclsolverFloatComplex* U, int ldu, aclsolverFloatComplex* V, int ldv,
    aclsolverFloatComplex* work, int lwork, int* info,
    aclsolverGesvdjInfo_t params);
```

## 参数与输出形状

- `jobz=ACLSOLVER_EIG_MODE_NOVECTOR`：只计算`S`，不访问`U/V`。
- `jobz=ACLSOLVER_EIG_MODE_VECTOR`：计算`S/U/V`。
- `econ=0`：`U`为`m×m`，`V`为`n×n`。
- `econ=1`：`U`为`m×min(m,n)`，`V`为`n×min(m,n)`。
- `m,n>=0`，`lda>=max(1,m)`，`ldu>=max(1,m)`，`ldv>=max(1,n)`；即使不计算向量，也校验三个leading dimension。
- `S`长度为`min(m,n)`。`A`的内容允许被破坏。leading dimension的padding不写出。
- 全尺寸或亏秩情况下，不能由非零奇异值确定的向量列由标准正交补空间生成。

`A/S/U/V/work/info`是互不重叠的当前Device缓冲，`params`和`lwork`是Host对象。`work`的单位为对应`T`元素个数：实接口是`float`，复接口是`aclsolverFloatComplex`，不是字节数。可用HBM和`lwork<=INT_MAX`共同限制问题规模。

## 工作区查询与调用顺序

1. 创建solver handle，并通过`aclsolverDnCreateGesvdjInfo`创建非空参数对象。
2. 调用匹配的`_bufferSize`。查询不读取设备数据、不要求handle已绑定stream，`A/S/U/V`均可传`nullptr`；`params`和Host`lwork`必须有效。
3. 按返回的元素数分配`work`，再分配其他Device缓冲并绑定stream。
4. 调用计算接口。`lwork`不得小于查询值。

```cpp
int lwork = 0;
aclsolverStatus_t status = aclsolverDnSgesvdj_bufferSize(
    handle, ACLSOLVER_EIG_MODE_VECTOR, 1, m, n,
    nullptr, lda, nullptr, nullptr, ldu, nullptr, ldv, &lwork, params);
// 分配 Device A/S/U/V/work/info 后：
status = aclsolverDnSgesvdj(
    handle, ACLSOLVER_EIG_MODE_VECTOR, 1, m, n,
    A, lda, S, U, ldu, V, ldv, work, lwork, info, params);
```

## 收敛、info与结果查询

`params`的tolerance默认取`float`机器精度，最大扫描轮数默认为100。单矩阵始终按降序排序，`sortEig`不影响单矩阵结果。

- `info=0`：收敛成功。
- `info=min(m,n)+1`：在给定tolerance/maxSweeps下未收敛。
- `info=-i`：第`i`个参数错误，不计handle；Host无法使用`info`时仅返回错误码。

单矩阵接口同步其绑定stream，在设备结果ready后一次性发布residual和实际sweeps，因此返回后可立即调用：

```cpp
double residual = 0.0;
int sweeps = 0;
aclsolverDnXgesvdjGetResidual(handle, params, &residual);
aclsolverDnXgesvdjGetSweeps(handle, params, &sweeps);
```

当Jacobi工作矩阵中每对非零列的归一化内积模均不超过tolerance时，算法判定收敛。设两列的归一化内积模为ρ，原尺度下的列范数为p和q。每对非零列对内部残差Frobenius范数平方的贡献为`ρ²(p² + q²)`。因此residual随输入等比例缩放，tolerance无量纲。

## 返回值

- `ACLSOLVER_STATUS_SUCCESS`：调用成功；数值收敛状态仍需读取Device`info`。
- `ACLSOLVER_STATUS_HANDLE_IS_NULLPTR`：handle为空。
- `ACLSOLVER_STATUS_INVALID_VALUE`：标量、Host/Device指针、缓冲区范围、重叠或`lwork`不合法。
- `ACLSOLVER_STATUS_ARCH_MISMATCH`：非Ascend 950构建。
- `ACLSOLVER_STATUS_MAPPING_ERROR` / `ACLSOLVER_STATUS_EXECUTION_FAILED`：结果回读、kernel下发或设备执行失败。

同一handle和同一`params`的调用须由调用方串行化。
