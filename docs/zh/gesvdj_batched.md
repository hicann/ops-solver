# Jacobi批量奇异值分解

## 功能说明

`aclsolverDnSgesvdjBatched`和`aclsolverDnCgesvdjBatched`对一组同尺寸、连续打包的列主序矩阵执行单边Jacobi SVD。每个矩阵满足\(A_k=U_k\Sigma_k V_k^H\)，返回**V**，而非`V^H`。实数接口的`A/U/V`为`float`；复数接口为`aclsolverFloatComplex`，两者`S`都是`float`。

接口支持Ascend 950。`0<=m,n<=32`，`batchSize>=0`；其他SoC构建对非空handle返回`ACLSOLVER_STATUS_ARCH_MISMATCH`。

## 函数原型

```cpp
aclsolverStatus_t aclsolverDnSgesvdjBatched_bufferSize(
    aclsolverHandle_t handle, aclsolverEigMode_t jobz, int m, int n,
    const float* A, int lda, const float* S, const float* U, int ldu,
    const float* V, int ldv, int* lwork,
    aclsolverGesvdjInfo_t params, int batchSize);

aclsolverStatus_t aclsolverDnSgesvdjBatched(
    aclsolverHandle_t handle, aclsolverEigMode_t jobz, int m, int n,
    float* A, int lda, float* S, float* U, int ldu, float* V, int ldv,
    float* work, int lwork, int* info,
    aclsolverGesvdjInfo_t params, int batchSize);
```

复数接口`aclsolverDnCgesvdjBatched_bufferSize`和`aclsolverDnCgesvdjBatched`的参数顺序相同，仅将`A/U/V/work`替换为`aclsolverFloatComplex*`，`S`保持`float*`。

## 连续批布局

批量接口没有`econ`，始终输出全尺寸`m×m`的`U`和`n×n`的`V`。第`k`个矩阵的位置为：

```text
A_k(i,j) = A[i + lda*j + lda*n*k]
S_k(j)   = S[j + min(m,n)*k]
U_k(i,j) = U[i + ldu*j + ldu*m*k]
V_k(i,j) = V[i + ldv*j + ldv*n*k]
info[k]  = 第 k 个矩阵的收敛状态
```

`lda>=max(1,m)`、`ldu>=max(1,m)`、`ldv>=max(1,n)`，padding不写出。`jobz=N`只计算`S`，`jobz=V`同时计算`U/V`。`A/S/U/V/work/info`必须是互不重叠的Device缓冲，不使用Device指针数组。

`work/lwork`以对应的实数或复数元素计，查询返回整个batch的总工作区。查询不读取设备数据、不要求绑定stream，`A/S/U/V`可传`nullptr`，但`params`和Host`lwork`必须有效。

`batchSize=0`时不访问数据、workspace或`info`，这些Device指针可为空；仍需有效handle、已绑定stream和Host`params`。

## 排序与收敛

- `sortEig!=0`（默认）：每个矩阵的奇异值降序，并同步置换`U/V`对应列。
- `sortEig=0`：保留Jacobi输出顺序，不保证降序；重构时仍须使用同一组`S/U/V`。
- tolerance默认使用`float`机器精度，maxSweeps默认为100。
- 当Jacobi工作矩阵中每对非零列的归一化内积模均不超过tolerance时，算法判定收敛。
- `info[k]=0`表示第`k`个矩阵收敛，`info[k]=min(m,n)+1`表示未收敛。
- 参数错误返回`ACLSOLVER_STATUS_INVALID_VALUE`，并在可用的`info[0]`中写入负参数序号（不计handle）。

批量执行下发后返回，不在库内同步stream；调用方须先同步，再读取Device输出。调用后最近一次结果类型切换为Batched，即使`batchSize=1`：

```cpp
// 返回 ACLSOLVER_STATUS_NOT_SUPPORTED，输出参数保持原值。
aclsolverDnXgesvdjGetResidual(handle, params, &residual);
aclsolverDnXgesvdjGetSweeps(handle, params, &sweeps);
```

## 返回值与测试

返回`ACLSOLVER_STATUS_SUCCESS`只表示校验和kernel下发成功，各矩阵收敛状态由`info[k]`给出。其他返回值包括`HANDLE_IS_NULLPTR`、`INVALID_VALUE`、`ARCH_MISMATCH`和`EXECUTION_FAILED`。

构建并运行实数、复数批量一致性测试：

```bash
bash build.sh --soc=ascend950 --ops=sgesvdj_batched,cgesvdj_batched --run
```

测试使用LAPACK参考奇异值，并检查连续stride、重构、酉性、排序开关、逐批info和GesvdjInfo状态。
