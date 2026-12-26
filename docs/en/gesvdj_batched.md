# Batched Jacobi SVD

`aclsolverDnSgesvdjBatched` and `aclsolverDnCgesvdjBatched` compute one-sided Jacobi SVD for a contiguous batch of same-shaped column-major matrices. Each result satisfies \(A_k=U_k\Sigma_k V_k^H\), and the API returns **V, not V^H**. Real `A/U/V/work` use `float`; complex buffers use `aclsolverFloatComplex`. `S` is always `float`.

The implementation targets Ascend 950 and requires `0<=m,n<=32` and `batchSize>=0`. Other SoC builds return `ACLSOLVER_STATUS_ARCH_MISMATCH` for a non-null handle.

## Prototypes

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

The complex entry points have identical parameter order, with `aclsolverFloatComplex*` for `A/U/V/work` and `float* S`.

## Contiguous batch layout

There is no `econ` argument: every `U` is `m×m` and every `V` is `n×n`. Matrix block `k` uses these offsets:

```text
A_k(i,j) = A[i + lda*j + lda*n*k]
S_k(j)   = S[j + min(m,n)*k]
U_k(i,j) = U[i + ldu*j + ldu*m*k]
V_k(i,j) = V[i + ldv*j + ldv*n*k]
info[k]  = convergence status of matrix k
```

Require `lda>=max(1,m)`, `ldu>=max(1,m)`, and `ldv>=max(1,n)`. Padding is preserved. `jobz=N` computes only `S`; `jobz=V` also computes `U/V`. All data, workspace, and info buffers are disjoint device allocations, not arrays of device pointers.

Workspace is measured in real or complex elements and the query returns the total for the entire batch. Queries read no device data, need no bound stream, and accept null data pointers. `params` and host `lwork` are required. For `batchSize=0`, data, workspace, and info may be null and are not accessed; a valid handle, bound stream, and host parameter object are still required.

## Sorting, convergence, and synchronization

- Nonzero `sortEig` (the default) sorts singular values in descending order and permutes the corresponding `U/V` columns.
- Zero `sortEig` leaves the Jacobi order unspecified. The returned `S/U/V` still belong to the same decomposition.
- The default tolerance is `float` machine epsilon and the default sweep limit is 100.
- Convergence requires the absolute inner product of every pair of normalized nonzero Jacobi columns to be at most the tolerance.
- `info[k]=0` indicates convergence; `info[k]=min(m,n)+1` indicates non-convergence.
- Invalid arguments return `INVALID_VALUE` and, when writable, report a negative argument index in `info[0]`.

Batched execution does not synchronize the stream. The caller must synchronize before reading device outputs. After a batched call, including a batch of one, residual and sweeps queries return `ACLSOLVER_STATUS_NOT_SUPPORTED` and preserve their outputs.

`SUCCESS` means validation and kernel submission succeeded; inspect every `info[k]` for numerical convergence. Other statuses include `HANDLE_IS_NULLPTR`, `INVALID_VALUE`, `ARCH_MISMATCH`, and `EXECUTION_FAILED`.

Build and run the real and complex conformance tests with:

```bash
bash build.sh --soc=ascend950 --ops=sgesvdj_batched,cgesvdj_batched --run
```
