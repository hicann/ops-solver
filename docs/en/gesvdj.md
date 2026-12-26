# Single-matrix Jacobi SVD

## Overview

`aclsolverDnSgesvdj` and `aclsolverDnCgesvdj` compute the singular value decomposition of a column-major matrix with a one-sided Jacobi method:

\[
A=U\Sigma V^H.
\]

For real matrices, \(V^H\) is \(V^T\). Singular values are non-negative and sorted in descending order. The routines return **V, not V^H**. Ascend 950 provides the implementation. Other SoC builds retain the ABI and return `ACLSOLVER_STATUS_ARCH_MISMATCH` for a non-null handle.

| API | A/U/V | S | Purpose |
|---|---|---|---|
| `aclsolverDnSgesvdj` | `float` | `float` | Real single-precision SVD |
| `aclsolverDnCgesvdj` | `aclsolverFloatComplex` | `float` | Complex single-precision SVD with real singular values |

## Prototypes

```cpp
aclsolverStatus_t aclsolverDnSgesvdj_bufferSize(
    aclsolverHandle_t handle, aclsolverEigMode_t jobz, int econ, int m, int n,
    const float* A, int lda, const float* S, const float* U, int ldu,
    const float* V, int ldv, int* lwork, aclsolverGesvdjInfo_t params);

aclsolverStatus_t aclsolverDnSgesvdj(
    aclsolverHandle_t handle, aclsolverEigMode_t jobz, int econ, int m, int n,
    float* A, int lda, float* S, float* U, int ldu, float* V, int ldv,
    float* work, int lwork, int* info, aclsolverGesvdjInfo_t params);
```

The complex query and execute entry points have the same parameter order. They replace `A/U/V/work` with `aclsolverFloatComplex*` and retain `float* S`.

## Arguments and output shapes

- `jobz=ACLSOLVER_EIG_MODE_NOVECTOR`: compute only `S`; `U/V` are not accessed.
- `jobz=ACLSOLVER_EIG_MODE_VECTOR`: compute `S/U/V`.
- `econ=0`: `U` is `m×m` and `V` is `n×n`.
- `econ=1`: `U` is `m×min(m,n)` and `V` is `n×min(m,n)`.
- Require `m,n>=0`, `lda>=max(1,m)`, `ldu>=max(1,m)`, and `ldv>=max(1,n)`. Leading dimensions are validated even in NOVECTOR mode.
- `S` has `min(m,n)` elements. The contents of `A` may be destroyed. Leading-dimension padding is preserved.
- Columns not determined by non-zero singular values are completed with an orthonormal basis.

`A/S/U/V/work/info` must be disjoint buffers on the current device. `params` and `lwork` reside on the host. Workspace is measured in `float` elements for the real API and `aclsolverFloatComplex` elements for the complex API, never bytes. Available HBM and `lwork<=INT_MAX` bound the problem size.

## Query and invocation

1. Create a solver handle and a non-null `aclsolverGesvdjInfo_t` object.
2. Call the matching `_bufferSize`. The query reads no device data, needs no bound stream, and accepts null `A/S/U/V`. Host `params` and `lwork` must be valid.
3. Allocate workspace in the returned element unit, allocate the other device buffers, and bind a stream.
4. Invoke the solver with `lwork` no smaller than the query result.

```cpp
int lwork = 0;
aclsolverStatus_t status = aclsolverDnSgesvdj_bufferSize(
    handle, ACLSOLVER_EIG_MODE_VECTOR, 1, m, n,
    nullptr, lda, nullptr, nullptr, ldu, nullptr, ldv, &lwork, params);
// Allocate and initialize device buffers, then:
status = aclsolverDnSgesvdj(
    handle, ACLSOLVER_EIG_MODE_VECTOR, 1, m, n,
    A, lda, S, U, ldu, V, ldv, work, lwork, info, params);
```

## Convergence, info, and results

The default tolerance is `float` machine epsilon and the default sweep limit is 100. Single-matrix output is always sorted in descending order; `sortEig` does not affect it.

- `info=0`: convergence succeeded.
- `info=min(m,n)+1`: the configured tolerance and sweep limit were insufficient.
- `info=-i`: argument `i` is invalid, excluding the handle. If `info` itself is unusable, only the host status is returned.

The single-matrix call synchronizes its bound stream and publishes residual and executed sweeps only after the device result is ready. Consequently, these queries are valid immediately after return:

```cpp
double residual = 0.0;
int sweeps = 0;
aclsolverDnXgesvdjGetResidual(handle, params, &residual);
aclsolverDnXgesvdjGetSweeps(handle, params, &sweeps);
```

Convergence requires the absolute inner product of every pair of normalized nonzero Jacobi columns to be at most the tolerance. For a pair with normalized inner product magnitude ρ and column norms p and q in the original units, the contribution to the squared Frobenius norm of the internal residual is `ρ²(p² + q²)`. The residual scales with the input while the tolerance is dimensionless.

Return values include `SUCCESS`, `HANDLE_IS_NULLPTR`, `INVALID_VALUE`, `ARCH_MISMATCH`, `MAPPING_ERROR`, and `EXECUTION_FAILED`. A successful host call does not replace checking device `info`. Calls sharing a handle or parameter object must be serialized by the caller.
