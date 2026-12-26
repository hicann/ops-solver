# DnXtrtri_bufferSize

## Product Support

| **Product**                                             | **Supported** |
| :------------------------------------------------------ | :-----------: |
| Atlas 200I/500 A2 inference products                     |       ×       |
| Atlas inference products                                |       ×       |
| Atlas training products                                 |       ×       |
| Atlas A3 training products/Atlas A3 inference products   |       ×       |
| Atlas A2 training products/Atlas A2 inference products   |       ×       |
| Ascend 950PR/Ascend 950DT                               |       √       |

## Upstream and Downstream APIs

Before calling [aclsolverDnXtrtri](xtrtri.md), query the workspace sizes with the same inputs.

## Function Description

Returns the Device and Host workspace sizes in bytes for triangular matrix inversion. The query leaves the matrix data untouched.

Workspace depends on the matrix order and element type. Column padding does not contribute to the workspace size.

## Function Prototype

**Function definition**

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

See [cann_ops_solver.h](../../include/cann_ops_solver.h) for the declaration and [cann_ops_solver_common.h](../../include/cann_ops_solver_common.h) for the types.

**Parameter description**

| Parameter | Direction | Description |
| --- | --- | --- |
| `handle` | Input | Solver handle created by `aclsolverCreate`. |
| `uplo` | Input | `ACLSOLVER_FILL_MODE_LOWER` selects the lower triangle. `ACLSOLVER_FILL_MODE_UPPER` selects the upper triangle. |
| `diag` | Input | `ACLSOLVER_DIAG_NON_UNIT` uses the stored diagonal. `ACLSOLVER_DIAG_UNIT` assumes a unit diagonal. |
| `n` | Input | Matrix order, `n >= 0`. |
| `dataTypeA` | Input | Element type of `A`. See the four supported types below. |
| `A` | Input | Device matrix pointer. The query accepts `nullptr`. |
| `lda` | Input | Stride between consecutive columns in elements. Requires `lda >= max(1, n)`. |
| `workspaceInBytesOnDevice` | Output | Writable Host address receiving the Device workspace size in bytes. |
| `workspaceInBytesOnHost` | Output | Writable Host address receiving the Host workspace size in bytes. |

**Operator constraints**

| `dataTypeA` | Element layout | Bytes per element | Device bytes | Host bytes |
| --- | --- | --- | --- | --- |
| `ACLSOLVER_R_32F` | Real FP32 | 4 | `4 * n * n` | 0 |
| `ACLSOLVER_R_64F` | Real FP64 | 8 | 0 | `8 * n * n` |
| `ACLSOLVER_C_32F` | FP32 real part followed by FP32 imaginary part | 8 | `8 * n * n` | 0 |
| `ACLSOLVER_C_64F` | FP64 real part followed by FP64 imaginary part | 16 | 0 | `16 * n * n` |

Both outputs are zero when `n = 0`. Supply a separate, writable Host variable for each output, even if one size is zero. Matrix and workspace sizes must be representable in bytes.

**Invocation implementation**

Initialize ACL on Ascend 950 and create a solver handle. The workspace query runs synchronously on the Host. A bound stream is optional for the query.

## Return Values

| `aclsolverStatus_t` | Description |
| --- | --- |
| `ACLSOLVER_STATUS_SUCCESS` | Both workspace sizes have been written. |
| `ACLSOLVER_STATUS_HANDLE_IS_NULLPTR` | `handle` is null. |
| `ACLSOLVER_STATUS_INVALID_VALUE` | Invalid input, invalid output address, or size overflow. |
| `ACLSOLVER_STATUS_NOT_SUPPORTED` | Unsupported matrix element type. |
| `ACLSOLVER_STATUS_ARCH_MISMATCH` | Unsupported device. |
| `ACLSOLVER_STATUS_INTERNAL_ERROR` | Failed to obtain runtime information. |

## Invocation Example

Query the workspace for inverting a two-by-two FP32 lower triangular matrix. On success, `deviceBytes = 16` and `hostBytes = 0`.

```cpp
#include "cann_ops_solver.h"

aclsolverStatus_t QueryInverse(aclsolverHandle_t handle, size_t& deviceBytes, size_t& hostBytes)
{
    return aclsolverDnXtrtri_bufferSize(handle, ACLSOLVER_FILL_MODE_LOWER, ACLSOLVER_DIAG_NON_UNIT,
                                       2, ACLSOLVER_R_32F, nullptr, 2, &deviceBytes, &hostBytes);
}
```
