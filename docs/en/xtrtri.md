# DnXtrtri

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

Call [aclsolverDnXtrtri_bufferSize](xtrtri_buffer_size.md) to obtain the Device and Host workspace sizes in bytes. Allocate each workspace according to the query result.

## Function Description

Inverts the selected triangle of an $n \times n$ matrix $A$ in place. For the input triangular matrix $T$ and its inverse $X$,

$$
X = T^{-1}, \qquad TX = XT = I_n.
$$

The selected triangle stores the inverse. The opposite triangle and column padding remain unchanged. In unit-diagonal mode, the diagonal represents ones and its stored values remain unchanged.

## Function Prototype

**Function definition**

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

See [cann_ops_solver.h](../../include/cann_ops_solver.h) for the declaration and [cann_ops_solver_common.h](../../include/cann_ops_solver_common.h) for the types.

**Parameter description**

| Parameter | Direction | Description |
| --- | --- | --- |
| `handle` | Input | Solver handle created by `aclsolverCreate`. |
| `uplo` | Input | `ACLSOLVER_FILL_MODE_LOWER` selects the lower triangle. `ACLSOLVER_FILL_MODE_UPPER` selects the upper triangle. |
| `diag` | Input | `ACLSOLVER_DIAG_NON_UNIT` uses the stored diagonal. `ACLSOLVER_DIAG_UNIT` assumes a unit diagonal. |
| `n` | Input | Matrix order, `n >= 0`. |
| `dataTypeA` | Input | Element type of `A`. See the four supported types below. |
| `A` | Input/output | Column-major Device matrix with at least `lda * n` elements. The result overwrites the selected triangle. |
| `lda` | Input | Stride between consecutive columns in elements. Requires `lda >= max(1, n)`. |
| `bufferOnDevice` | Input/output | Device workspace. Pass `nullptr` if the query returns zero bytes. |
| `workspaceInBytesOnDevice` | Input | Capacity of the Device workspace in bytes. Must cover the queried size. |
| `bufferOnHost` | Input/output | Host workspace. Pass `nullptr` if the query returns zero bytes. |
| `workspaceInBytesOnHost` | Input | Capacity of the Host workspace in bytes. Must cover the queried size. |
| `info` | Output | Device pointer to one `int` for the numerical status. |

**Operator constraints**

| `dataTypeA` | Element layout | Bytes per element |
| --- | --- | --- |
| `ACLSOLVER_R_32F` | Real FP32 | 4 |
| `ACLSOLVER_R_64F` | Real FP64 | 8 |
| `ACLSOLVER_C_32F` | FP32 real part followed by FP32 imaginary part | 8 |
| `ACLSOLVER_C_64F` | FP64 real part followed by FP64 imaginary part | 16 |

For `n = 0`, `A` and the workspaces may be null. Supply a writable Device `info` and synchronize the stream before reading the zero result.

Use non-overlapping buffers on the current device. Align the matrix and Device workspace to 4 bytes for real and complex FP32. Align the matrix and Host workspace to 8 bytes for real and complex FP64. Align `info` to 4 bytes.

**Invocation implementation**

Bind a non-null stream to `handle` with `aclsolverSetStream` before calling the routine.

Real and complex FP32 operations run asynchronously on the AI Core. Synchronize the stream before reading results or releasing buffers. Real and complex FP64 operations synchronize the stream, compute in double precision using Host workspace, and copy results back to the Device.

## Return Values

| `aclsolverStatus_t` | Description |
| --- | --- |
| `ACLSOLVER_STATUS_SUCCESS` | The API call succeeded. |
| `ACLSOLVER_STATUS_HANDLE_IS_NULLPTR` | `handle` is null. |
| `ACLSOLVER_STATUS_INVALID_VALUE` | Missing stream or invalid enumeration, dimensions, pointer, or workspace. |
| `ACLSOLVER_STATUS_NOT_SUPPORTED` | Unsupported matrix element type. |
| `ACLSOLVER_STATUS_ARCH_MISMATCH` | Unsupported device. |
| `ACLSOLVER_STATUS_INTERNAL_ERROR` | Failed to obtain runtime information. |
| `ACLSOLVER_STATUS_EXECUTION_FAILED` | Task execution, stream synchronization, or data transfer failed. |

Check the API return value first. After a successful call, inspect `info` on the Device to determine whether inversion succeeded. A null handle, missing stream or invalid `info` address prevents writing `info`.

| `info` | Meaning |
| --- | --- |
| `0` | Inversion succeeded. |
| `i > 0` | The first zero diagonal entry in non-unit mode is `A(i,i)` using one-based indices. The matrix is unchanged. |
| `-i < 0` | When `info` can be written, an argument error identifies position `i`. Count arguments from 1 after `handle`. |

## Invocation Example

Assume a bound stream, Device pointers `a`, `work`, and `info`, and a workspace allocated using the query result. For the column-major input `[2, 4, 9, 4]`, synchronization yields `info = 0` and `[0.5, -0.5, 9, 0.25]`. The 9 in the upper triangle remains unchanged.

```cpp
#include "cann_ops_solver.h"

aclsolverStatus_t InvertLower(aclsolverHandle_t handle, float* a, void* work, size_t deviceBytes, int* info)
{
    return aclsolverDnXtrtri(handle, ACLSOLVER_FILL_MODE_LOWER, ACLSOLVER_DIAG_NON_UNIT,
                            2, ACLSOLVER_R_32F, a, 2, work, deviceBytes, nullptr, 0, info);
}
```
