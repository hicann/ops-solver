# Xtrtri tests

```text
xtrtri/
├── CMakeLists.txt
├── xtrtri_test.cpp
├── xtrtri_lapack_test.cpp
├── st/
│   ├── xtrtri_boundary.cpp
│   └── xtrtri_cases.inc
└── ut/
```

Run from the repository root. The Host tests use ACL stubs to check API signatures and argument handling without an NPU.

```bash
python3 -m pytest -q tests/xtrtri/ut
```

Device tests require Ascend 950, a configured CANN environment, and the test framework dependencies GoogleTest, LAPACK and BLAS.

```bash
bash build.sh --soc=ascend950 --ops=xtrtri --run
```

`XtrtriBufferSize` checks empty problems, invalid dimensions, overflow and null outputs. Compute tests cover both triangles, both diagonal modes, the first zero diagonal of a singular matrix and short workspace. They multiply the input by the inverse and check that the unused triangle, implicit diagonal and padding stay intact. The FP32 cases include order 257.

Both real and complex inputs are covered at FP32 and FP64. FP32 runs on the device. FP64 uses the Host workspace for double-precision arithmetic after stream synchronization.

The same command runs the separate `xtrtri_lapack_test` target. Its original 320 cases call ACLSolver and LAPACK `xTRTRI` on identical inputs at eight orders from 1 to 257. For 256 invertible matrices, the tests compare the inverses and require `‖I − A·B‖₁ / (n·eps·‖A‖₁·‖B‖₁) < 30`, where B is the computed inverse and eps is the machine epsilon of the real component type. The other 64 cases check the zero diagonal position in `info` and the unused storage for singular matrices.

## Development self-checks

`xtrtri_lapack_test.cpp` includes `st/xtrtri_cases.inc` to generate and register the L0 and L1 parameterized cases. `st/xtrtri_boundary.cpp` covers empty matrices at L0 and L1 and invalid inputs at L2. All three levels run in `xtrtri_lapack_test` alongside the original `Reference` suite.

The 21 Host UTs include real and complex FP64 inversion, singular matrices, buffer aliasing, and synchronization and copy failures. Separate cases simulate pointer attribute lookup failures for each workspace size output and the FP64 Host workspace, check the byte counts and inverse, and verify that null, misaligned and Device pointers are still rejected for Host storage. Run the device command above to include both the original cases and the following system tests.

| Level | Cases | Checks |
| --- | ---: | --- |
| L0 | 12 | Quick coverage of all four data types, both triangles and an empty matrix |
| L1 | 529 | non-unit, unit and singular triangles across 11 orders, both triangles, four data types and two leading dimensions, plus a padded empty matrix |
| L2 | 14 | Invalid calls, status and info handling, and protection of untouched data |

Each generated nonempty case checks the exact Host and Device byte counts returned by the workspace query. For comparable outputs, the maximum element difference divided by the larger of 1 and the maximum absolute reference element must be at most `64 * n * eps`. Singular inputs check the reported index and untouched storage.

Run one level from the repository root after loading CANN. Replace `L0` in both patterns with `L1` or `L2` for the other levels.

```bash
GTEST_FILTER='L0/*:XtrtriBoundary.L0_*' bash build.sh --soc=ascend950 --ops=xtrtri --run
```
