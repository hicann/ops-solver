# Xtrtri 接口测试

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

在仓库根目录执行以下命令。Host 用例通过 ACL 桩校验接口签名和参数处理，无需 NPU。

```bash
python3 -m pytest -q tests/xtrtri/ut
```

设备测试需要 Ascend 950、已加载的 CANN 环境及仓库测试框架依赖的 GoogleTest、LAPACK 和 BLAS。

```bash
bash build.sh --soc=ascend950 --ops=xtrtri --run
```

`XtrtriBufferSize` 检查空问题、负阶数、过小或溢出的尺寸及空输出。计算用例验证上下三角、单位与非单位对角、奇异矩阵的首个零对角位置和短工作区。对非奇异矩阵按列主序检查原矩阵与逆矩阵的乘积，另核对未选三角、隐式单位对角和填充区保持不变。FP32 用例包含 257 阶矩阵。

实数和复数均覆盖 FP32 与 FP64。FP32 在设备上计算，FP64 同步计算流后使用 Host 工作区执行双精度计算。

同一条命令还会运行独立的 `xtrtri_lapack_test`。原有 320 组参数化用例使用相同输入调用 ACLSolver 和 LAPACK 的 `xTRTRI`，覆盖 1 至 257 阶的 8 种阶数。对 256 组可逆矩阵比较逆矩阵并检查归一化残差，要求 `‖I − A·B‖₁ / (n·eps·‖A‖₁·‖B‖₁) < 30`，其中 B 为求得的逆矩阵，eps 为实部类型的机器精度。另 64 组奇异矩阵核对 `info` 报告的零对角位置和未使用的存储区。

## 开发自检

`xtrtri_lapack_test.cpp` 引入 `st/xtrtri_cases.inc`，生成并注册 L0、L1 参数化用例。`st/xtrtri_boundary.cpp` 覆盖 L0、L1 的空矩阵和 L2 的异常输入。三个级别的用例与原有 `Reference` 用例均由 `xtrtri_lapack_test` 执行。

21 项 Host UT 覆盖双精度实数和复数求逆、奇异矩阵、缓冲区重叠、同步和数据传输失败等场景。用例分别模拟两个工作区大小输出和 FP64 Host 工作区的地址属性查询失败，核对返回字节数和求逆结果，并检查空指针、未对齐地址和误传的 Device 地址仍被拒绝。上面的设备命令会同时运行原有用例和下表中的系统测试。

| 级别 | 数量 | 检查内容 |
| --- | ---: | --- |
| L0 | 12 | 快速覆盖四种数据类型、上下三角和空矩阵 |
| L1 | 529 | 11 种阶数、上下三角、四种类型、两种列跨度与普通对角、单位对角和奇异三角矩阵的组合，另含带填充的空矩阵 |
| L2 | 14 | 异常输入的返回值、info 写入规则和未使用区域保护 |

每组非空参数化用例均检查工作区查询返回的 Host 和 Device 字节数。可直接比较输出时，最大元素差除以参考结果最大元素绝对值与 1 的较大值，要求不超过 `64 * n * eps`。奇异矩阵检查零对角位置和未使用的存储区。

加载 CANN 环境后，可在仓库根目录单独运行某一级。将下面两处 `L0` 一起换成 `L1` 或 `L2` 即可切换级别。

```bash
GTEST_FILTER='L0/*:XtrtriBoundary.L0_*' bash build.sh --soc=ascend950 --ops=xtrtri --run
```
