/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Use independent seeds for the quick checks and the exhaustive boundary grid.
std::vector<MatrixCase> SmokeCases()
{
    return {
        {'S', 'L', 3, "Dominant", 2}, {'D', 'U', 4, "Random", 3},  {'C', 'L', 31, "Singular", 2},
        {'Z', 'U', 32, "NoPivot", 3}, {'S', 'L', 64, "Block2", 2}, {'D', 'U', 128, "Swap", 3},
    };
}

std::vector<MatrixCase> BoundaryCases()
{
    std::vector<MatrixCase> cases;
    for (int n : {3, 4, 31, 32, 64, 128})
    {
        for (char type : {'S', 'D', 'C', 'Z'})
        {
            for (char uplo : {'L', 'U'})
            {
                for (auto variant : {"Dominant", "Random", "Singular", "NoPivot", "Block2", "Swap"})
                {
                    cases.push_back({type, uplo, n, variant, 0});
                    cases.push_back({type, uplo, n, variant, 1});
                }
            }
        }
    }
    return cases;
}

INSTANTIATE_TEST_SUITE_P(L0, SytrfLapack, ::testing::ValuesIn(SmokeCases()), Name);
INSTANTIATE_TEST_SUITE_P(L1, SytrfLapack, ::testing::ValuesIn(BoundaryCases()), Name);
