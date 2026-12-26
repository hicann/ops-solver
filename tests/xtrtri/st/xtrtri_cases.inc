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
std::vector<TrtriCase> SmokeCases()
{
    return {
        {'S', 'L', 3, "NonUnit", 2},  {'D', 'U', 4, "Unit", 3},   {'C', 'L', 7, "Singular", 2},
        {'Z', 'U', 8, "NonUnit", 3},  {'S', 'L', 15, "Unit", 2},  {'D', 'U', 16, "Singular", 3},
        {'C', 'L', 31, "NonUnit", 2}, {'Z', 'U', 32, "Unit", 3},  {'S', 'L', 63, "Singular", 2},
        {'D', 'U', 64, "NonUnit", 3}, {'C', 'L', 128, "Unit", 2},
    };
}

std::vector<TrtriCase> BoundaryCases()
{
    std::vector<TrtriCase> cases;
    for (int n : {3, 4, 7, 8, 15, 16, 31, 32, 63, 64, 128})
    {
        for (char type : {'S', 'D', 'C', 'Z'})
        {
            for (char uplo : {'L', 'U'})
            {
                for (auto variant : {"NonUnit", "Unit", "Singular"})
                {
                    cases.push_back({type, uplo, n, variant, 0});
                    cases.push_back({type, uplo, n, variant, 1});
                }
            }
        }
    }
    return cases;
}

INSTANTIATE_TEST_SUITE_P(L0, TrtriLapack, ::testing::ValuesIn(SmokeCases()), CaseName);
INSTANTIATE_TEST_SUITE_P(L1, TrtriLapack, ::testing::ValuesIn(BoundaryCases()), CaseName);
