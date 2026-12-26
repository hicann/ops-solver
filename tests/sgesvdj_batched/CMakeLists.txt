# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# You may not use this file except in compliance with the License.
# ----------------------------------------------------------------------------------------------------------

cmake_minimum_required(VERSION 3.18)

# Jacobi SVD（sgesvdj_batched）为 Ascend 950（arch35）实现；其他架构构建下不生成测试二进制，
# 按统一门控消息在 configure 期告警并由 build.sh 计入 SKIPPED。
if(SOLVER_TEST_ARCH AND NOT SOLVER_TEST_ARCH STREQUAL "arch35")
    message(WARNING "sgesvdj_batched tests require Ascend950, skipping on ${SOC_VERSION_LOWER}")
    return()
endif()

# GoogleTest + LAPACK 一致性测试。通过 solver_test_link_framework 自动登记到构建目录的
# solver_test_framework_targets.txt，build.sh --run 与冒烟脚本据此运行。单独配置本目录时不构建。
if(NOT CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    add_executable(sgesvdj_batched_lapack_test sgesvdj_batched_lapack_test.cpp)
    target_include_directories(sgesvdj_batched_lapack_test PRIVATE
        "${CMAKE_SOURCE_DIR}/include"
        "${CMAKE_SOURCE_DIR}/tests/common"
        "$ENV{LINUX_INCLUDE_PATH}"
    )
    include(${CMAKE_SOURCE_DIR}/tests/common/framework/framework.cmake)
    solver_test_link_framework(sgesvdj_batched_lapack_test)
    target_link_libraries(sgesvdj_batched_lapack_test PRIVATE
        ${OPS_SOLVER}
        $ENV{EAGER_LIBRARY_PATH}/libascendcl.so
    )
    target_compile_options(sgesvdj_batched_lapack_test PRIVATE -fno-fast-math -ffp-contract=off)
endif()
