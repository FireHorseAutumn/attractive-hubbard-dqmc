cmake_minimum_required(VERSION 3.20)
project(attractive_hubbard_dqmc LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Eigen3 REQUIRED NO_MODULE)
enable_testing()

add_library(dqmc_core src/dqmc.cpp src/current.cpp src/checkpoint.cpp)
target_include_directories(dqmc_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(dqmc_core PUBLIC Eigen3::Eigen)
target_compile_options(dqmc_core PRIVATE -Wall -Wextra -Wpedantic)

add_executable(test_core tests/test_core.cpp)
target_link_libraries(test_core PRIVATE dqmc_core)
target_compile_options(test_core PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME core COMMAND test_core)

add_executable(test_current tests/test_current.cpp)
target_link_libraries(test_current PRIVATE dqmc_core)
target_compile_options(test_current PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME current COMMAND test_current)
add_test(NAME current_cadence COMMAND test_current 2)

add_executable(test_checkpoint tests/test_checkpoint.cpp)
target_link_libraries(test_checkpoint PRIVATE dqmc_core)
target_compile_definitions(test_checkpoint PRIVATE
  DQMC_TEST_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/data/cli_reference")
target_compile_options(test_checkpoint PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME checkpoint COMMAND test_checkpoint)

add_executable(test_cadence tests/test_cadence.cpp)
target_link_libraries(test_cadence PRIVATE dqmc_core)
target_compile_options(test_cadence PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME cadence_drift COMMAND test_cadence)

add_executable(dqmc_run src/dqmc_run.cpp)
target_link_libraries(dqmc_run PRIVATE dqmc_core)
target_compile_options(dqmc_run PRIVATE -Wall -Wextra -Wpedantic)

find_package(Python3 COMPONENTS Interpreter REQUIRED)
add_test(NAME cli_reproduction
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/check_cli_reproduction.py
    --executable $<TARGET_FILE:dqmc_run>
    --output-dir ${CMAKE_CURRENT_BINARY_DIR}/cli-reproduction
    --baseline ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/cli_reference)

add_test(NAME analysis
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_analysis.py)

add_test(NAME parallel
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_parallel.py)
add_test(NAME parallel_real
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/check_parallel_real.py
    --executable $<TARGET_FILE:dqmc_run>)
set_tests_properties(parallel_real PROPERTIES RUN_SERIAL TRUE)

option(DQMC_ENABLE_LU_TRACE "Build the host LU characterization replay" OFF)
if(DQMC_ENABLE_LU_TRACE)
  add_library(dqmc_core_lu_trace src/dqmc.cpp src/current.cpp src/checkpoint.cpp)
  target_include_directories(dqmc_core_lu_trace PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(dqmc_core_lu_trace PUBLIC Eigen3::Eigen)
  target_compile_definitions(dqmc_core_lu_trace PUBLIC DQMC_LU_TRACE)
  target_compile_options(dqmc_core_lu_trace PRIVATE -Wall -Wextra -Wpedantic)
  add_executable(lu_replay analysis/lu_replay.cpp)
  target_link_libraries(lu_replay PRIVATE dqmc_core_lu_trace)
  target_compile_options(lu_replay PRIVATE -Wall -Wextra -Wpedantic)
endif()

option(DQMC_ENABLE_CUDA "Build the CUDA replay and conformance tests" OFF)
if(DQMC_ENABLE_CUDA)
  if(CMAKE_VERSION VERSION_LESS 3.25.2)
    message(FATAL_ERROR "DQMC_ENABLE_CUDA requires CMake 3.25.2 or newer")
  endif()
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 120)
  endif()
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  if(CUDAToolkit_VERSION VERSION_LESS 13.2 OR
     CUDAToolkit_VERSION VERSION_GREATER_EQUAL 13.3)
    message(FATAL_ERROR "DQMC_ENABLE_CUDA requires CUDA 13.2.x")
  endif()
  set(CMAKE_CUDA_STANDARD 20)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  set(CMAKE_CUDA_EXTENSIONS OFF)
  function(dqmc_cuda_compile_defaults target)
    target_compile_options(${target} PRIVATE
      $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>
      $<$<COMPILE_LANGUAGE:CUDA>:--ftz=false>
      $<$<COMPILE_LANGUAGE:CUDA>:--prec-div=true>
      $<$<COMPILE_LANGUAGE:CUDA>:--prec-sqrt=true>
      $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-ffp-contract=off,-Wall,-Wextra>)
  endfunction()
  add_executable(test_gpu_real tests/test_gpu_real.cu)
  target_include_directories(test_gpu_real PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  dqmc_cuda_compile_defaults(test_gpu_real)
  add_test(NAME gpu_real COMMAND test_gpu_real)

  add_library(dqmc_gpu src/gpu_matrix.cu src/gpu_ldr.cu src/gpu_solver.cu)
  target_include_directories(dqmc_gpu PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(dqmc_gpu PUBLIC dqmc_core CUDA::cudart)
  dqmc_cuda_compile_defaults(dqmc_gpu)
  add_executable(test_gpu_matrix tests/test_gpu_matrix.cu)
  target_link_libraries(test_gpu_matrix PRIVATE dqmc_gpu)
  dqmc_cuda_compile_defaults(test_gpu_matrix)
  add_test(NAME gpu_matrix COMMAND test_gpu_matrix)
  add_executable(test_gpu_ldr tests/test_gpu_ldr.cu)
  target_link_libraries(test_gpu_ldr PRIVATE dqmc_gpu)
  dqmc_cuda_compile_defaults(test_gpu_ldr)
  add_test(NAME gpu_ldr COMMAND test_gpu_ldr)
  add_executable(gpu_drift_replay analysis/gpu_drift_replay.cpp)
  target_link_libraries(gpu_drift_replay PRIVATE dqmc_gpu)
  target_compile_options(gpu_drift_replay PRIVATE -Wall -Wextra -Wpedantic -ffp-contract=off)
endif()
