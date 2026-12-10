# #############################################################################
# Copyright (C) 2020 - 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.
# #############################################################################

CMAKE_MINIMUM_REQUIRED(VERSION 3.16)

# This directory can be configured on its own:
#
#   cmake -S <this dir> -B <build dir> -DCMAKE_CXX_COMPILER=nvcc
#
# With nvcc (or nvc++) as the compiler that builds the hipFFT-free
# cuFFT bench, which needs nothing but a CUDA toolkit.  With a HIP
# compiler it builds the hipFFT bench against an installed hipFFT.
if( CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR )
  set( HIPFFT_BENCH_STANDALONE ON )
  # The bench contains device code, so a plain host compiler cannot
  # build it.  When no compiler was asked for, prefer nvcc (and with it
  # the hipFFT-free cuFFT bench) if a CUDA toolkit is around.
  if( NOT DEFINED CMAKE_CXX_COMPILER AND NOT DEFINED ENV{CXX} AND NOT DEFINED BUILD_WITH_LIB )
    find_program( HIPFFT_BENCH_NVCC nvcc
      HINTS ENV CUDA_PATH ENV CUDA_HOME ENV CUDACXX
      PATHS /usr/local/cuda
      PATH_SUFFIXES bin )
    if( HIPFFT_BENCH_NVCC )
      set( CMAKE_CXX_COMPILER "${HIPFFT_BENCH_NVCC}" CACHE FILEPATH "C++ compiler" )
      message( STATUS "No compiler requested, using ${HIPFFT_BENCH_NVCC} for the cuFFT bench" )
    endif()
  endif()
  if( NOT DEFINED CMAKE_CONFIGURATION_TYPES AND NOT DEFINED CMAKE_BUILD_TYPE )
    set( CMAKE_BUILD_TYPE Release CACHE STRING
      "Choose the type of build, options are: None Debug Release RelWithDebInfo MinSizeRel." )
  endif()
  set( CMAKE_CXX_STANDARD 20 )
  set( CMAKE_CXX_EXTENSIONS OFF )
endif()

project( hipfft-clients-bench LANGUAGES CXX )

if( HIPFFT_BENCH_STANDALONE )
  # Defaults that the hipFFT superbuild would otherwise provide
  if( NOT DEFINED BUILD_WITH_LIB )
    if( CMAKE_CXX_COMPILER MATCHES ".*nvcc$" OR CMAKE_CXX_COMPILER MATCHES ".*nvc\\+\\+$" )
      set( BUILD_WITH_LIB "CUDA" )
    else()
      set( BUILD_WITH_LIB "ROCM" )
    endif()
  endif()
  set( BUILD_WITH_LIB "${BUILD_WITH_LIB}" CACHE STRING "Build hipfft-bench with ROCM or CUDA libraries" )
  string( TOUPPER "${BUILD_WITH_LIB}" BUILD_WITH_LIB )

  if( NOT DEFINED WARNING_FLAGS AND NOT CMAKE_CXX_COMPILER MATCHES ".*nvc\\+\\+$" )
    set( WARNING_FLAGS -Wall -Wno-unused-function -Wimplicit-fallthrough -Wunreachable-code -Wsign-compare -Wno-deprecated-declarations -Wno-unknown-pragmas )
  endif()
  message( STATUS "Standalone hipfft-bench build, BUILD_WITH_LIB = ${BUILD_WITH_LIB}" )

  if( BUILD_WITH_LIB STREQUAL "ROCM"
      AND NOT (CMAKE_CXX_COMPILER MATCHES ".*hipcc$" OR CMAKE_CXX_COMPILER MATCHES ".*clang\\+\\+$") )
    message( FATAL_ERROR
      "hipfft-bench needs a compiler that can build device code. Configure with "
      "-DCMAKE_CXX_COMPILER=nvcc for the cuFFT bench, or hipcc/amdclang++ for the hipFFT bench "
      "(got ${CMAKE_CXX_COMPILER})." )
  endif()
endif()

# When nvcc is the C++ compiler, linker options must be forwarded to
# the host linker.  The library's own build does the same for
# hipcc-on-NVIDIA.
if( CMAKE_CXX_COMPILER MATCHES ".*nvcc$" )
  set( CMAKE_SHARED_LIBRARY_RUNTIME_CXX_FLAG "-Xlinker=-rpath," )
  set( CMAKE_EXECUTABLE_RUNTIME_CXX_FLAG "-Xlinker=-rpath," )
endif()

# A CUDA build of the bench calls cuFFT directly by default: it is then
# compiled with plain nvcc, needs no HIP installation, and its timings
# leave hipFFT's marshalling out.  Turn the option off to benchmark
# cuFFT through hipFFT instead.  (Also declared in ../CMakeLists.txt,
# which needs it before looking for the hipFFT package.)
if( BUILD_WITH_LIB STREQUAL "CUDA" )
  option( HIPFFT_BENCH_USE_CUFFT "Call cuFFT directly from hipfft-bench instead of going through hipFFT" ON )

  # Default the CUDA architecture to the GPU in the machine (first one
  # nvidia-smi reports), falling back to sm_100 when there is none.
  if( NOT DEFINED HIPFFT_BENCH_CUDA_ARCH )
    set( bench_default_cuda_arch "sm_100" )
    find_program( NVIDIA_SMI_EXECUTABLE nvidia-smi )
    if( NVIDIA_SMI_EXECUTABLE )
      execute_process(
        COMMAND ${NVIDIA_SMI_EXECUTABLE} --query-gpu=compute_cap --format=csv,noheader -i 0
        OUTPUT_VARIABLE bench_compute_cap
        RESULT_VARIABLE bench_nvidia_smi_result
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET )
      if( bench_nvidia_smi_result EQUAL 0 AND bench_compute_cap MATCHES "^([0-9]+)\\.([0-9]+)$" )
        set( bench_default_cuda_arch "sm_${CMAKE_MATCH_1}${CMAKE_MATCH_2}" )
      endif()
    endif()
  endif()
  set( HIPFFT_BENCH_CUDA_ARCH "${bench_default_cuda_arch}" CACHE STRING "CUDA architecture (sm_XY) to build hipfft-bench device code for" )
  message( STATUS "hipfft-bench CUDA architecture: ${HIPFFT_BENCH_CUDA_ARCH}" )
else()
  set( HIPFFT_BENCH_USE_CUFFT OFF )
endif()

option( USE_HIPRAND "Build using hipRAND for test input generation instead of host-side generation" ON )

set( hipfft_bench_source bench.cpp ../../shared/array_validator.cpp ../../shared/data_gen_device.cpp )
set( hipfft_bench_includes bench.h ../../shared/array_validator.h )
if( HIPFFT_BENCH_USE_CUFFT )
  list( APPEND hipfft_bench_includes ../cufft_params.h )
else()
  list( APPEND hipfft_bench_includes ../hipfft_params.h )
endif()

add_executable( hipfft-bench ${hipfft_bench_source} ${hipfft_bench_includes} )

# nvcc only understands host warning flags when they are forwarded to
# the host compiler
if( CMAKE_CXX_COMPILER MATCHES ".*nvcc$" )
  set( bench_warning_flags )
  foreach( flag IN LISTS WARNING_FLAGS )
    if( flag MATCHES "^-X" )
      list( APPEND bench_warning_flags "${flag}" )
    else()
      list( APPEND bench_warning_flags "-Xcompiler=${flag}" )
    endif()
  endforeach()
else()
  set( bench_warning_flags ${WARNING_FLAGS} )
endif()
target_compile_options( hipfft-bench PRIVATE ${bench_warning_flags} )

set_target_properties( hipfft-bench PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON )

target_include_directories( hipfft-bench
  PRIVATE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../include>
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../../library/include>
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../rocFFT/library/include>
  )

if( USE_HIPRAND )
  target_compile_definitions( hipfft-bench PRIVATE USE_HIPRAND )
endif()

if( HIPFFT_BENCH_USE_CUFFT )
  # Plain CUDA build: no HIP headers, runtime, or hipFFT.  The shared
  # client helpers are HIP code, so they see the CUDA stand-ins in
  # cuda_compat/ instead of HIP's own headers (hence BEFORE).
  if( NOT TARGET CUDA::cufft AND NOT NVHPC_FOUND )
    find_package( CUDAToolkit REQUIRED )
  endif()
  target_compile_definitions( hipfft-bench PRIVATE HIPFFT_BENCH_USE_CUFFT )
  target_include_directories( hipfft-bench BEFORE PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/cuda_compat )

  if( CMAKE_CXX_COMPILER MATCHES ".*nvc\\+\\+$" )
    target_compile_options( hipfft-bench PRIVATE -cuda -Xptxas=-w)
    target_link_options( hipfft-bench PRIVATE -cuda)
  else()
    # the .cpp sources contain device code (shared input generators)
    string( REPLACE "sm_" "compute_" HIPFFT_BENCH_CUDA_COMPUTE "${HIPFFT_BENCH_CUDA_ARCH}" )
    target_compile_options( hipfft-bench PRIVATE -x cu -arch ${HIPFFT_BENCH_CUDA_ARCH} -gencode=arch=${HIPFFT_BENCH_CUDA_COMPUTE},code=${HIPFFT_BENCH_CUDA_ARCH} -Xptxas=-w)
  endif()

  # mirror the library's choice of shared vs. static cuFFT; a
  # standalone build leaves BUILD_SHARED_LIBS unset and gets the
  # shared library
  if( DEFINED BUILD_SHARED_LIBS AND NOT BUILD_SHARED_LIBS )
    set( bench_cufft_static ON )
  else()
    set( bench_cufft_static OFF )
  endif()
  if( NVHPC_FOUND )
    if( bench_cufft_static )
      target_link_libraries( hipfft-bench PRIVATE NVHPC::CUFFT_static NVHPC::CUDART )
    else()
      target_link_libraries( hipfft-bench PRIVATE NVHPC::CUFFT NVHPC::CUDART )
    endif()
  else()
    if( bench_cufft_static )
      target_link_libraries( hipfft-bench PRIVATE CUDA::cufft_static CUDA::cudart )
    else()
      target_link_libraries( hipfft-bench PRIVATE CUDA::cufft CUDA::cudart )
    endif()
  endif()
else()
  if( HIPFFT_BENCH_STANDALONE )
    find_package( hipfft REQUIRED CONFIG )
  endif()

  target_include_directories( hipfft-bench PRIVATE $<BUILD_INTERFACE:${hip_INCLUDE_DIRS}> )

  if((NOT CMAKE_CXX_COMPILER MATCHES ".*/hipcc$") OR CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    if( NOT BUILD_WITH_LIB STREQUAL "CUDA" )
      if( WIN32 )
        find_package( HIP CONFIG REQUIRED )
      else()
        find_package( HIP REQUIRED )
      endif()

      target_link_libraries( hipfft-bench PRIVATE hip::host hip::device )
    else()
      target_compile_definitions( hipfft-bench PRIVATE __HIP_PLATFORM_NVIDIA__)
      target_include_directories( hipfft-bench PRIVATE ${HIP_INCLUDE_DIRS})
    endif()
  endif()

  if ( BUILD_WITH_LIB STREQUAL "CUDA" )
    if( CMAKE_CXX_COMPILER MATCHES ".*nvc\\+\\+$" )
      target_compile_options( hipfft-bench PRIVATE -cuda -Xptxas=-w)
      target_link_options( hipfft-bench PRIVATE -cuda)
    else()
      string( REPLACE "sm_" "compute_" HIPFFT_BENCH_CUDA_COMPUTE "${HIPFFT_BENCH_CUDA_ARCH}" )
      target_compile_options( hipfft-bench PRIVATE -arch ${HIPFFT_BENCH_CUDA_ARCH} -gencode=arch=${HIPFFT_BENCH_CUDA_COMPUTE},code=${HIPFFT_BENCH_CUDA_ARCH} -Xptxas=-w)
    endif()
    target_link_libraries( hipfft-bench PRIVATE ${CUDA_LIBRARIES} )
  else()
    if( USE_HIPRAND AND NOT hiprand_FOUND )
      find_package( hiprand REQUIRED )
    endif()
    if( USE_HIPRAND )
      target_link_libraries( hipfft-bench PRIVATE hip::hiprand )
    endif()

    # On Linux, always include amdgcnspirv target so the clients work
    # on an architecture that the runtime supports but was not
    # specified a build time
    # TODO: amdgcnspirv is not compatible with ASAN.
    get_target_property(bench_opts hipfft-bench COMPILE_OPTIONS)
    if( NOT bench_opts MATCHES "-fsanitize=address" AND NOT CMAKE_CXX_FLAGS MATCHES "-fsanitize=address"  )
      target_compile_options( hipfft-bench PRIVATE --offload-arch=amdgcnspirv )
      target_link_options( hipfft-bench PRIVATE --offload-arch=amdgcnspirv )
    endif()
  endif()

  target_link_libraries( hipfft-bench PRIVATE hip::hipfft )
endif()

set_target_properties( hipfft-bench PROPERTIES CXX_EXTENSIONS NO )
set_target_properties( hipfft-bench PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/staging" )

if( HIPFFT_BUILD_SCOPE )
  set( BENCH_OUT_DIR "/../staging" )
elseif( HIPFFT_CLIENTS_BUILD_SCOPE )
  set( BENCH_OUT_DIR "/../bin" )
else()
  set( BENCH_OUT_DIR "/bin")
endif()
string( CONCAT BENCH_OUT_DIR "${PROJECT_BINARY_DIR}" ${BENCH_OUT_DIR} )

set_target_properties( hipfft-bench
  PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY
  ${BENCH_OUT_DIR} )

if( COMMAND rocm_install )
  rocm_install(TARGETS hipfft-bench COMPONENT benchmarks)
else()
  # standalone build without rocm-cmake
  install(TARGETS hipfft-bench COMPONENT benchmarks)
endif()
