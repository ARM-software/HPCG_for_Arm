# SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.18)
project(HPCG_for_Arm VERSION 3.1 LANGUAGES CXX)

if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(HPCG_ENABLE_MPI "Build with MPI" OFF)
option(HPCG_ENABLE_OPENMP "Build with OpenMP" ON)
option(HPCG_USE_MG_LOWER_SPMV "Form the presmoother residual with a strict-lower SpMV" ON)
option(HPCG_PROFILE_MG_KERNELS "Report timed-CG MG kernels by level" OFF)
set(HPCG_LIBRARY_BACKEND "armpl" CACHE STRING
    "Library backend: armpl or perflibs")
set_property(CACHE HPCG_LIBRARY_BACKEND PROPERTY STRINGS armpl perflibs)
set(ARMPL_ROOT "/opt/arm/arm-performance-libraries" CACHE PATH
    "ArmPL installation prefix")
set(PERFLIBS_SPARSE_ROOT "" CACHE PATH
    "perf-libs-sparse LP64 installation prefix")
set(PERFLIBS_LINALG_ROOT "" CACHE PATH
    "perf-libs-linalg LP64 installation prefix")

if(NOT HPCG_LIBRARY_BACKEND STREQUAL "armpl" AND
   NOT HPCG_LIBRARY_BACKEND STREQUAL "perflibs")
  message(FATAL_ERROR "HPCG_LIBRARY_BACKEND must be armpl or perflibs")
endif()

file(GLOB HPCG_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp")
add_executable(xhpcg ${HPCG_SOURCES})
target_compile_features(xhpcg PRIVATE cxx_std_11)
set_target_properties(xhpcg PROPERTIES CXX_EXTENSIONS ON
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin")
target_include_directories(xhpcg PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
configure_file("${CMAKE_CURRENT_SOURCE_DIR}/bin/hpcg.dat"
  "${CMAKE_CURRENT_BINARY_DIR}/bin/hpcg.dat" COPYONLY)
target_compile_options(xhpcg PRIVATE
  "$<$<AND:$<CONFIG:Release>,$<CXX_COMPILER_ID:GNU,Clang>>:-ffast-math>")
target_compile_definitions(xhpcg PRIVATE
  HPCG_USE_SPARSE_SPMV
  HPCG_USE_DDOT_BLAS HPCG_USE_WAXPBY_BLAS)
if(HPCG_USE_MG_LOWER_SPMV)
  target_compile_definitions(xhpcg PRIVATE HPCG_USE_MG_LOWER_SPMV)
endif()
if(HPCG_PROFILE_MG_KERNELS)
  target_compile_definitions(xhpcg PRIVATE HPCG_PROFILE_MG_KERNELS)
endif()

if(HPCG_ENABLE_MPI)
  find_package(MPI REQUIRED COMPONENTS CXX)
  target_link_libraries(xhpcg PRIVATE MPI::MPI_CXX)
else()
  target_compile_definitions(xhpcg PRIVATE HPCG_NO_MPI)
endif()
if(HPCG_ENABLE_OPENMP)
  find_package(OpenMP REQUIRED COMPONENTS CXX)
  target_link_libraries(xhpcg PRIVATE OpenMP::OpenMP_CXX)
else()
  target_compile_definitions(xhpcg PRIVATE HPCG_NO_OPENMP)
endif()

if(HPCG_LIBRARY_BACKEND STREQUAL "armpl")
  find_path(ARMPL_INCLUDE_DIR armpl.h HINTS "${ARMPL_ROOT}"
    PATH_SUFFIXES include NO_DEFAULT_PATH)
  if(HPCG_ENABLE_OPENMP)
    find_library(ARMPL_OPENMP_LIBRARY NAMES armpl_lp64_mp HINTS "${ARMPL_ROOT}"
      PATH_SUFFIXES lib lib64 NO_DEFAULT_PATH)
    set(ARMPL_LIBRARY "${ARMPL_OPENMP_LIBRARY}")
  else()
    find_library(ARMPL_SERIAL_LIBRARY NAMES armpl_lp64 HINTS "${ARMPL_ROOT}"
      PATH_SUFFIXES lib lib64 NO_DEFAULT_PATH)
    set(ARMPL_LIBRARY "${ARMPL_SERIAL_LIBRARY}")
  endif()
  if(NOT ARMPL_INCLUDE_DIR OR NOT ARMPL_LIBRARY)
    message(FATAL_ERROR "ArmPL LP64 library and headers not found under ARMPL_ROOT")
  endif()
  target_include_directories(xhpcg PRIVATE "${ARMPL_INCLUDE_DIR}")
  target_link_libraries(xhpcg PRIVATE "${ARMPL_LIBRARY}")
else()
  if(NOT PERFLIBS_SPARSE_ROOT OR NOT PERFLIBS_LINALG_ROOT)
    message(FATAL_ERROR
      "Set PERFLIBS_SPARSE_ROOT and PERFLIBS_LINALG_ROOT for the perflibs backend")
  endif()
  find_path(PERFLIBS_SPARSE_INCLUDE_DIR perflibs_sparse.h
    HINTS "${PERFLIBS_SPARSE_ROOT}"
    PATH_SUFFIXES include/plsparse_lp64 include NO_DEFAULT_PATH)
  if(HPCG_ENABLE_OPENMP)
    find_library(PERFLIBS_SPARSE_OPENMP_LIBRARY NAMES plsparse_lp64_mp
      HINTS "${PERFLIBS_SPARSE_ROOT}" PATH_SUFFIXES lib lib64 NO_DEFAULT_PATH)
    set(PERFLIBS_SPARSE_LIBRARY "${PERFLIBS_SPARSE_OPENMP_LIBRARY}")
  else()
    find_library(PERFLIBS_SPARSE_SERIAL_LIBRARY NAMES plsparse_lp64
      HINTS "${PERFLIBS_SPARSE_ROOT}" PATH_SUFFIXES lib lib64 NO_DEFAULT_PATH)
    set(PERFLIBS_SPARSE_LIBRARY "${PERFLIBS_SPARSE_SERIAL_LIBRARY}")
  endif()
  find_path(PERFLIBS_LINALG_INCLUDE_DIR blas.h
    HINTS "${PERFLIBS_LINALG_ROOT}" PATH_SUFFIXES include NO_DEFAULT_PATH)
  find_library(PERFLIBS_LINALG_LIBRARY NAMES pl_linalg
    HINTS "${PERFLIBS_LINALG_ROOT}" PATH_SUFFIXES lib lib64 NO_DEFAULT_PATH)
  if(NOT PERFLIBS_SPARSE_INCLUDE_DIR OR NOT PERFLIBS_SPARSE_LIBRARY OR
     NOT PERFLIBS_LINALG_INCLUDE_DIR OR NOT PERFLIBS_LINALG_LIBRARY)
    message(FATAL_ERROR "perf-libs-sparse/linalg LP64 installs not found under the selected roots")
  endif()
  target_include_directories(xhpcg PRIVATE
    "${PERFLIBS_SPARSE_INCLUDE_DIR}" "${PERFLIBS_LINALG_INCLUDE_DIR}")
  target_link_libraries(xhpcg PRIVATE
    "${PERFLIBS_SPARSE_LIBRARY}" "${PERFLIBS_LINALG_LIBRARY}")
  target_compile_definitions(xhpcg PRIVATE
    HPCG_SPARSE_USE_PERFLIBS HPCG_USE_PERFLIBS_LINALG)
endif()

message(STATUS "HPCG 3.1: backend=${HPCG_LIBRARY_BACKEND}, MPI=${HPCG_ENABLE_MPI}, OpenMP=${HPCG_ENABLE_OPENMP}, lower SpMV=${HPCG_USE_MG_LOWER_SPMV}")
