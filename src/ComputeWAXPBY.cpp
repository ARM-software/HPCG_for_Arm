// SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
// SPDX-License-Identifier: Apache-2.0

//@HEADER
// ***************************************************
//
// HPCG: High Performance Conjugate Gradient Benchmark
//
// Contact:
// Michael A. Heroux ( maherou@sandia.gov)
// Jack Dongarra     (dongarra@eecs.utk.edu)
// Piotr Luszczek    (luszczek@eecs.utk.edu)
//
// ***************************************************
//@HEADER

/*!
 @file ComputeWAXPBY.cpp

 HPCG routine
 */

#include "ComputeWAXPBY.hpp"
#include "blas.h"
#include <cassert>
#ifndef HPCG_NO_OPENMP
#include <omp.h>
#endif

int ComputeWAXPBY(const local_int_t n, const double alpha, const Vector & x,
                  const double beta, const Vector & y, Vector & w,
                  bool & isOptimized) {
  (void)isOptimized;
  assert(x.localLength >= n && y.localLength >= n && w.localLength >= n);
  const local_int_t increment = 1;
  dwaxpby_(&n, &alpha, x.values, &increment, &beta, y.values, &increment,
            w.values, &increment);
  return 0;
}
