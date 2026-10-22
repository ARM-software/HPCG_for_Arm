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
 @file ComputeDotProduct.cpp

 HPCG routine
 */

#ifndef HPCG_NO_MPI
#include <mpi.h>
#include "mytimer.hpp"
#endif
#include <cassert>
#include "ComputeDotProduct.hpp"
#include "blas.h"

int ComputeDotProduct(const local_int_t n, const Vector & x, const Vector & y,
                      double & result, double & time_allreduce, bool & isOptimized) {
  (void)isOptimized;
  assert(x.localLength >= n && y.localLength >= n);
  const local_int_t increment = 1;
  const double local_result = ddot_(&n, x.values, &increment, y.values, &increment);
#ifndef HPCG_NO_MPI
  const double start = mytimer();
  MPI_Allreduce(&local_result, &result, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  time_allreduce += mytimer() - start;
#else
  result = local_result;
#endif
  return 0;
}
