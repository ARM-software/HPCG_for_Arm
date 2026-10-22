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
 @file ComputeSYMGS.cpp

 HPCG routine
 */

#include "ComputeSYMGS.hpp"
#include "ComputeSYMGS_ref.hpp"
#include "ComputeWAXPBY.hpp"
#include "MGKernelProfile.hpp"
#ifndef HPCG_NO_MPI
#include "ExchangeHalo.hpp"
#endif
int ComputeSYMGS_SPARSE( const SparseMatrix & A, const Vector & r, Vector & x,
                           bool zero_start) {
  const local_int_t n = A.localNumberOfRows;
  MGKernelProfileTimer smoother_timer(n, MGKernelOp::Smoother);
  assert(x.localLength == A.localNumberOfColumns);

  // The forward sweep solves (L+D)y = r - H*x_halo - U*x_old.
  // The first MG smoother starts with x=0, so both products are then zero.
  double * const xv = x.values;
  double * const rhs = A.spsv_rhs.data();
  double * const upper_product = A.spsv_upper_product.data();
  const double * forward_rhs = r.values;
  if (!zero_start) {
#ifndef HPCG_NO_MPI
    ExchangeHalo(A, x);
#endif
    armpl_status_t upper_spmv_status;
    {
      MGKernelProfileTimer timer(n, MGKernelOp::UpperSpMV);
      upper_spmv_status = armpl_spmv_exec_d(
          ARMPL_SPARSE_OPERATION_NOTRANS, 1.0, A.armpl_strict_upper,
          xv, 0.0, upper_product);
    }
    if (upper_spmv_status != ARMPL_STATUS_SUCCESS)
      return 1;
    Vector upper_product_vector = {n, upper_product, nullptr};
    Vector rhs_vector = {n, rhs, nullptr};
    if (ComputeWAXPBY(n, 1.0, r, -1.0, upper_product_vector, rhs_vector,
                      A.isWaxpbyOptimized) != 0)
      return 1;
#ifndef HPCG_NO_MPI
    if (A.armpl_halo) {
      {
        MGKernelProfileTimer timer(n, MGKernelOp::SmootherHaloSpMV);
#ifndef HPCG_NO_OPENMP
#pragma omp parallel for
#endif
        for (size_t i = 0; i < A.spsv_halo_rows.size(); ++i) {
          double product = 0.0;
          for (local_int_t j = A.spsv_halo_row_ptr[i];
               j < A.spsv_halo_row_ptr[i + 1]; ++j)
            product += A.spsv_halo_vals[j] * xv[n + A.spsv_halo_cols[j]];
          rhs[A.spsv_halo_rows[i]] -= product;
        }
      }
    }
#endif
    forward_rhs = rhs;
  }
  armpl_status_t lower_status;
  {
    MGKernelProfileTimer timer(n, MGKernelOp::LowerSpSV);
    lower_status = armpl_spsv_exec_d(ARMPL_SPARSE_OPERATION_NOTRANS,
                                        A.armpl_lower, xv, 1.0, forward_rhs);
  }
  if (lower_status != ARMPL_STATUS_SUCCESS)
    return 1;

  // Since (L+D)y = r - H*x_halo - U*x_old, the backward RHS
  // r - H*x_halo - L*y is equal to D*y + U*x_old.
  {
    MGKernelProfileTimer timer(n, MGKernelOp::BackwardRhs);
    if (zero_start) {
#ifndef HPCG_NO_OPENMP
#pragma omp parallel for
#endif
      for (local_int_t row = 0; row < n; ++row)
        rhs[row] = A.spsv_diagonal[row] * xv[row];
    } else {
#ifndef HPCG_NO_OPENMP
#pragma omp parallel for
#endif
      for (local_int_t row = 0; row < n; ++row)
        rhs[row] = A.spsv_diagonal[row] * xv[row] + upper_product[row];
    }
  }
  armpl_status_t upper_status;
  {
    MGKernelProfileTimer timer(n, MGKernelOp::UpperSpSV);
    upper_status = armpl_spsv_exec_d(ARMPL_SPARSE_OPERATION_NOTRANS,
                                        A.armpl_upper, xv, 1.0, rhs);
  }
  if (upper_status != ARMPL_STATUS_SUCCESS)
    return 1;
  return 0;
}
int ComputeSYMGS(const SparseMatrix & A, const Vector & r, Vector & x, bool zero_start) {
  return ComputeSYMGS_SPARSE(A, r, x, zero_start);
}
