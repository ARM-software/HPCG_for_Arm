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
 @file ComputeMG.cpp

 HPCG routine
 */

#include "ComputeMG.hpp"
#include "ComputeMG_ref.hpp"
#include "ComputeSYMGS.hpp"
#include "ComputeSPMV.hpp"
#include "ComputeRestriction.hpp"
#include "ComputeProlongation.hpp"
#include "MGKernelProfile.hpp"
#if defined(HPCG_USE_MG_LOWER_SPMV) && !defined(HPCG_NO_MPI)
#include "ExchangeHalo.hpp"
#endif

#ifdef HPCG_USE_MG_LOWER_SPMV
// The zero-start forward solve produces y and the backward solve consumes
// D*y, retained in spsv_rhs. For the solved x, A*x = L*x + D*y + H*x_halo.
static int ComputePresmootherProduct(const SparseMatrix & A, Vector & x, Vector & Axf) {
  MGKernelProfileTimer product_timer(A.localNumberOfRows, MGKernelOp::PresmootherProduct);
  const local_int_t n = A.localNumberOfRows;
#ifndef HPCG_NO_MPI
  ExchangeHalo(A, x);
#endif
#ifndef HPCG_NO_OPENMP
#pragma omp parallel for
#endif
  for (local_int_t row = 0; row < n; ++row)
    Axf.values[row] = A.spsv_rhs[row];
  armpl_status_t lower_status;
  {
    MGKernelProfileTimer timer(n, MGKernelOp::PresmootherLowerSpMV);
    lower_status = armpl_spmv_exec_d(ARMPL_SPARSE_OPERATION_NOTRANS, 1.0,
                                        A.armpl_strict_lower, x.values, 1.0,
                                        Axf.values);
  }
  if (lower_status != ARMPL_STATUS_SUCCESS)
    return 1;
#ifndef HPCG_NO_MPI
  if (A.armpl_halo) {
    armpl_status_t halo_status;
    {
      MGKernelProfileTimer timer(n, MGKernelOp::PresmootherHaloSpMV);
      halo_status = armpl_spmv_exec_d(ARMPL_SPARSE_OPERATION_NOTRANS, 1.0,
                                         A.armpl_halo, x.values + n, 0.0,
                                         A.spsv_halo_product.data());
    }
    if (halo_status != ARMPL_STATUS_SUCCESS)
      return 1;
#ifndef HPCG_NO_OPENMP
#pragma omp parallel for
#endif
    for (size_t i = 0; i < A.spsv_halo_rows.size(); ++i)
      Axf.values[A.spsv_halo_rows[i]] += A.spsv_halo_product[i];
  }
#endif
  return 0;
}
#endif

int ComputeMG_BLOCK(const SparseMatrix  & A, const Vector & r, Vector & x) {
	int ierr = 0;
	if ( A.mgData != 0 ) {
		int numberOfPresmootherSteps = A.mgData->numberOfPresmootherSteps;
		for (int i = 0; i < numberOfPresmootherSteps; i++ ) {
			ierr += ComputeSYMGS(A, r, x, i == 0);
		}
		if ( ierr != 0 ) return ierr;

#ifdef HPCG_USE_MG_LOWER_SPMV
		ierr = numberOfPresmootherSteps == 1
		     ? ComputePresmootherProduct(A, x, *A.mgData->Axf)
		     : ComputeSPMV(A, x, *A.mgData->Axf);
#else
		ierr = ComputeSPMV(A, x, *A.mgData->Axf);
#endif
		if ( ierr != 0 ) return ierr;

		ierr = ComputeRestriction(A, r);
		if ( ierr != 0 ) return ierr;

		ierr = ComputeMG(*A.Ac, *A.mgData->rc, *A.mgData->xc);
		if ( ierr != 0 ) return ierr;

		ierr = ComputeProlongation(A, x);
		if ( ierr != 0 ) return ierr;

		int numberOfPostsmootherSteps = A.mgData->numberOfPostsmootherSteps;
		for ( int i = 0; i < numberOfPostsmootherSteps; i++ ) {
			ierr += ComputeSYMGS(A, r, x);
		}
		if ( ierr != 0 ) return ierr;

	} else {
		ierr = ComputeSYMGS(A, r, x, true);
		if ( ierr != 0 ) return ierr;
	}
	return 0;
}


int ComputeMG(const SparseMatrix & A, const Vector & r, Vector & x) {
  MGKernelProfileScope profile_scope;
  assert(x.localLength == A.localNumberOfColumns);
  ZeroVector(x);
  return ComputeMG_BLOCK(A, r, x);
}
