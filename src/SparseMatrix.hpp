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
 @file SparseMatrix.hpp

 HPCG data structures for the sparse matrix
 */

#ifndef SPARSEMATRIX_HPP
#define SPARSEMATRIX_HPP

#include <vector>
#include <cassert>
#include <cstdlib>
#include <stdexcept>
#include "Geometry.hpp"
#include "Vector.hpp"
#include "MGData.hpp"
#if __cplusplus < 201103L
// for C++03
#include <map>
#warning Using std::map, it is strongly recommended to use std::unordered_map. For this, use -std=c++11
typedef std::map< global_int_t, local_int_t > GlobalToLocalMap;
#else
// for C++11 or greater
#include <unordered_map>
using GlobalToLocalMap = std::unordered_map< global_int_t, local_int_t >;
#endif
#include "SparseSpmv.hpp"

struct SparseMatrix_STRUCT {
  char  * title; //!< name of the sparse matrix
  Geometry * geom; //!< geometry associated with this matrix
  global_int_t totalNumberOfRows; //!< total number of matrix rows across all processes
  global_int_t totalNumberOfNonzeros; //!< total number of matrix nonzeros across all processes
  local_int_t localNumberOfRows; //!< number of rows local to this process
  local_int_t localNumberOfColumns;  //!< number of columns local to this process
  local_int_t localNumberOfNonzeros;  //!< number of nonzeros local to this process
  char  * nonzerosInRow;  //!< The number of nonzeros in a row will always be 27 or fewer
  global_int_t ** mtxIndG; //!< matrix indices as global values
  local_int_t ** mtxIndL; //!< matrix indices as local values
  double ** matrixValues; //!< values of matrix entries
  double ** matrixDiagonal; //!< values of matrix diagonal entries
  GlobalToLocalMap globalToLocalMap; //!< global-to-local mapping
  std::vector< global_int_t > localToGlobalMap; //!< local-to-global mapping
  mutable bool isDotProductOptimized;
  mutable bool isSpmvOptimized;
  mutable bool isMgOptimized;
  mutable bool isWaxpbyOptimized;
  /*!
   This is for storing optimized data structres created in OptimizeProblem and
   used inside optimized ComputeSPMV().
   */
  mutable struct SparseMatrix_STRUCT * Ac; // Coarse grid matrix
  mutable MGData * mgData; // Pointer to the coarse level data for this fine matrix
  void * optimizationData;  // pointer that can be used to store implementation-specific data
#if defined(HPCG_USE_SPARSE_SPMV)
  armpl_spmat_t armpl_mat;
#endif
  armpl_spmat_t armpl_lower;
  armpl_spmat_t armpl_upper;
  armpl_spmat_t armpl_strict_upper;
#ifdef HPCG_USE_MG_LOWER_SPMV
  armpl_spmat_t armpl_strict_lower;
#endif
#ifndef HPCG_NO_MPI
  armpl_spmat_t armpl_halo;
  std::vector<local_int_t> spsv_halo_rows;
  std::vector<local_int_t> spsv_halo_row_ptr;
  std::vector<local_int_t> spsv_halo_cols;
  std::vector<double> spsv_halo_vals;
  mutable std::vector<double> spsv_halo_product;
#endif
  std::vector<double> spsv_diagonal;
  mutable std::vector<double> spsv_rhs;
  mutable std::vector<double> spsv_upper_product;

#ifndef HPCG_NO_MPI
  local_int_t numberOfExternalValues; //!< number of entries that are external to this process
  int numberOfSendNeighbors; //!< number of neighboring processes that will be send local data
  local_int_t totalToBeSent; //!< total number of entries to be sent
  local_int_t * elementsToSend; //!< elements to send to neighboring processes
  int * neighbors; //!< neighboring processes
  local_int_t * receiveLength; //!< lenghts of messages received from neighboring processes
  local_int_t * sendLength; //!< lenghts of messages sent to neighboring processes
  double * sendBuffer; //!< send buffer for non-blocking sends
#endif
};
typedef struct SparseMatrix_STRUCT SparseMatrix;

/*!
  Initializes the known system matrix data structure members to 0.

  @param[in] A the known system matrix
 */
inline void InitializeSparseMatrix(SparseMatrix & A, Geometry * geom) {
  A.title = 0;
  A.geom = geom;
  A.totalNumberOfRows = 0;
  A.totalNumberOfNonzeros = 0;
  A.localNumberOfRows = 0;
  A.localNumberOfColumns = 0;
  A.localNumberOfNonzeros = 0;
  A.nonzerosInRow = 0;
  A.mtxIndG = 0;
  A.mtxIndL = 0;
  A.matrixValues = 0;
  A.matrixDiagonal = 0;
#if defined(HPCG_USE_SPARSE_SPMV)
  A.armpl_mat = 0;
#endif
  A.armpl_lower = 0;
  A.armpl_upper = 0;
  A.armpl_strict_upper = 0;
#ifdef HPCG_USE_MG_LOWER_SPMV
  A.armpl_strict_lower = 0;
#endif
#ifndef HPCG_NO_MPI
  A.armpl_halo = 0;
#endif

  // Optimization is ON by default. The code that switches it OFF is in the
  // functions that are meant to be optimized.
  A.isDotProductOptimized = true;
  A.isSpmvOptimized       = true;
  A.isMgOptimized      = true;
  A.isWaxpbyOptimized     = true;

#ifndef HPCG_NO_MPI
  A.numberOfExternalValues = 0;
  A.numberOfSendNeighbors = 0;
  A.totalToBeSent = 0;
  A.elementsToSend = 0;
  A.neighbors = 0;
  A.receiveLength = 0;
  A.sendLength = 0;
  A.sendBuffer = 0;
#endif
  A.mgData = 0; // Fine-to-coarse grid transfer initially not defined.
  A.Ac =0;
  return;
}

/*!
  Copy values from matrix diagonal into user-provided vector.

  @param[in] A the known system matrix.
  @param[inout] diagonal  Vector of diagonal values (must be allocated before call to this function).
 */
inline void CopyMatrixDiagonal(SparseMatrix & A, Vector & diagonal) {
    double ** curDiagA = A.matrixDiagonal;
    double * dv = diagonal.values;
    assert(A.localNumberOfRows==diagonal.localLength);
    for (local_int_t i=0; i<A.localNumberOfRows; ++i) dv[i] = *(curDiagA[i]);
  return;
}
/*!
  Replace specified matrix diagonal value.

  @param[inout] A The system matrix.
  @param[in] diagonal  Vector of diagonal values that will replace existing matrix diagonal values.
 */
inline void ReplaceMatrixDiagonal(SparseMatrix & A, Vector & diagonal) {
    double ** curDiagA = A.matrixDiagonal;
    double * dv = diagonal.values;
    assert(A.localNumberOfRows==diagonal.localLength);
    for (local_int_t i=0; i<A.localNumberOfRows; ++i) *(curDiagA[i]) = dv[i];
	std::vector<armpl_int_t> diagonal_indices(A.localNumberOfRows);
	for (armpl_int_t i = 0; i < A.localNumberOfRows; ++i)
	  diagonal_indices[i] = i;
#if defined(HPCG_USE_SPARSE_SPMV)
	// Apply this change to the sparse library matrix as well.
	if (armpl_spmat_update_d(A.armpl_mat, A.localNumberOfRows,
	                         diagonal_indices.data(), diagonal_indices.data(), dv) != ARMPL_STATUS_SUCCESS)
	  throw std::runtime_error("sparse SpMV diagonal update failed");
#endif
	A.spsv_diagonal.assign(dv, dv + A.localNumberOfRows);
	for (armpl_spmat_t mat : {A.armpl_lower, A.armpl_upper}) {
	  if (armpl_spmat_update_d(mat, A.localNumberOfRows,
	                            diagonal_indices.data(), diagonal_indices.data(), dv) != ARMPL_STATUS_SUCCESS)
	    throw std::runtime_error("sparse SpSV diagonal update failed");
	}
  return;
}
/*!
  Deallocates the members of the data structure of the known system matrix provided they are not 0.

  @param[in] A the known system matrix
 */
inline void DeleteMatrix(SparseMatrix & A) {

#if defined(HPCG_USE_SPARSE_SPMV)
  if (A.armpl_mat) {
    armpl_spmat_destroy(A.armpl_mat);
    A.armpl_mat = 0;
  }
#endif
  if (A.armpl_lower) {
    armpl_spmat_destroy(A.armpl_lower);
    A.armpl_lower = 0;
  }
  if (A.armpl_upper) {
    armpl_spmat_destroy(A.armpl_upper);
    A.armpl_upper = 0;
  }
  if (A.armpl_strict_upper) {
    armpl_spmat_destroy(A.armpl_strict_upper);
    A.armpl_strict_upper = 0;
  }
#ifdef HPCG_USE_MG_LOWER_SPMV
  if (A.armpl_strict_lower) {
    armpl_spmat_destroy(A.armpl_strict_lower);
    A.armpl_strict_lower = 0;
  }
#endif
#ifndef HPCG_NO_MPI
  if (A.armpl_halo) {
    armpl_spmat_destroy(A.armpl_halo);
    A.armpl_halo = 0;
  }
#endif

  // GenerateProblem allocates these contiguous arrays with posix_memalign.
  std::free(A.matrixValues[0]);
  std::free(A.mtxIndG[0]);
  std::free(A.mtxIndL[0]);
  if (A.title)                  delete [] A.title;
  std::free(A.nonzerosInRow);
  std::free(A.mtxIndG);
  std::free(A.mtxIndL);
  std::free(A.matrixValues);
  std::free(A.matrixDiagonal);

#ifndef HPCG_NO_MPI
  if (A.elementsToSend)       delete [] A.elementsToSend;
  if (A.neighbors)              delete [] A.neighbors;
  if (A.receiveLength)            delete [] A.receiveLength;
  if (A.sendLength)            delete [] A.sendLength;
  if (A.sendBuffer)            delete [] A.sendBuffer;
#endif

  if (A.geom!=0) { DeleteGeometry(*A.geom); delete A.geom; A.geom = 0;}
  if (A.Ac!=0) { DeleteMatrix(*A.Ac); delete A.Ac; A.Ac = 0;} // Delete coarse matrix
  if (A.mgData!=0) { DeleteMGData(*A.mgData); delete A.mgData; A.mgData = 0;} // Delete MG data
  return;
}

#endif // SPARSEMATRIX_HPP
