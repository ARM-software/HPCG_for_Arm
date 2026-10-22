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
  @file OptimizeProblem.cpp

  HPCG routine
  */

#include "OptimizeProblem.hpp"
#include "SparseSpmv.hpp"
#include <stdexcept>
#include <algorithm>
#include <utility>

#ifdef HPCG_USE_SPARSE_SPMV
static void OptimizeSparseSPMV(SparseMatrix & A) {
  // armpl_mat holds the full local-row matrix, including columns owned by
  // neighboring ranks. ComputeSPMV uses it for CG and the general MG product.
  const armpl_int_t nrows = A.localNumberOfRows;
  std::vector<armpl_int_t> row_ptr(nrows + 1, 0);
  for (armpl_int_t row = 0; row < nrows; ++row)
    row_ptr[row + 1] = row_ptr[row] + A.nonzerosInRow[row];

  std::vector<armpl_int_t> columns(row_ptr[nrows]);
  std::vector<double> values(row_ptr[nrows]);
  for (armpl_int_t row = 0; row < nrows; ++row) {
    for (int j = 0; j < A.nonzerosInRow[row]; ++j) {
      const armpl_int_t offset = row_ptr[row] + j;
      columns[offset] = A.mtxIndL[row][j];
      values[offset] = A.matrixValues[row][j];
    }
  }

  // Note: A is not sufficiently interesting in structure to warrant calling the
  // optimization function for SpMV. The cost is not amortized in the overall result.
  if (armpl_spmat_create_csr_d(&A.armpl_mat, nrows,
                                  A.localNumberOfColumns, row_ptr.data(),
                                  columns.data(), values.data(), 0) != ARMPL_STATUS_SUCCESS)
    throw std::runtime_error("sparse SpMV optimization failed");
}
#endif

// Build the local triangular solves for SYMGS. Off-rank columns are held fixed
// during a sweep and contribute to its right-hand side instead.
static void OptimizeSparseSPSV(SparseMatrix & A) {
  const armpl_int_t n = A.localNumberOfRows;
  A.spsv_rhs.resize(n);
  A.spsv_upper_product.resize(n);
  A.spsv_diagonal.resize(n);
#ifndef HPCG_NO_OPENMP
#pragma omp parallel for
#endif
  for (armpl_int_t row = 0; row < n; ++row)
    A.spsv_diagonal[row] = A.matrixDiagonal[row][0];

  // armpl_lower is L+D for the forward solve; armpl_upper is D+U for the
  // backward solve. Both include the diagonal and exclude halo columns.
  for (int upper = 0; upper < 2; ++upper) {
    armpl_spmat_t & mat = upper ? A.armpl_upper : A.armpl_lower;
    {
      std::vector<armpl_int_t> row_ptr(n + 1);
      std::vector<armpl_int_t> col_indx;
      std::vector<double> values;
      col_indx.reserve(A.localNumberOfNonzeros / 2 + n);
      values.reserve(A.localNumberOfNonzeros / 2 + n);

      for (armpl_int_t row = 0; row < n; ++row) {
        std::pair<armpl_int_t, double> entries[27];
        int count = 0;
        for (int j = 0; j < A.nonzerosInRow[row]; ++j) {
          const armpl_int_t col = A.mtxIndL[row][j];
          if (col < n && (upper ? col >= row : col <= row)) {
            entries[count++] = std::make_pair(col, A.matrixValues[row][j]);
          }
        }
        std::sort(entries, entries + count);
        for (int j = 0; j < count; ++j) {
          col_indx.push_back(entries[j].first);
          values.push_back(entries[j].second);
        }
        row_ptr[row + 1] = col_indx.size();
      }

      // Create matrix for SpSV (either upper or lower - depending on which iteration of loop above we're on)
      if (armpl_spmat_create_csr_d(&mat, n, n, row_ptr.data(),
                                     col_indx.data(), values.data(), 0) != ARMPL_STATUS_SUCCESS)
        throw std::runtime_error("sparse SpSV matrix creation failed");
    }
    if (armpl_spmat_hint(mat, PERFLIBS_SPARSE_HINT_SPSV_PACKING,
                        PERFLIBS_SPARSE_SPSV_PACKING_SOLVE_ORDER) != ARMPL_STATUS_SUCCESS)
      throw std::runtime_error("sparse SpSV packing hint failed");
    if (armpl_spsv_optimize(mat) != ARMPL_STATUS_SUCCESS)
      throw std::runtime_error("sparse SpSV optimization failed");
  }

  // The following SpMV products need their own descriptors: SpSV optimization
  // may repack the triangular matrices, and these products omit the diagonal.
  std::vector<armpl_int_t> upper_row_ptr(n + 1);
  std::vector<armpl_int_t> upper_cols;
  std::vector<double> upper_vals;
  upper_cols.reserve(A.localNumberOfNonzeros / 2);
  upper_vals.reserve(A.localNumberOfNonzeros / 2);
#ifdef HPCG_USE_MG_LOWER_SPMV
  std::vector<armpl_int_t> lower_row_ptr(n + 1);
  std::vector<armpl_int_t> lower_cols;
  std::vector<double> lower_vals;
  lower_cols.reserve(A.localNumberOfNonzeros / 2);
  lower_vals.reserve(A.localNumberOfNonzeros / 2);
#endif
#ifndef HPCG_NO_MPI
  std::vector<armpl_int_t> halo_row_ptr(1, 0);
  std::vector<armpl_int_t> halo_cols;
  std::vector<double> halo_vals;
#endif
  for (armpl_int_t row = 0; row < n; ++row) {
#ifndef HPCG_NO_MPI
    const size_t halo_start = halo_cols.size();
#endif
    for (int j = 0; j < A.nonzerosInRow[row]; ++j) {
      const armpl_int_t col = A.mtxIndL[row][j];
      if (col > row && col < n) {
        upper_cols.push_back(col);
        upper_vals.push_back(A.matrixValues[row][j]);
      }
#ifdef HPCG_USE_MG_LOWER_SPMV
      else if (col < row) {
        lower_cols.push_back(col);
        lower_vals.push_back(A.matrixValues[row][j]);
      }
#endif
#ifndef HPCG_NO_MPI
      else if (col >= n) {
        halo_cols.push_back(col - n);
        halo_vals.push_back(A.matrixValues[row][j]);
      }
#endif
    }
    upper_row_ptr[row + 1] = upper_cols.size();
#ifdef HPCG_USE_MG_LOWER_SPMV
    lower_row_ptr[row + 1] = lower_cols.size();
#endif
#ifndef HPCG_NO_MPI
    if (halo_cols.size() != halo_start) {
      A.spsv_halo_rows.push_back(row);
      halo_row_ptr.push_back(halo_cols.size());
    }
#endif
  }
  // armpl_strict_upper holds U. SYMGS multiplies it by the old x to form the
  // forward-sweep right-hand side when x is not initially zero.
  if (armpl_spmat_create_csr_d(&A.armpl_strict_upper, n, n,
                                  upper_row_ptr.data(), upper_cols.data(),
                                  upper_vals.data(), 0) != ARMPL_STATUS_SUCCESS)
    throw std::runtime_error("perf-libs-sparse upper SpMV optimization failed");
#ifdef HPCG_USE_MG_LOWER_SPMV
  // armpl_strict_lower holds L. After a zero-start presmoother, MG combines
  // L*x with the retained D*y (and the halo product) to form A*x.
  if (armpl_spmat_create_csr_d(&A.armpl_strict_lower, n, n,
                                  lower_row_ptr.data(), lower_cols.data(),
                                  lower_vals.data(), 0) != ARMPL_STATUS_SUCCESS)
    throw std::runtime_error("perf-libs-sparse lower SpMV optimization failed");
#endif
#ifndef HPCG_NO_MPI
  if (!A.spsv_halo_rows.empty()) {
    A.spsv_halo_product.resize(A.spsv_halo_rows.size());
    // armpl_halo holds only off-rank entries, with rows compressed to those
    // containing halo columns. MG multiplies it by x_halo and scatters the
    // result into A*x; SYMGS uses the saved halo entries directly for its RHS.
    if (armpl_spmat_create_csr_d(&A.armpl_halo,
                                    A.spsv_halo_rows.size(),
                                    A.localNumberOfColumns - n,
                                    halo_row_ptr.data(), halo_cols.data(),
                                    halo_vals.data(), 0) != ARMPL_STATUS_SUCCESS)
      throw std::runtime_error("perf-libs-sparse halo SpMV optimization failed");
    A.spsv_halo_row_ptr.assign(halo_row_ptr.begin(), halo_row_ptr.end());
    A.spsv_halo_cols.assign(halo_cols.begin(), halo_cols.end());
    A.spsv_halo_vals = std::move(halo_vals);
  }
#endif
}

// The generated matrix stays in its natural order. The sparse library analyses
// dependencies for both triangular solves on every MG level.
static int OptimizeSparseDirect(SparseMatrix & A) {
  for (SparseMatrix * level = &A; level != nullptr; level = level->Ac) {
#ifdef HPCG_USE_SPARSE_SPMV
    OptimizeSparseSPMV(*level);
#endif
    OptimizeSparseSPSV(*level);
  }
  return 0;
}
int OptimizeProblem(SparseMatrix & A, CGData & data, Vector & b, Vector & x, Vector & xexact) {
  (void)data; (void)b; (void)x; (void)xexact;
  return OptimizeSparseDirect(A);
}

double OptimizeProblemMemoryUse(const SparseMatrix & A) {
  // ReportResults calls this on rank zero and reports global memory. Its
  // reference model likewise extrapolates rank-zero storage to all ranks.
  double bytes = 0.0;
  for (const SparseMatrix * level = &A; level != nullptr; level = level->Ac) {
    const local_int_t n = level->localNumberOfRows;
    double local_bytes = 0.0;

    // Persistent buffers owned by the benchmark (use capacity: vector may
    // retain more allocated storage than its current size).
    local_bytes += level->spsv_rhs.capacity() * sizeof(double);
    local_bytes += level->spsv_upper_product.capacity() * sizeof(double);
    local_bytes += level->spsv_diagonal.capacity() * sizeof(double);
#ifndef HPCG_NO_MPI
    local_bytes += level->spsv_halo_rows.capacity() * sizeof(local_int_t);
    local_bytes += level->spsv_halo_row_ptr.capacity() * sizeof(local_int_t);
    local_bytes += level->spsv_halo_cols.capacity() * sizeof(local_int_t);
    local_bytes += level->spsv_halo_vals.capacity() * sizeof(double);
    local_bytes += level->spsv_halo_product.capacity() * sizeof(double);
#endif

    // The sparse library retains its own matrices after the temporary CSR
    // input arrays are destroyed. Model their CSR values, columns and row
    // pointers; private optimization storage is not exposed by either API.
    const auto csr_bytes = [](size_t rows, size_t nnz) {
      return double(rows + 1 + nnz) * sizeof(armpl_int_t) +
             double(nnz) * sizeof(double);
    };
    size_t lower_nnz = 0, upper_nnz = 0, strict_upper_nnz = 0;
#ifdef HPCG_USE_MG_LOWER_SPMV
    size_t strict_lower_nnz = 0;
#endif
    for (local_int_t row = 0; row < n; ++row)
      for (int j = 0; j < level->nonzerosInRow[row]; ++j) {
        const local_int_t col = level->mtxIndL[row][j];
        if (col >= n) continue; // Halo entries have a separate descriptor.
        if (col <= row) ++lower_nnz;
        if (col >= row) ++upper_nnz;
        if (col > row) ++strict_upper_nnz;
#ifdef HPCG_USE_MG_LOWER_SPMV
        if (col < row) ++strict_lower_nnz;
#endif
      }
    local_bytes += csr_bytes(n, lower_nnz);
    local_bytes += csr_bytes(n, upper_nnz);
    local_bytes += csr_bytes(n, strict_upper_nnz);
#ifdef HPCG_USE_MG_LOWER_SPMV
    local_bytes += csr_bytes(n, strict_lower_nnz);
#endif
#ifdef HPCG_USE_SPARSE_SPMV
    local_bytes += csr_bytes(n, level->localNumberOfNonzeros);
#endif
#ifndef HPCG_NO_MPI
    if (!level->spsv_halo_rows.empty())
      local_bytes += csr_bytes(level->spsv_halo_rows.size(),
                               level->spsv_halo_cols.size());
#endif
    bytes += local_bytes * level->geom->size;
  }
  return bytes;
}
