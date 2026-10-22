// SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
// SPDX-License-Identifier: Apache-2.0

// Select one sparse library for all sparse BLAS calls. Both libraries
// expose the same LP64 API, with different symbol prefixes.
#ifndef HPCG_SPARSE_SPMV_HPP
#define HPCG_SPARSE_SPMV_HPP

#ifdef HPCG_SPARSE_USE_PERFLIBS
#include "perflibs_sparse.h"
#define armpl_int_t perflibs_int_t
#define armpl_spmat_t perflibs_spmat_t
#define armpl_spmat_create_csr_d perflibs_spmat_create_csr_d
#define armpl_spmat_hint perflibs_spmat_hint
#define armpl_spmat_update_d perflibs_spmat_update_d
#define armpl_spmat_destroy perflibs_spmat_destroy
#define armpl_spmv_optimize perflibs_spmv_optimize
#define armpl_spmv_exec_d perflibs_spmv_exec_d
#define armpl_status_t perflibs_status_t
#define ARMPL_STATUS_SUCCESS PERFLIBS_STATUS_SUCCESS
#define armpl_spsv_optimize perflibs_spsv_optimize
#define armpl_spsv_exec_d perflibs_spsv_exec_d
#define ARMPL_SPARSE_HINT_STRUCTURE PERFLIBS_SPARSE_HINT_STRUCTURE
#define ARMPL_SPARSE_STRUCTURE_HPCG PERFLIBS_SPARSE_STRUCTURE_HPCG
#define ARMPL_SPARSE_HINT_SPMV_INVOCATIONS PERFLIBS_SPARSE_HINT_SPMV_INVOCATIONS
#define ARMPL_SPARSE_HINT_SPMV_OPERATION PERFLIBS_SPARSE_HINT_SPMV_OPERATION
#define ARMPL_SPARSE_HINT_SPSV_INVOCATIONS PERFLIBS_SPARSE_HINT_SPSV_INVOCATIONS
#define ARMPL_SPARSE_HINT_SPSV_OPERATION PERFLIBS_SPARSE_HINT_SPSV_OPERATION
#define ARMPL_SPARSE_INVOCATIONS_MANY PERFLIBS_SPARSE_INVOCATIONS_MANY
#define ARMPL_SPARSE_OPERATION_NOTRANS PERFLIBS_SPARSE_OPERATION_NOTRANS
#else
#include "armpl_sparse.h"
#endif

#endif
