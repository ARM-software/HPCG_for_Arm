// SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
// SPDX-License-Identifier: Apache-2.0

#include "MGKernelProfile.hpp"

#ifdef HPCG_PROFILE_MG_KERNELS
#include <array>
#include <cstdio>
#include <map>
#ifndef HPCG_NO_MPI
#include <mpi.h>
#endif

namespace {
struct Sample {
  unsigned long long calls = 0;
  double seconds = 0.0;
};

using LevelSamples = std::array<Sample, static_cast<int>(MGKernelOp::Count)>;
std::map<int, LevelSamples> samples;
int mg_depth = 0;

const char *const op_names[] = {
    "smoother_total", "lower_spsv", "upper_spsv", "upper_spmv",
    "smoother_halo_spmv", "presmoother_product_total",
    "presmoother_lower_spmv", "presmoother_halo_spmv", "backward_rhs"};
} // namespace

MGKernelProfileScope::MGKernelProfileScope() { ++mg_depth; }
MGKernelProfileScope::~MGKernelProfileScope() { --mg_depth; }

void ResetMGKernelProfile() { samples.clear(); }

MGKernelProfileTimer::MGKernelProfileTimer(int rows, MGKernelOp op)
    : rows_(rows), op_(op), active_(mg_depth > 0),
      start_(active_ ? std::chrono::steady_clock::now()
                     : std::chrono::steady_clock::time_point()) {}

MGKernelProfileTimer::~MGKernelProfileTimer() {
  if (!active_) return;
  const double seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start_)
          .count();
  Sample &sample = samples[rows_][static_cast<int>(op_)];
  ++sample.calls;
  sample.seconds += seconds;
}

void ReportMGKernelProfile() {
  int rank = 0;
#ifndef HPCG_NO_MPI
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
#endif
  for (const auto &level : samples) {
    for (int op = 0; op < static_cast<int>(MGKernelOp::Count); ++op) {
      const Sample &sample = level.second[op];
      if (sample.calls == 0) continue;
      std::fprintf(stderr,
                   "MG_KERNEL_PROFILE rank=%d rows=%d op=%s calls=%llu "
                   "total_s=%.9f avg_ms=%.6f\n",
                   rank, level.first, op_names[op], sample.calls,
                   sample.seconds, 1000.0 * sample.seconds / sample.calls);
    }
  }
}
#endif
