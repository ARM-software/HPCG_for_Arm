// SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
// SPDX-License-Identifier: Apache-2.0

#ifndef MG_KERNEL_PROFILE_HPP
#define MG_KERNEL_PROFILE_HPP

#ifdef HPCG_PROFILE_MG_KERNELS
#include <chrono>

enum class MGKernelOp {
  Smoother,
  LowerSpSV,
  UpperSpSV,
  UpperSpMV,
  SmootherHaloSpMV,
  PresmootherProduct,
  PresmootherLowerSpMV,
  PresmootherHaloSpMV,
  BackwardRhs,
  Count
};

class MGKernelProfileScope {
public:
  MGKernelProfileScope();
  ~MGKernelProfileScope();
};

class MGKernelProfileTimer {
public:
  MGKernelProfileTimer(int rows, MGKernelOp op);
  ~MGKernelProfileTimer();

private:
  int rows_;
  MGKernelOp op_;
  bool active_;
  std::chrono::steady_clock::time_point start_;
};

void ReportMGKernelProfile();
void ResetMGKernelProfile();
#else
enum class MGKernelOp {
  Smoother,
  LowerSpSV,
  UpperSpSV,
  UpperSpMV,
  SmootherHaloSpMV,
  PresmootherProduct,
  PresmootherLowerSpMV,
  PresmootherHaloSpMV,
  BackwardRhs
};
class MGKernelProfileScope {
public:
  MGKernelProfileScope() {}
};
class MGKernelProfileTimer {
public:
  MGKernelProfileTimer(int, MGKernelOp) {}
};
inline void ReportMGKernelProfile() {}
inline void ResetMGKernelProfile() {}
#endif

#endif
