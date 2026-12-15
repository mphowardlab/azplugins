// Copyright (c) 2018-2020, Michael P. Howard
// Copyright (c) 2021-2026, Auburn University
// Part of azplugins, released under the BSD 3-Clause License.

// Adapted from hoomd/md/export_PotentialPairGPUKernel.cu.inc of HOOMD-blue.
// Copyright (c) 2009-2024 The Regents of the University of Michigan.
// Part of HOOMD-blue, released under the BSD 3-Clause License.

// See CMakeLists.txt for the source of these variables to be processed by CMake's
// configure_file().

// clang-format off
#include "hoomd/md/PotentialPairGPU.cuh"
#include "PairEvaluator@_evaluator@.h"

#define EVALUATOR_CLASS PairEvaluator@_evaluator@
// clang-format on

namespace hoomd
    {
namespace md
    {
namespace kernel
    {
template __attribute__((visibility("default"))) cudaError_t
gpu_compute_pair_forces<hoomd::azplugins::detail::EVALUATOR_CLASS>(
    const pair_args_t& pair_args,
    const hoomd::azplugins::detail::EVALUATOR_CLASS::param_type* d_params);
    } // end namespace kernel
    } // end namespace md
    } // end namespace hoomd
