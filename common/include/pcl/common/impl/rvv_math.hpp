/*
 * SPDX-License-Identifier: BSD-3-Clause
 *
 *  Point Cloud Library (PCL) - www.pointclouds.org
 *  Copyright (c) 2026-, Open Perception Inc.
 *  All rights reserved
 */

#pragma once

#if defined(__RVV10__)

#include <cstddef>
#include <limits>
#include <riscv_vector.h>

namespace pcl {

namespace detail {

inline vfloat32m2_t
acosRVVFromOneMinusDot(vfloat32m2_t u, std::size_t vl)
{
  const auto broadcast = [vl](float value) {
    return __riscv_vfmv_v_f_f32m2(value, vl);
  };
  // sqrt(u) * Q(u), where u = 1 - x. Linear programming minimizes the
  // largest sampled absolute angle error on [0, 1] before rounding to float.
  auto q = broadcast(0x1.41db96p-8f);
  q = __riscv_vfmacc_vv_f32m2(broadcast(-0x1.01ef24p-8f), u, q, vl);
  q = __riscv_vfmacc_vv_f32m2(broadcast(0x1.9b85bcp-7f), u, q, vl);
  q = __riscv_vfmacc_vv_f32m2(broadcast(0x1.999154p-6f), u, q, vl);
  q = __riscv_vfmacc_vv_f32m2(broadcast(0x1.e390ccp-4f), u, q, vl);
  q = __riscv_vfmacc_vv_f32m2(broadcast(0x1.6a096p+0f), u, q, vl);
  return __riscv_vfmul_vv_f32m2(__riscv_vfsqrt_v_f32m2(u, vl), q, vl);
}

} // namespace detail

/** \brief Approximate acos in radians for finite float inputs in [0, 1].
 * \param[in] x vector of inputs
 * \param[in] vl active vector length
 */
inline vfloat32m2_t
acos_RVV_f32m2(vfloat32m2_t x, std::size_t vl)
{
  const auto broadcast = [vl](float value) {
    return __riscv_vfmv_v_f_f32m2(value, vl);
  };
  const auto one = broadcast(1.0f);
  const auto u = __riscv_vfmax_vf_f32m2(__riscv_vfsub_vv_f32m2(one, x, vl), 0.0f, vl);

  return detail::acosRVVFromOneMinusDot(u, vl);
}

/** \brief Approximate the acute angle in radians between finite unit 3D vectors.
 * Each active lane contains one vector pair, arranged in six coordinate vectors.
 * The caller supplies normalized directions. A non-finite dot product returns
 * NaN for that lane. Float dot-product rounding and
 * acos approximation can change an inlier decision near the distance threshold
 * compared with a path using getAngle3D().
 */
inline vfloat32m2_t
getAcuteAngle3DRVV_f32m2(vfloat32m2_t x1,
                        vfloat32m2_t y1,
                        vfloat32m2_t z1,
                        vfloat32m2_t x2,
                        vfloat32m2_t y2,
                        vfloat32m2_t z2,
                        std::size_t vl)
{
  auto dot = __riscv_vfmul_vv_f32m2(x1, x2, vl);
  dot = __riscv_vfmacc_vv_f32m2(dot, y1, y2, vl);
  dot = __riscv_vfmacc_vv_f32m2(dot, z1, z2, vl);
  const auto abs_dot = __riscv_vfsgnjx_vv_f32m2(dot, dot, vl);
  // Clamp only finite dots. Inactive lanes keep u, so NaN or sqrt(-inf)
  // produces a NaN angle that fails the distance threshold comparison.
  const auto u = __riscv_vfrsub_vf_f32m2(abs_dot, 1.0f, vl);
  const auto finite = __riscv_vmflt_vf_f32m2_b16(abs_dot, std::numeric_limits<float>::infinity(), vl);
  const auto saturate = __riscv_vmand_mm_b16(
      finite, __riscv_vmfle_vf_f32m2_b16(u, 0.0f, vl), vl);
  const auto bounded_u = __riscv_vfmerge_vfm_f32m2(u, 0.0f, saturate, vl);
  return detail::acosRVVFromOneMinusDot(bounded_u, vl);
}

/** \brief Approximate the acute angle in radians to one unit direction.
 * The first direction varies by lane. The three scalar coefficients give the
 * second direction shared by all lanes. The dot uses the same float operation
 * order and non-finite handling as the two-vector form.
 */
inline vfloat32m2_t
getAcuteAngle3DRVV_f32m2(vfloat32m2_t x,
                        vfloat32m2_t y,
                        vfloat32m2_t z,
                        float a,
                        float b,
                        float c,
                        std::size_t vl)
{
  auto dot = __riscv_vfmul_vf_f32m2(x, a, vl);
  dot = __riscv_vfmacc_vf_f32m2(dot, b, y, vl);
  dot = __riscv_vfmacc_vf_f32m2(dot, c, z, vl);
  const auto abs_dot = __riscv_vfsgnjx_vv_f32m2(dot, dot, vl);
  // Keep u in masked-off lanes so that non-finite dots still yield NaN angles.
  const auto u = __riscv_vfrsub_vf_f32m2(abs_dot, 1.0f, vl);
  const auto finite = __riscv_vmflt_vf_f32m2_b16(abs_dot, std::numeric_limits<float>::infinity(), vl);
  const auto bounded_u = __riscv_vfmax_vf_f32m2_mu(finite, u, u, 0.0f, vl);
  return detail::acosRVVFromOneMinusDot(bounded_u, vl);
}

} // namespace pcl

#endif // __RVV10__
