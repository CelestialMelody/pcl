/*
 * Software License Agreement (BSD License)
 *
 *  Point Cloud Library (PCL) - www.pointclouds.org
 *  Copyright (c) 2010, Willow Garage, Inc.
 *  Copyright (c) 2012-, Open Perception, Inc.
 *
 *  All rights reserved.
 *
 *  Redistribution and use in source and binary forms, with or without
 *  modification, are permitted provided that the following conditions
 *  are met:
 *
 *   * Redistributions of source code must retain the above copyright
 *     notice, this list of conditions and the following disclaimer.
 *   * Redistributions in binary form must reproduce the above
 *     copyright notice, this list of conditions and the following
 *     disclaimer in the documentation and/or other materials provided
 *     with the distribution.
 *   * Neither the name of the copyright holder(s) nor the names of its
 *     contributors may be used to endorse or promote products derived
 *     from this software without specific prior written permission.
 *
 *  THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
 *  "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
 *  LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS
 *  FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
 *  COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
 *  INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,
 *  BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
 *  LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 *  CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
 *  LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN
 *  ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 *  POSSIBILITY OF SUCH DAMAGE.
 *
 * $Id$
 *
 */

#ifndef PCL_REGISTRATION_TRANSFORMATION_ESTIMATION_POINT_TO_PLANE_LLS_HPP_
#define PCL_REGISTRATION_TRANSFORMATION_ESTIMATION_POINT_TO_PLANE_LLS_HPP_

#include <pcl/cloud_iterator.h>

#include <Eigen/LU>

#include <cmath>
#include <cstddef>

#if defined(__RVV10__)
#include <pcl/rvv_point_load.h>
#include <pcl/rvv_point_traits.h>

#include <Eigen/Cholesky>
#include <riscv_vector.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <type_traits>
#endif

namespace pcl {

namespace registration {

namespace detail {

struct PointToPlaneLLSNormalEquation {
  Eigen::Matrix<double, 6, 6> ata = Eigen::Matrix<double, 6, 6>::Zero();
  Eigen::Matrix<double, 6, 1> atb = Eigen::Matrix<double, 6, 1>::Zero();
  std::size_t accepted_points = 0;
};

inline void
completePointToPlaneLLSNormalEquation(PointToPlaneLLSNormalEquation& eq)
{
  eq.ata.coeffRef(6) = eq.ata.coeff(1);
  eq.ata.coeffRef(12) = eq.ata.coeff(2);
  eq.ata.coeffRef(13) = eq.ata.coeff(8);
  eq.ata.coeffRef(18) = eq.ata.coeff(3);
  eq.ata.coeffRef(19) = eq.ata.coeff(9);
  eq.ata.coeffRef(20) = eq.ata.coeff(15);
  eq.ata.coeffRef(24) = eq.ata.coeff(4);
  eq.ata.coeffRef(25) = eq.ata.coeff(10);
  eq.ata.coeffRef(26) = eq.ata.coeff(16);
  eq.ata.coeffRef(27) = eq.ata.coeff(22);
  eq.ata.coeffRef(30) = eq.ata.coeff(5);
  eq.ata.coeffRef(31) = eq.ata.coeff(11);
  eq.ata.coeffRef(32) = eq.ata.coeff(17);
  eq.ata.coeffRef(33) = eq.ata.coeff(23);
  eq.ata.coeffRef(34) = eq.ata.coeff(29);
}

// Use the same row expression and accumulation order for iterator and indexed
// retries. Both accessors support operator->, including ordinary point pointers.
template <typename SourceIterator, typename TargetIterator>
inline void
accumulatePointToPlaneLLSPair(SourceIterator& source_it,
                              TargetIterator& target_it,
                              PointToPlaneLLSNormalEquation& eq)
{
  auto& ATA = eq.ata;
  auto& ATb = eq.atb;
  if (!std::isfinite(source_it->x) || !std::isfinite(source_it->y) ||
      !std::isfinite(source_it->z) || !std::isfinite(target_it->x) ||
      !std::isfinite(target_it->y) || !std::isfinite(target_it->z) ||
      !std::isfinite(target_it->normal_x) || !std::isfinite(target_it->normal_y) ||
      !std::isfinite(target_it->normal_z))
    return;

  const float& sx = source_it->x;
  const float& sy = source_it->y;
  const float& sz = source_it->z;
  const float& dx = target_it->x;
  const float& dy = target_it->y;
  const float& dz = target_it->z;
  const float& nx = target_it->normal[0];
  const float& ny = target_it->normal[1];
  const float& nz = target_it->normal[2];

  double a = nz * sy - ny * sz;
  double b = nx * sz - nz * sx;
  double c = ny * sx - nx * sy;

  //    0  1  2  3  4  5
  //    6  7  8  9 10 11
  //   12 13 14 15 16 17
  //   18 19 20 21 22 23
  //   24 25 26 27 28 29
  //   30 31 32 33 34 35

  ATA.coeffRef(0) += a * a;
  ATA.coeffRef(1) += a * b;
  ATA.coeffRef(2) += a * c;
  ATA.coeffRef(3) += a * nx;
  ATA.coeffRef(4) += a * ny;
  ATA.coeffRef(5) += a * nz;
  ATA.coeffRef(7) += b * b;
  ATA.coeffRef(8) += b * c;
  ATA.coeffRef(9) += b * nx;
  ATA.coeffRef(10) += b * ny;
  ATA.coeffRef(11) += b * nz;
  ATA.coeffRef(14) += c * c;
  ATA.coeffRef(15) += c * nx;
  ATA.coeffRef(16) += c * ny;
  ATA.coeffRef(17) += c * nz;
  ATA.coeffRef(21) += nx * nx;
  ATA.coeffRef(22) += nx * ny;
  ATA.coeffRef(23) += nx * nz;
  ATA.coeffRef(28) += ny * ny;
  ATA.coeffRef(29) += ny * nz;
  ATA.coeffRef(35) += nz * nz;

  double d = nx * dx + ny * dy + nz * dz - nx * sx - ny * sy - nz * sz;
  ATb.coeffRef(0) += a * d;
  ATb.coeffRef(1) += b * d;
  ATb.coeffRef(2) += c * d;
  ATb.coeffRef(3) += nx * d;
  ATb.coeffRef(4) += ny * d;
  ATb.coeffRef(5) += nz * d;
}

inline Eigen::Matrix<double, 6, 1>
solvePointToPlaneLLSOrdinary(PointToPlaneLLSNormalEquation& eq)
{
  completePointToPlaneLLSNormalEquation(eq);
  return eq.ata.inverse() * eq.atb;
}

#if defined(__RVV10__)
template <typename Scalar>
inline void
constructPointToPlaneLLSTransformationMatrix(
    const Eigen::Matrix<double, 6, 1>& x,
    Eigen::Matrix<Scalar, 4, 4>& transformation_matrix)
{
  const double alpha = x(0);
  const double beta = x(1);
  const double gamma = x(2);
  transformation_matrix = Eigen::Matrix<Scalar, 4, 4>::Zero();
  transformation_matrix(0, 0) =
      static_cast<Scalar>(std::cos(gamma) * std::cos(beta));
  transformation_matrix(0, 1) = static_cast<Scalar>(
      -std::sin(gamma) * std::cos(alpha) +
      std::cos(gamma) * std::sin(beta) * std::sin(alpha));
  transformation_matrix(0, 2) = static_cast<Scalar>(
      std::sin(gamma) * std::sin(alpha) +
      std::cos(gamma) * std::sin(beta) * std::cos(alpha));
  transformation_matrix(1, 0) =
      static_cast<Scalar>(std::sin(gamma) * std::cos(beta));
  transformation_matrix(1, 1) = static_cast<Scalar>(
      std::cos(gamma) * std::cos(alpha) +
      std::sin(gamma) * std::sin(beta) * std::sin(alpha));
  transformation_matrix(1, 2) = static_cast<Scalar>(
      -std::cos(gamma) * std::sin(alpha) +
      std::sin(gamma) * std::sin(beta) * std::cos(alpha));
  transformation_matrix(2, 0) = static_cast<Scalar>(-std::sin(beta));
  transformation_matrix(2, 1) =
      static_cast<Scalar>(std::cos(beta) * std::sin(alpha));
  transformation_matrix(2, 2) =
      static_cast<Scalar>(std::cos(beta) * std::cos(alpha));
  transformation_matrix(0, 3) = static_cast<Scalar>(x(3));
  transformation_matrix(1, 3) = static_cast<Scalar>(x(4));
  transformation_matrix(2, 3) = static_cast<Scalar>(x(5));
  transformation_matrix(3, 3) = static_cast<Scalar>(1);
}

inline bool
trySolvePointToPlaneLLSNormalEquation(PointToPlaneLLSNormalEquation& eq,
                                     Eigen::Matrix4f& transformation_matrix)
{
  using Matrix6d = Eigen::Matrix<double, 6, 6>;
  using Vector6d = Eigen::Matrix<double, 6, 1>;

  const Vector6d diagonal = eq.ata.diagonal();
  if (!(diagonal.array() > 0.0).all())
    return false;

  completePointToPlaneLLSNormalEquation(eq);
  // Scale the design columns to unit norm before estimating the condition number.
  const Vector6d inverse_norms = diagonal.cwiseSqrt().cwiseInverse();
  const auto scaling = inverse_norms.asDiagonal();
  const Matrix6d scaled_ata = scaling * eq.ata * scaling;
  const Eigen::LLT<Matrix6d> factor(scaled_ata);
  // Nearly dependent columns can amplify rounding errors in the float row coefficients.
  constexpr double min_reciprocal_condition =
      80 * std::numeric_limits<float>::epsilon();
  if (factor.info() != Eigen::Success || !(factor.rcond() > min_reciprocal_condition))
    return false;

  const Vector6d scaled_atb = scaling * eq.atb;
  const Vector6d x = scaling * factor.solve(scaled_atb);
  Eigen::Matrix4f candidate;
  constructPointToPlaneLLSTransformationMatrix(x, candidate);
  if (!candidate.allFinite())
    return false;

  transformation_matrix = candidate;
  return true;
}

inline vbool32_t
finitePointToPlaneLLSF32M1(vfloat32m1_t value, const std::size_t vl)
{
  const vfloat32m1_t abs_value = __riscv_vfabs_v_f32m1(value, vl);
  return __riscv_vmfle_vf_f32m1_b32(abs_value, std::numeric_limits<float>::max(), vl);
}

inline double
reducePointToPlaneLLSSumF64M2(vfloat64m2_t value, const std::size_t vl)
{
  const vfloat64m1_t zero = __riscv_vfmv_v_f_f64m1(0.0, 1);
  const vfloat64m1_t reduced = __riscv_vfredosum_vs_f64m2_f64m1(value, zero, vl);
  return __riscv_vfmv_f_s_f64m1_f64(reduced);
}

inline void
computePointToPlaneLLSReductionVectors(vfloat32m1_t sx,
                                       vfloat32m1_t sy,
                                       vfloat32m1_t sz,
                                       vfloat32m1_t dx,
                                       vfloat32m1_t dy,
                                       vfloat32m1_t dz,
                                       const std::size_t vl,
                                       vfloat32m1_t& a,
                                       vfloat32m1_t& b,
                                       vfloat32m1_t& c,
                                       vfloat32m1_t& d,
                                       vfloat32m1_t& nx,
                                       vfloat32m1_t& ny,
                                       vfloat32m1_t& nz,
                                       vbool32_t& keep)
{
  // Mask the same nine fields as the iterator and zero excluded contributions.
  keep = finitePointToPlaneLLSF32M1(sx, vl);
  keep = __riscv_vmand_mm_b32(keep, finitePointToPlaneLLSF32M1(sy, vl), vl);
  keep = __riscv_vmand_mm_b32(keep, finitePointToPlaneLLSF32M1(sz, vl), vl);
  keep = __riscv_vmand_mm_b32(keep, finitePointToPlaneLLSF32M1(dx, vl), vl);
  keep = __riscv_vmand_mm_b32(keep, finitePointToPlaneLLSF32M1(dy, vl), vl);
  keep = __riscv_vmand_mm_b32(keep, finitePointToPlaneLLSF32M1(dz, vl), vl);
  keep = __riscv_vmand_mm_b32(keep, finitePointToPlaneLLSF32M1(nx, vl), vl);
  keep = __riscv_vmand_mm_b32(keep, finitePointToPlaneLLSF32M1(ny, vl), vl);
  keep = __riscv_vmand_mm_b32(keep, finitePointToPlaneLLSF32M1(nz, vl), vl);

  // vfmsac computes lhs * rhs - dst, giving the signs of the cross product p x n.
  a = __riscv_vfmul_vv_f32m1(ny, sz, vl);
  a = __riscv_vfmsac_vv_f32m1(a, nz, sy, vl);
  b = __riscv_vfmul_vv_f32m1(nz, sx, vl);
  b = __riscv_vfmsac_vv_f32m1(b, nx, sz, vl);
  c = __riscv_vfmul_vv_f32m1(nx, sy, vl);
  c = __riscv_vfmsac_vv_f32m1(c, ny, sx, vl);

  // Match the tested iterator's rounding order: round the y product first,
  // then fuse the x and z terms before subtracting the source projection.
  d = __riscv_vfmul_vv_f32m1(ny, dy, vl);
  d = __riscv_vfmacc_vv_f32m1(d, nx, dx, vl);
  d = __riscv_vfmacc_vv_f32m1(d, nz, dz, vl);
  d = __riscv_vfnmsac_vv_f32m1(d, nx, sx, vl);
  d = __riscv_vfnmsac_vv_f32m1(d, ny, sy, vl);
  d = __riscv_vfnmsac_vv_f32m1(d, nz, sz, vl);

  const vfloat32m1_t zero = __riscv_vfmv_v_f_f32m1(0.0f, vl);
  a = __riscv_vmerge_vvm_f32m1(zero, a, keep, vl);
  b = __riscv_vmerge_vvm_f32m1(zero, b, keep, vl);
  c = __riscv_vmerge_vvm_f32m1(zero, c, keep, vl);
  d = __riscv_vmerge_vvm_f32m1(zero, d, keep, vl);
  nx = __riscv_vmerge_vvm_f32m1(zero, nx, keep, vl);
  ny = __riscv_vmerge_vvm_f32m1(zero, ny, keep, vl);
  nz = __riscv_vmerge_vvm_f32m1(zero, nz, keep, vl);
}

template <typename PointSource,
          typename PointTarget,
          typename SrcLayout,
          typename TgtLayout>
inline void
loadPointToPlaneLLSFullReductionVectors(const std::uint8_t* source_base,
                                        const std::uint8_t* target_base,
                                        const std::size_t i,
                                        const std::size_t vl,
                                        vfloat32m1_t& a,
                                        vfloat32m1_t& b,
                                        vfloat32m1_t& c,
                                        vfloat32m1_t& d,
                                        vfloat32m1_t& nx,
                                        vfloat32m1_t& ny,
                                        vfloat32m1_t& nz,
                                        vbool32_t& keep)
{
  vfloat32m1_t sx, sy, sz;
  pcl::rvv_load::strided_load3_f32m1<sizeof(PointSource),
                                     SrcLayout::kX,
                                     SrcLayout::kY,
                                     SrcLayout::kZ>(
      source_base + i * sizeof(PointSource), vl, sx, sy, sz);

  vfloat32m1_t dx, dy, dz;
  pcl::rvv_load::strided_load3_f32m1<sizeof(PointTarget),
                                     TgtLayout::kX,
                                     TgtLayout::kY,
                                     TgtLayout::kZ>(
      target_base + i * sizeof(PointTarget), vl, dx, dy, dz);

  nx = __riscv_vlse32_v_f32m1(
      reinterpret_cast<const float*>(target_base + i * sizeof(PointTarget) + TgtLayout::kNX),
      sizeof(PointTarget), vl);
  ny = __riscv_vlse32_v_f32m1(
      reinterpret_cast<const float*>(target_base + i * sizeof(PointTarget) + TgtLayout::kNY),
      sizeof(PointTarget), vl);
  nz = __riscv_vlse32_v_f32m1(reinterpret_cast<const float*>(target_base +
                                                             i * sizeof(PointTarget) +
                                                             TgtLayout::kNZ),
                              sizeof(PointTarget),
                              vl);

  computePointToPlaneLLSReductionVectors(
      sx, sy, sz, dx, dy, dz, vl, a, b, c, d, nx, ny, nz, keep);
}

// Store only the current block. A 64-row block occupies 1792 bytes.
struct PointToPlaneLLSRowBlock {
  static constexpr std::size_t max_rows = 64;
  float a[max_rows], b[max_rows], c[max_rows], d[max_rows];
  float nx[max_rows], ny[max_rows], nz[max_rows];
};

// Read each block in four passes to keep fewer accumulators live at once.
// f32m1 and f64m2 have the same lane count, so products can accumulate directly in
// double.
inline void
accumulatePointToPlaneLLSBlockGroupA(const PointToPlaneLLSRowBlock& rows,
                                     const std::size_t end,
                                     PointToPlaneLLSNormalEquation& eq)
{
  const std::size_t vlmax = __riscv_vsetvlmax_e32m1();
  const vfloat64m2_t zero = __riscv_vfmv_v_f_f64m2(0.0, vlmax);
  vfloat64m2_t aa = zero, ab = zero, ac = zero, anx = zero, any = zero, anz = zero;
  vfloat64m2_t ad = zero;
  for (std::size_t i = 0; i < end;) {
    const std::size_t vl = __riscv_vsetvl_e32m1(end - i);
    const auto a = __riscv_vle32_v_f32m1(rows.a + i, vl);
    const auto b = __riscv_vle32_v_f32m1(rows.b + i, vl);
    const auto c = __riscv_vle32_v_f32m1(rows.c + i, vl);
    const auto d = __riscv_vle32_v_f32m1(rows.d + i, vl);
    const auto nx = __riscv_vle32_v_f32m1(rows.nx + i, vl);
    const auto ny = __riscv_vle32_v_f32m1(rows.ny + i, vl);
    const auto nz = __riscv_vle32_v_f32m1(rows.nz + i, vl);
    aa = __riscv_vfwmacc_vv_f64m2_tu(aa, a, a, vl);
    ab = __riscv_vfwmacc_vv_f64m2_tu(ab, a, b, vl);
    ac = __riscv_vfwmacc_vv_f64m2_tu(ac, a, c, vl);
    anx = __riscv_vfwmacc_vv_f64m2_tu(anx, a, nx, vl);
    any = __riscv_vfwmacc_vv_f64m2_tu(any, a, ny, vl);
    anz = __riscv_vfwmacc_vv_f64m2_tu(anz, a, nz, vl);
    ad = __riscv_vfwmacc_vv_f64m2_tu(ad, a, d, vl);
    i += vl;
  }
  eq.ata.coeffRef(0) += reducePointToPlaneLLSSumF64M2(aa, vlmax);
  eq.ata.coeffRef(1) += reducePointToPlaneLLSSumF64M2(ab, vlmax);
  eq.ata.coeffRef(2) += reducePointToPlaneLLSSumF64M2(ac, vlmax);
  eq.ata.coeffRef(3) += reducePointToPlaneLLSSumF64M2(anx, vlmax);
  eq.ata.coeffRef(4) += reducePointToPlaneLLSSumF64M2(any, vlmax);
  eq.ata.coeffRef(5) += reducePointToPlaneLLSSumF64M2(anz, vlmax);
  eq.atb.coeffRef(0) += reducePointToPlaneLLSSumF64M2(ad, vlmax);
}

inline void
accumulatePointToPlaneLLSBlockGroupB(const PointToPlaneLLSRowBlock& rows,
                                     const std::size_t end,
                                     PointToPlaneLLSNormalEquation& eq)
{
  const std::size_t vlmax = __riscv_vsetvlmax_e32m1();
  const vfloat64m2_t zero = __riscv_vfmv_v_f_f64m2(0.0, vlmax);
  vfloat64m2_t bb = zero, bc = zero, bnx = zero, bny = zero, bnz = zero, bd = zero;
  for (std::size_t i = 0; i < end;) {
    const std::size_t vl = __riscv_vsetvl_e32m1(end - i);
    const auto b = __riscv_vle32_v_f32m1(rows.b + i, vl);
    const auto c = __riscv_vle32_v_f32m1(rows.c + i, vl);
    const auto d = __riscv_vle32_v_f32m1(rows.d + i, vl);
    const auto nx = __riscv_vle32_v_f32m1(rows.nx + i, vl);
    const auto ny = __riscv_vle32_v_f32m1(rows.ny + i, vl);
    const auto nz = __riscv_vle32_v_f32m1(rows.nz + i, vl);
    bb = __riscv_vfwmacc_vv_f64m2_tu(bb, b, b, vl);
    bc = __riscv_vfwmacc_vv_f64m2_tu(bc, b, c, vl);
    bnx = __riscv_vfwmacc_vv_f64m2_tu(bnx, b, nx, vl);
    bny = __riscv_vfwmacc_vv_f64m2_tu(bny, b, ny, vl);
    bnz = __riscv_vfwmacc_vv_f64m2_tu(bnz, b, nz, vl);
    bd = __riscv_vfwmacc_vv_f64m2_tu(bd, b, d, vl);
    i += vl;
  }
  eq.ata.coeffRef(7) += reducePointToPlaneLLSSumF64M2(bb, vlmax);
  eq.ata.coeffRef(8) += reducePointToPlaneLLSSumF64M2(bc, vlmax);
  eq.ata.coeffRef(9) += reducePointToPlaneLLSSumF64M2(bnx, vlmax);
  eq.ata.coeffRef(10) += reducePointToPlaneLLSSumF64M2(bny, vlmax);
  eq.ata.coeffRef(11) += reducePointToPlaneLLSSumF64M2(bnz, vlmax);
  eq.atb.coeffRef(1) += reducePointToPlaneLLSSumF64M2(bd, vlmax);
}

inline void
accumulatePointToPlaneLLSBlockGroupC(const PointToPlaneLLSRowBlock& rows,
                                     const std::size_t end,
                                     PointToPlaneLLSNormalEquation& eq)
{
  const std::size_t vlmax = __riscv_vsetvlmax_e32m1();
  const vfloat64m2_t zero = __riscv_vfmv_v_f_f64m2(0.0, vlmax);
  vfloat64m2_t cc = zero, cnx = zero, cny = zero, cnz = zero, cd = zero;
  for (std::size_t i = 0; i < end;) {
    const std::size_t vl = __riscv_vsetvl_e32m1(end - i);
    const auto c = __riscv_vle32_v_f32m1(rows.c + i, vl);
    const auto d = __riscv_vle32_v_f32m1(rows.d + i, vl);
    const auto nx = __riscv_vle32_v_f32m1(rows.nx + i, vl);
    const auto ny = __riscv_vle32_v_f32m1(rows.ny + i, vl);
    const auto nz = __riscv_vle32_v_f32m1(rows.nz + i, vl);
    cc = __riscv_vfwmacc_vv_f64m2_tu(cc, c, c, vl);
    cnx = __riscv_vfwmacc_vv_f64m2_tu(cnx, c, nx, vl);
    cny = __riscv_vfwmacc_vv_f64m2_tu(cny, c, ny, vl);
    cnz = __riscv_vfwmacc_vv_f64m2_tu(cnz, c, nz, vl);
    cd = __riscv_vfwmacc_vv_f64m2_tu(cd, c, d, vl);
    i += vl;
  }
  eq.ata.coeffRef(14) += reducePointToPlaneLLSSumF64M2(cc, vlmax);
  eq.ata.coeffRef(15) += reducePointToPlaneLLSSumF64M2(cnx, vlmax);
  eq.ata.coeffRef(16) += reducePointToPlaneLLSSumF64M2(cny, vlmax);
  eq.ata.coeffRef(17) += reducePointToPlaneLLSSumF64M2(cnz, vlmax);
  eq.atb.coeffRef(2) += reducePointToPlaneLLSSumF64M2(cd, vlmax);
}

inline void
accumulatePointToPlaneLLSBlockGroupN(const PointToPlaneLLSRowBlock& rows,
                                     const std::size_t end,
                                     PointToPlaneLLSNormalEquation& eq)
{
  const std::size_t vlmax = __riscv_vsetvlmax_e32m1();
  const vfloat64m2_t zero = __riscv_vfmv_v_f_f64m2(0.0, vlmax);
  vfloat64m2_t nxnx = zero, nxny = zero, nxnz = zero;
  vfloat64m2_t nyny = zero, nynz = zero, nznz = zero;
  vfloat64m2_t nxd = zero, nyd = zero, nzd = zero;
  for (std::size_t i = 0; i < end;) {
    const std::size_t vl = __riscv_vsetvl_e32m1(end - i);
    const auto d = __riscv_vle32_v_f32m1(rows.d + i, vl);
    const auto nx = __riscv_vle32_v_f32m1(rows.nx + i, vl);
    const auto ny = __riscv_vle32_v_f32m1(rows.ny + i, vl);
    const auto nz = __riscv_vle32_v_f32m1(rows.nz + i, vl);
    nxnx = __riscv_vfwmacc_vv_f64m2_tu(nxnx, nx, nx, vl);
    nxny = __riscv_vfwmacc_vv_f64m2_tu(nxny, nx, ny, vl);
    nxnz = __riscv_vfwmacc_vv_f64m2_tu(nxnz, nx, nz, vl);
    nyny = __riscv_vfwmacc_vv_f64m2_tu(nyny, ny, ny, vl);
    nynz = __riscv_vfwmacc_vv_f64m2_tu(nynz, ny, nz, vl);
    nznz = __riscv_vfwmacc_vv_f64m2_tu(nznz, nz, nz, vl);
    nxd = __riscv_vfwmacc_vv_f64m2_tu(nxd, nx, d, vl);
    nyd = __riscv_vfwmacc_vv_f64m2_tu(nyd, ny, d, vl);
    nzd = __riscv_vfwmacc_vv_f64m2_tu(nzd, nz, d, vl);
    i += vl;
  }
  eq.ata.coeffRef(21) += reducePointToPlaneLLSSumF64M2(nxnx, vlmax);
  eq.ata.coeffRef(22) += reducePointToPlaneLLSSumF64M2(nxny, vlmax);
  eq.ata.coeffRef(23) += reducePointToPlaneLLSSumF64M2(nxnz, vlmax);
  eq.ata.coeffRef(28) += reducePointToPlaneLLSSumF64M2(nyny, vlmax);
  eq.ata.coeffRef(29) += reducePointToPlaneLLSSumF64M2(nynz, vlmax);
  eq.ata.coeffRef(35) += reducePointToPlaneLLSSumF64M2(nznz, vlmax);
  eq.atb.coeffRef(3) += reducePointToPlaneLLSSumF64M2(nxd, vlmax);
  eq.atb.coeffRef(4) += reducePointToPlaneLLSSumF64M2(nyd, vlmax);
  eq.atb.coeffRef(5) += reducePointToPlaneLLSSumF64M2(nzd, vlmax);
}

// Form the rows once, then reuse the filtered coefficients in all four groups.
template <typename LoadRows>
inline void
accumulatePointToPlaneLLSBlocks(std::size_t nr_points,
                                const LoadRows& load_rows,
                                PointToPlaneLLSNormalEquation& eq)
{
  constexpr auto block_rows = PointToPlaneLLSRowBlock::max_rows;
  PointToPlaneLLSRowBlock rows;
  eq = PointToPlaneLLSNormalEquation{};
  for (std::size_t begin = 0; begin < nr_points;) {
    const std::size_t count = std::min(block_rows, nr_points - begin);
    for (std::size_t i = 0; i < count;) {
      const std::size_t vl = __riscv_vsetvl_e32m1(count - i);
      vfloat32m1_t a, b, c, d, nx, ny, nz;
      vbool32_t keep;
      load_rows(begin + i, vl, a, b, c, d, nx, ny, nz, keep);
      eq.accepted_points += __riscv_vcpop_m_b32(keep, vl);
      __riscv_vse32_v_f32m1(rows.a + i, a, vl);
      __riscv_vse32_v_f32m1(rows.b + i, b, vl);
      __riscv_vse32_v_f32m1(rows.c + i, c, vl);
      __riscv_vse32_v_f32m1(rows.d + i, d, vl);
      __riscv_vse32_v_f32m1(rows.nx + i, nx, vl);
      __riscv_vse32_v_f32m1(rows.ny + i, ny, vl);
      __riscv_vse32_v_f32m1(rows.nz + i, nz, vl);
      i += vl;
    }
    accumulatePointToPlaneLLSBlockGroupA(rows, count, eq);
    accumulatePointToPlaneLLSBlockGroupB(rows, count, eq);
    accumulatePointToPlaneLLSBlockGroupC(rows, count, eq);
    accumulatePointToPlaneLLSBlockGroupN(rows, count, eq);
    begin += count;
  }
}

template <typename PointSource, typename PointTarget>
inline bool
buildPointToPlaneLLSFullCloudBlockRVVFusedFormula(
    const pcl::PointCloud<PointSource>& cloud_src,
    const pcl::PointCloud<PointTarget>& cloud_tgt,
    PointToPlaneLLSNormalEquation& eq)
{
  using SrcLayout = pcl::rvv::RVVXYZFloatLayout<PointSource>;
  using TgtLayout = pcl::rvv::RVVXYZNormalFloatLayout<PointTarget>;

  const std::size_t nr_points = cloud_src.size();
  // Instantiate the vector loop only when both layouts provide usable field offsets.
  if constexpr (!SrcLayout::value || !TgtLayout::value) {
    return false;
  }
  else {
    // Check the point count, vector length and 32-bit byte offset limits for both
    // clouds.
    if (cloud_tgt.size() != nr_points || nr_points < 64 ||
        __riscv_vsetvlmax_e32m1() > PointToPlaneLLSRowBlock::max_rows ||
        cloud_src.size() > pcl::rvv::rvvMaxU32ByteOffsetElements<PointSource>() ||
        cloud_tgt.size() > pcl::rvv::rvvMaxU32ByteOffsetElements<PointTarget>()) {
      return false;
    }

    const auto* source_base =
        reinterpret_cast<const std::uint8_t*>(cloud_src.points.data());
    const auto* target_base =
        reinterpret_cast<const std::uint8_t*>(cloud_tgt.points.data());
    const auto load_rows = [&](std::size_t i,
                               std::size_t vl,
                               vfloat32m1_t& a,
                               vfloat32m1_t& b,
                               vfloat32m1_t& c,
                               vfloat32m1_t& d,
                               vfloat32m1_t& nx,
                               vfloat32m1_t& ny,
                               vfloat32m1_t& nz,
                               vbool32_t& keep) {
      loadPointToPlaneLLSFullReductionVectors<PointSource,
                                              PointTarget,
                                              SrcLayout,
                                              TgtLayout>(
          source_base, target_base, i, vl, a, b, c, d, nx, ny, nz, keep);
    };
    accumulatePointToPlaneLLSBlocks(nr_points, load_rows, eq);
    return true;
  }
}

template <typename PointSource, typename PointTarget>
inline bool
estimatePointToPlaneLLSFullCloudBlockRVVFusedFormula(
    const pcl::PointCloud<PointSource>& cloud_src,
    const pcl::PointCloud<PointTarget>& cloud_tgt,
    Eigen::Matrix4f& transformation_matrix)
{
  PointToPlaneLLSNormalEquation eq;
  if (!buildPointToPlaneLLSFullCloudBlockRVVFusedFormula(cloud_src, cloud_tgt, eq))
    return false;
  // Retry with the iterator if single-precision row coefficients overflow.
  if (!eq.ata.allFinite() || !eq.atb.allFinite())
    return false;
  return trySolvePointToPlaneLLSNormalEquation(eq, transformation_matrix);
}

template <typename PointSource, typename PointTarget, typename Scalar>
inline bool
estimatePointToPlaneLLSFullCloudRVV(const pcl::PointCloud<PointSource>& cloud_src,
                                    const pcl::PointCloud<PointTarget>& cloud_tgt,
                                    Eigen::Matrix<Scalar, 4, 4>& transformation_matrix)
{
  if constexpr (std::is_same_v<Scalar, float>) {
    return estimatePointToPlaneLLSFullCloudBlockRVVFusedFormula(
        cloud_src, cloud_tgt, transformation_matrix);
  }
  return false;
}

template <typename PointT, std::size_t X, std::size_t Y, std::size_t Z>
inline void
loadPointToPlaneLLSIndexedFields(const std::uint8_t* base,
                                 vuint32m2_t offsets,
                                 std::size_t vl,
                                 vfloat32m1_t& x,
                                 vfloat32m1_t& y,
                                 vfloat32m1_t& z)
{
  // Only the first e32,m1 lanes are active. Reuse the common indexed loader,
  // then use its low register for the existing e32,m1 row computation.
  vfloat32m2_t vx, vy, vz;
  pcl::rvv_load::indexed_load3_f32m2<PointT, X, Y, Z>(base, offsets, vl, vx, vy, vz);
  x = __riscv_vlmul_trunc_v_f32m2_f32m1(vx);
  y = __riscv_vlmul_trunc_v_f32m2_f32m1(vy);
  z = __riscv_vlmul_trunc_v_f32m2_f32m1(vz);
}

template <bool IndexedTarget, typename PairRecords>
inline void
loadPointToPlaneLLSPairIndices(const PairRecords& pairs,
                               const pcl::Indices* indices_tgt,
                               std::size_t i,
                               std::size_t vl,
                               vuint32m2_t& src,
                               vuint32m2_t& tgt)
{
  if constexpr (std::is_same_v<PairRecords, pcl::Correspondences>) {
    // Correspondence distance/weight is irrelevant to the unweighted estimator.
    const auto& first = pairs[i];
    src = __riscv_vlse32_v_u32m2(
        reinterpret_cast<const std::uint32_t*>(&first.index_query), sizeof(first), vl);
    tgt = __riscv_vlse32_v_u32m2(
        reinterpret_cast<const std::uint32_t*>(&first.index_match), sizeof(first), vl);
  }
  else {
    src = __riscv_vle32_v_u32m2(
        reinterpret_cast<const std::uint32_t*>(pairs.data() + i), vl);
    if constexpr (IndexedTarget)
      tgt = __riscv_vle32_v_u32m2(
          reinterpret_cast<const std::uint32_t*>(indices_tgt->data() + i), vl);
  }
}

template <bool IndexedTarget,
          typename PointSource,
          typename PointTarget,
          typename PairRecords>
inline void
loadPointToPlaneLLSIndexedReductionVectors(const std::uint8_t* source_base,
                                           const std::uint8_t* target_base,
                                           const PairRecords& pairs,
                                           const pcl::Indices* indices_tgt,
                                           std::size_t i,
                                           std::size_t vl,
                                           vfloat32m1_t& a,
                                           vfloat32m1_t& b,
                                           vfloat32m1_t& c,
                                           vfloat32m1_t& d,
                                           vfloat32m1_t& nx,
                                           vfloat32m1_t& ny,
                                           vfloat32m1_t& nz,
                                           vbool32_t& keep)
{
  using SrcLayout = pcl::rvv::RVVXYZFloatLayout<PointSource>;
  using TgtLayout = pcl::rvv::RVVXYZNormalFloatLayout<PointTarget>;
  vuint32m2_t src_indices, tgt_indices;
  loadPointToPlaneLLSPairIndices<IndexedTarget>(
      pairs, indices_tgt, i, vl, src_indices, tgt_indices);
  vfloat32m1_t sx, sy, sz, dx, dy, dz;
  const auto src_offsets =
      pcl::rvv_load::byte_offsets_u32m2<PointSource>(src_indices, vl);
  loadPointToPlaneLLSIndexedFields<PointSource,
                                   SrcLayout::kX,
                                   SrcLayout::kY,
                                   SrcLayout::kZ>(
      source_base, src_offsets, vl, sx, sy, sz);
  if constexpr (IndexedTarget) {
    const auto tgt_offsets =
        pcl::rvv_load::byte_offsets_u32m2<PointTarget>(tgt_indices, vl);
    loadPointToPlaneLLSIndexedFields<PointTarget,
                                     TgtLayout::kX,
                                     TgtLayout::kY,
                                     TgtLayout::kZ>(
        target_base, tgt_offsets, vl, dx, dy, dz);
    loadPointToPlaneLLSIndexedFields<PointTarget,
                                     TgtLayout::kNX,
                                     TgtLayout::kNY,
                                     TgtLayout::kNZ>(
        target_base, tgt_offsets, vl, nx, ny, nz);
  }
  else {
    const auto* base = target_base + i * sizeof(PointTarget);
    pcl::rvv_load::strided_load3_f32m1<sizeof(PointTarget),
                                       TgtLayout::kX,
                                       TgtLayout::kY,
                                       TgtLayout::kZ>(base, vl, dx, dy, dz);
    pcl::rvv_load::strided_load3_f32m1<sizeof(PointTarget),
                                       TgtLayout::kNX,
                                       TgtLayout::kNY,
                                       TgtLayout::kNZ>(base, vl, nx, ny, nz);
  }
  computePointToPlaneLLSReductionVectors(
      sx, sy, sz, dx, dy, dz, vl, a, b, c, d, nx, ny, nz, keep);
}

inline constexpr std::size_t kPointToPlaneLLSMinIndexedPairs = 64;

template <typename PointSource, typename PointTarget>
inline bool
pointToPlaneLLSIndexedRangeSupported(std::size_t source_count,
                                     std::size_t target_count,
                                     std::size_t pair_count,
                                     std::size_t vlmax)
{
  return pair_count >= kPointToPlaneLLSMinIndexedPairs &&
         vlmax <= PointToPlaneLLSRowBlock::max_rows &&
         source_count <= pcl::rvv::rvvMaxU32ByteOffsetElements<PointSource>() &&
         target_count <= pcl::rvv::rvvMaxU32ByteOffsetElements<PointTarget>();
}

template <bool IndexedTarget,
          typename PointSource,
          typename PointTarget,
          typename PairRecords>
inline bool
buildPointToPlaneLLSIndexedBlockRVV(const pcl::PointCloud<PointSource>& cloud_src,
                                    const pcl::PointCloud<PointTarget>& cloud_tgt,
                                    const PairRecords& pairs,
                                    const pcl::Indices* indices_tgt,
                                    PointToPlaneLLSNormalEquation& eq)
{
  using SrcLayout = pcl::rvv::RVVXYZFloatLayout<PointSource>;
  using TgtLayout = pcl::rvv::RVVXYZNormalFloatLayout<PointTarget>;
  // The common indexed helpers require the actual point type to be standard-layout.
  // The registered layout traits also accept some wrappers around a standard-layout
  // POD.
  if constexpr (!SrcLayout::value || !TgtLayout::value ||
                !std::is_standard_layout_v<PointSource> ||
                !std::is_standard_layout_v<PointTarget> ||
                alignof(PointSource) < alignof(float) ||
                alignof(PointTarget) < alignof(float) ||
                sizeof(pcl::index_t) != sizeof(std::uint32_t) ||
                !std::is_standard_layout_v<pcl::Correspondence>) {
    return false;
  }
  else {
    const std::size_t nr_points = pairs.size();
    if constexpr (!IndexedTarget) {
      if (cloud_tgt.size() != nr_points)
        return false;
    }
    else if constexpr (!std::is_same_v<PairRecords, pcl::Correspondences>) {
      if (!indices_tgt || indices_tgt->size() != nr_points)
        return false;
    }
    const std::size_t vlmax = __riscv_vsetvlmax_e32m1();
    // Like the iterator, assume the supplied indices refer to existing points.
    // Bound offsets using the original cloud sizes, not the pair-list length.
    if (!pointToPlaneLLSIndexedRangeSupported<PointSource, PointTarget>(
            cloud_src.size(), cloud_tgt.size(), nr_points, vlmax))
      return false;

    const auto* source_base =
        reinterpret_cast<const std::uint8_t*>(cloud_src.points.data());
    const auto* target_base =
        reinterpret_cast<const std::uint8_t*>(cloud_tgt.points.data());
    const auto load_rows = [&](std::size_t i,
                               std::size_t vl,
                               vfloat32m1_t& a,
                               vfloat32m1_t& b,
                               vfloat32m1_t& c,
                               vfloat32m1_t& d,
                               vfloat32m1_t& nx,
                               vfloat32m1_t& ny,
                               vfloat32m1_t& nz,
                               vbool32_t& keep) {
      loadPointToPlaneLLSIndexedReductionVectors<IndexedTarget,
                                                 PointSource,
                                                 PointTarget>(source_base,
                                                              target_base,
                                                              pairs,
                                                              indices_tgt,
                                                              i,
                                                              vl,
                                                              a,
                                                              b,
                                                              c,
                                                              d,
                                                              nx,
                                                              ny,
                                                              nz,
                                                              keep);
    };
    accumulatePointToPlaneLLSBlocks(nr_points, load_rows, eq);
    return true;
  }
}

// A finite equation can still fail the protected solve. Start over from
// the original pairs without allocating index copies or virtual iterators.
template <bool IndexedTarget,
          typename PointSource,
          typename PointTarget,
          typename PairRecords>
inline void
retryPointToPlaneLLSIndexed(const pcl::PointCloud<PointSource>& source,
                            const pcl::PointCloud<PointTarget>& target,
                            const PairRecords& pairs,
                            const pcl::Indices* indices_tgt,
                            Eigen::Matrix4f& transformation_matrix)
{
  PointToPlaneLLSNormalEquation eq;
  for (std::size_t i = 0; i < pairs.size(); ++i) {
    const PointSource* src;
    const PointTarget* tgt;
    if constexpr (std::is_same_v<PairRecords, pcl::Correspondences>) {
      src = &source[pairs[i].index_query];
      tgt = &target[pairs[i].index_match];
    }
    else {
      src = &source[pairs[i]];
      if constexpr (IndexedTarget)
        tgt = &target[(*indices_tgt)[i]];
      else
        tgt = &target[i];
    }
    accumulatePointToPlaneLLSPair(src, tgt, eq);
  }
  const auto x = solvePointToPlaneLLSOrdinary(eq);
  constructPointToPlaneLLSTransformationMatrix(x, transformation_matrix);
}

template <bool IndexedTarget,
          typename PointSource,
          typename PointTarget,
          typename PairRecords,
          typename Scalar>
inline bool
estimatePointToPlaneLLSIndexedRVV(const pcl::PointCloud<PointSource>& cloud_src,
                                  const pcl::PointCloud<PointTarget>& cloud_tgt,
                                  const PairRecords& pairs,
                                  const pcl::Indices* indices_tgt,
                                  Eigen::Matrix<Scalar, 4, 4>& transformation_matrix)
{
  if constexpr (std::is_same_v<Scalar, float>) {
    // Preserve the loss diagnostic provided by the iterator in debug mode.
    if (pairs.size() < kPointToPlaneLLSMinIndexedPairs ||
        pcl::console::isVerbosityLevelEnabled(pcl::console::L_DEBUG))
      return false;
    PointToPlaneLLSNormalEquation eq;
    if (!buildPointToPlaneLLSIndexedBlockRVV<IndexedTarget>(
            cloud_src, cloud_tgt, pairs, indices_tgt, eq) ||
        !eq.ata.allFinite() || !eq.atb.allFinite())
      return false;
    if (!trySolvePointToPlaneLLSNormalEquation(eq, transformation_matrix))
      retryPointToPlaneLLSIndexed<IndexedTarget>(
          cloud_src, cloud_tgt, pairs, indices_tgt, transformation_matrix);
    return true;
  }
  return false;
}

#endif // __RVV10__
} // namespace detail

template <typename PointSource, typename PointTarget, typename Scalar>
inline void
TransformationEstimationPointToPlaneLLS<PointSource, PointTarget, Scalar>::
    estimateRigidTransformation(const pcl::PointCloud<PointSource>& cloud_src,
                                const pcl::PointCloud<PointTarget>& cloud_tgt,
                                Matrix4& transformation_matrix) const
{
  const auto nr_points = cloud_src.size();
  if (cloud_tgt.size() != nr_points) {
    PCL_ERROR(
        "[pcl::TransformationEstimationPointToPlaneLLS::estimateRigidTransformation] "
        "Number or points in source (%zu) differs than target (%zu)!\n",
        static_cast<std::size_t>(nr_points),
        static_cast<std::size_t>(cloud_tgt.size()));
    return;
  }

#if defined(__RVV10__)
  // Only the iterator fallback computes and logs the loss in debug mode.
  if (detail::estimatePointToPlaneLLSFullCloudRVV<PointSource, PointTarget, Scalar>(
          cloud_src, cloud_tgt, transformation_matrix))
    return;
#endif

  ConstCloudIterator<PointSource> source_it(cloud_src);
  ConstCloudIterator<PointTarget> target_it(cloud_tgt);
  estimateRigidTransformation(source_it, target_it, transformation_matrix);
}

template <typename PointSource, typename PointTarget, typename Scalar>
void
TransformationEstimationPointToPlaneLLS<PointSource, PointTarget, Scalar>::
    estimateRigidTransformation(const pcl::PointCloud<PointSource>& cloud_src,
                                const pcl::Indices& indices_src,
                                const pcl::PointCloud<PointTarget>& cloud_tgt,
                                Matrix4& transformation_matrix) const
{
  const auto nr_points = indices_src.size();
  if (cloud_tgt.size() != nr_points) {
    PCL_ERROR(
        "[pcl::TransformationEstimationPointToPlaneLLS::estimateRigidTransformation] "
        "Number or points in source (%zu) differs than target (%zu)!\n",
        indices_src.size(),
        static_cast<std::size_t>(cloud_tgt.size()));
    return;
  }

#if defined(__RVV10__)
  if (detail::estimatePointToPlaneLLSIndexedRVV<false>(
          cloud_src, cloud_tgt, indices_src, nullptr, transformation_matrix))
    return;
#endif

  ConstCloudIterator<PointSource> source_it(cloud_src, indices_src);
  ConstCloudIterator<PointTarget> target_it(cloud_tgt);
  estimateRigidTransformation(source_it, target_it, transformation_matrix);
}

template <typename PointSource, typename PointTarget, typename Scalar>
inline void
TransformationEstimationPointToPlaneLLS<PointSource, PointTarget, Scalar>::
    estimateRigidTransformation(const pcl::PointCloud<PointSource>& cloud_src,
                                const pcl::Indices& indices_src,
                                const pcl::PointCloud<PointTarget>& cloud_tgt,
                                const pcl::Indices& indices_tgt,
                                Matrix4& transformation_matrix) const
{
  const auto nr_points = indices_src.size();
  if (indices_tgt.size() != nr_points) {
    PCL_ERROR(
        "[pcl::TransformationEstimationPointToPlaneLLS::estimateRigidTransformation] "
        "Number or points in source (%zu) differs than target (%zu)!\n",
        indices_src.size(),
        indices_tgt.size());
    return;
  }

#if defined(__RVV10__)
  if (detail::estimatePointToPlaneLLSIndexedRVV<true>(
          cloud_src, cloud_tgt, indices_src, &indices_tgt, transformation_matrix))
    return;
#endif

  ConstCloudIterator<PointSource> source_it(cloud_src, indices_src);
  ConstCloudIterator<PointTarget> target_it(cloud_tgt, indices_tgt);
  estimateRigidTransformation(source_it, target_it, transformation_matrix);
}

template <typename PointSource, typename PointTarget, typename Scalar>
inline void
TransformationEstimationPointToPlaneLLS<PointSource, PointTarget, Scalar>::
    estimateRigidTransformation(const pcl::PointCloud<PointSource>& cloud_src,
                                const pcl::PointCloud<PointTarget>& cloud_tgt,
                                const pcl::Correspondences& correspondences,
                                Matrix4& transformation_matrix) const
{
#if defined(__RVV10__)
  if (detail::estimatePointToPlaneLLSIndexedRVV<true>(
          cloud_src, cloud_tgt, correspondences, nullptr, transformation_matrix))
    return;
#endif

  ConstCloudIterator<PointSource> source_it(cloud_src, correspondences, true);
  ConstCloudIterator<PointTarget> target_it(cloud_tgt, correspondences, false);
  estimateRigidTransformation(source_it, target_it, transformation_matrix);
}

template <typename PointSource, typename PointTarget, typename Scalar>
inline void
TransformationEstimationPointToPlaneLLS<PointSource, PointTarget, Scalar>::
    constructTransformationMatrix(const double& alpha,
                                  const double& beta,
                                  const double& gamma,
                                  const double& tx,
                                  const double& ty,
                                  const double& tz,
                                  Matrix4& transformation_matrix) const
{
  // Construct the transformation matrix from rotation and translation
  transformation_matrix = Eigen::Matrix<Scalar, 4, 4>::Zero();
  transformation_matrix(0, 0) = static_cast<Scalar>(std::cos(gamma) * std::cos(beta));
  transformation_matrix(0, 1) = static_cast<Scalar>(
      -sin(gamma) * std::cos(alpha) + std::cos(gamma) * sin(beta) * sin(alpha));
  transformation_matrix(0, 2) = static_cast<Scalar>(
      sin(gamma) * sin(alpha) + std::cos(gamma) * sin(beta) * std::cos(alpha));
  transformation_matrix(1, 0) = static_cast<Scalar>(sin(gamma) * std::cos(beta));
  transformation_matrix(1, 1) = static_cast<Scalar>(
      std::cos(gamma) * std::cos(alpha) + sin(gamma) * sin(beta) * sin(alpha));
  transformation_matrix(1, 2) = static_cast<Scalar>(
      -std::cos(gamma) * sin(alpha) + sin(gamma) * sin(beta) * std::cos(alpha));
  transformation_matrix(2, 0) = static_cast<Scalar>(-sin(beta));
  transformation_matrix(2, 1) = static_cast<Scalar>(std::cos(beta) * sin(alpha));
  transformation_matrix(2, 2) = static_cast<Scalar>(std::cos(beta) * std::cos(alpha));

  transformation_matrix(0, 3) = static_cast<Scalar>(tx);
  transformation_matrix(1, 3) = static_cast<Scalar>(ty);
  transformation_matrix(2, 3) = static_cast<Scalar>(tz);
  transformation_matrix(3, 3) = static_cast<Scalar>(1);
}

template <typename PointSource, typename PointTarget, typename Scalar>
inline void
TransformationEstimationPointToPlaneLLS<PointSource, PointTarget, Scalar>::
    estimateRigidTransformation(ConstCloudIterator<PointSource>& source_it,
                                ConstCloudIterator<PointTarget>& target_it,
                                Matrix4& transformation_matrix) const
{
  using Vector6d = Eigen::Matrix<double, 6, 1>;
  detail::PointToPlaneLLSNormalEquation eq;
  while (source_it.isValid() && target_it.isValid()) {
    detail::accumulatePointToPlaneLLSPair(source_it, target_it, eq);
    ++target_it;
    ++source_it;
  }
  const Vector6d x = detail::solvePointToPlaneLLSOrdinary(eq);

  // Construct the transformation matrix from x
  constructTransformationMatrix(
      x(0), x(1), x(2), x(3), x(4), x(5), transformation_matrix);

  if (pcl::console::isVerbosityLevelEnabled(pcl::console::L_DEBUG)) {
    size_t N = 0;
    double loss = 0.0;
    source_it.reset();
    target_it.reset();
    while (source_it.isValid() && target_it.isValid()) {
      if (!std::isfinite(source_it->x) || !std::isfinite(source_it->y) ||
          !std::isfinite(source_it->z) || !std::isfinite(target_it->x) ||
          !std::isfinite(target_it->y) || !std::isfinite(target_it->z) ||
          !std::isfinite(target_it->normal_x) || !std::isfinite(target_it->normal_y) ||
          !std::isfinite(target_it->normal_z)) {
        ++target_it;
        ++source_it;
        continue;
      }
      const float& sx = source_it->x;
      const float& sy = source_it->y;
      const float& sz = source_it->z;
      const float& dx = target_it->x;
      const float& dy = target_it->y;
      const float& dz = target_it->z;
      const float& nx = target_it->normal[0];
      const float& ny = target_it->normal[1];
      const float& nz = target_it->normal[2];
      double a = nz * sy - ny * sz;
      double b = nx * sz - nz * sx;
      double c = ny * sx - nx * sy;
      double d = nx * dx + ny * dy + nz * dz - nx * sx - ny * sy - nz * sz;
      Vector6d Arow;
      Arow << a, b, c, nx, ny, nz;
      loss += pow(Arow.transpose() * x - d, 2);
      ++target_it;
      ++source_it;
      ++N;
    }
    loss /= N;
    PCL_DEBUG("[pcl::registration::TransformationEstimationPointToPlaneLLS::"
              "estimateRigidTransformation] Loss :%.10e\n",
              loss);
  }
}

} // namespace registration
} // namespace pcl

#endif /* PCL_REGISTRATION_TRANSFORMATION_ESTIMATION_POINT_TO_PLANE_LLS_HPP_ */
