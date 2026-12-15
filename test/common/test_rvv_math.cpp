/*
 * SPDX-License-Identifier: BSD-3-Clause
 *
 *  Point Cloud Library (PCL) - www.pointclouds.org
 *  Copyright (c) 2026-, Open Perception Inc.
 *  All rights reserved
 */

#include <pcl/common/impl/rvv_math.hpp>

#if defined(__RVV10__)

#include <pcl/common/common.h>
#include <pcl/test/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

namespace {

// Regression tolerance against acos on a fixed float input, in radians.
constexpr double kAcosTolerance = 1.3e-6;

TEST(RVVMath, AcosMatchesReferenceAtEndpointsAndAcrossVectorLengths)
{
  std::vector<float> input = {
      -0.0f, 0.0f, std::nextafter(0.0f, 1.0f),
      std::nextafter(0.999f, 0.0f), 0.999f, std::nextafter(0.999f, 1.0f),
      std::nextafter(1.0f, 0.0f), 1.0f,
  };
  for (int i = 1; i < 256; ++i)
    input.push_back(i / 256.0f);

  std::vector<float> output(input.size() + 1, -1.0f);
  for (std::size_t i = 0; i < input.size();) {
    const auto vl = __riscv_vsetvl_e32m2(input.size() - i);
    const auto x = __riscv_vle32_v_f32m2(input.data() + i, vl);
    __riscv_vse32_v_f32m2(output.data() + i, pcl::acos_RVV_f32m2(x, vl), vl);
    i += vl;
  }

  for (std::size_t i = 0; i < input.size(); ++i) {
    EXPECT_NEAR(output[i], std::acos(static_cast<double>(input[i])), kAcosTolerance)
        << "x = " << input[i];
    if (input[i] == 1.0f) {
      EXPECT_EQ(output[i], 0.0f);
      EXPECT_FALSE(std::signbit(output[i]));
    }
  }
  EXPECT_EQ(output.back(), -1.0f);
}

TEST(RVVMath, AcuteAngleMatchesClampedDotForUnitVectors)
{
  // Parallel, antiparallel, orthogonal, oblique, and identical diagonal directions.
  constexpr float diagonal = 0x1.279a74p-1f; // Nearest float to 1/sqrt(3).
  const std::array ax{1.0f, 1.0f, 1.0f, 0.0f, diagonal};
  const std::array ay{0.0f, 0.0f, 0.0f, 0.6f, diagonal};
  const std::array az{0.0f, 0.0f, 0.0f, 0.8f, diagonal};
  const std::array bx{1.0f, -1.0f, 0.0f, 0.8f, diagonal};
  const std::array by{0.0f, 0.0f, 1.0f, 0.0f, diagonal};
  const std::array bz{0.0f, 0.0f, 0.0f, 0.6f, diagonal};
  std::array<float, ax.size()> output{};
  for (std::size_t i = 0; i < ax.size();) {
    const auto vl = __riscv_vsetvl_e32m2(ax.size() - i);
    const auto load = [i, vl](const auto& column) {
      return __riscv_vle32_v_f32m2(column.data() + i, vl);
    };
    const auto angle = pcl::getAcuteAngle3DRVV_f32m2(
        load(ax), load(ay), load(az), load(bx), load(by), load(bz), vl);
    __riscv_vse32_v_f32m2(output.data() + i, angle, vl);
    i += vl;
  }

  const double pi = std::acos(-1.0);
  for (std::size_t i = 0; i < ax.size(); ++i) {
    SCOPED_TRACE(i);
    const float dot = std::fma(az[i], bz[i], std::fma(ay[i], by[i], ax[i] * bx[i]));
    const double clamped_dot = std::min(1.0f, std::abs(dot));
    EXPECT_NEAR(output[i], std::acos(clamped_dot), kAcosTolerance);

    const Eigen::Vector4f a(ax[i], ay[i], az[i], 0.0f);
    const Eigen::Vector4f b(bx[i], by[i], bz[i], 0.0f);
    const double angle = pcl::getAngle3D(a, b);
    // Rounding the diagonal dot product just below one adds about 3.45e-4 rad.
    const double tolerance = i == ax.size() - 1 ? 4e-4 : kAcosTolerance;
    EXPECT_NEAR(output[i], std::min(angle, pi - angle), tolerance);
  }
}

TEST(RVVMath, AcuteAnglePreservesNonFiniteDots)
{
  const float inf = std::numeric_limits<float>::infinity();
  const std::array x{1.0f, inf, -inf, std::numeric_limits<float>::quiet_NaN(), -1.0f};
  std::array<float, x.size()> paired{}, shared{};
  for (std::size_t i = 0; i < x.size();) {
    const auto vl = __riscv_vsetvl_e32m2(x.size() - i);
    const auto vx = __riscv_vle32_v_f32m2(x.data() + i, vl);
    const auto zero = __riscv_vfmv_v_f_f32m2(0.0f, vl);
    const auto one = __riscv_vfmv_v_f_f32m2(1.0f, vl);
    const auto a = pcl::getAcuteAngle3DRVV_f32m2(vx, zero, zero, one, zero, zero, vl);
    const auto b = pcl::getAcuteAngle3DRVV_f32m2(vx, zero, zero, 1.0f, 0.0f, 0.0f, vl);
    __riscv_vse32_v_f32m2(paired.data() + i, a, vl);
    __riscv_vse32_v_f32m2(shared.data() + i, b, vl);
    i += vl;
  }

  for (std::size_t i = 0; i < x.size(); ++i) {
    SCOPED_TRACE(i);
    if (std::isfinite(x[i])) {
      EXPECT_EQ(0.0f, paired[i]);
      EXPECT_EQ(0.0f, shared[i]);
    }
    else {
      EXPECT_TRUE(std::isnan(paired[i]));
      EXPECT_TRUE(std::isnan(shared[i]));
    }
  }
}

} // namespace

#endif // __RVV10__
