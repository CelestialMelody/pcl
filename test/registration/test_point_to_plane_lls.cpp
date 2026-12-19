/*
 * SPDX-License-Identifier: BSD-3-Clause
 *
 *  Point Cloud Library (PCL) - www.pointclouds.org
 *  Copyright (c) 2026-, Open Perception Inc.
 *
 *  All rights reserved
 */

#include <pcl/registration/transformation_estimation_point_to_plane_lls.h>
#include <pcl/test/gtest.h>
#include <pcl/point_types.h>

#include <Eigen/Geometry>

#include <array>
#include <limits>

namespace {

using Cloud = pcl::PointCloud<pcl::PointNormal>;
using Estimator =
    pcl::registration::TransformationEstimationPointToPlaneLLS<pcl::PointNormal,
                                                               pcl::PointNormal>;
using Vector = Eigen::Vector3f;

struct IndexedPairs {
  Cloud source{6, 1};
  Cloud target{8, 1};
  Cloud ordered_target;
  pcl::Indices queries, matches;
  pcl::Correspondences correspondences;

  // The source and target use different storage orders. Each pair supplies
  // one of six independent constraints on the three angles and translations.
  explicit IndexedPairs(const Vector& translation, float y_offset = 0.f)
  {
    const std::array<Vector, 6> positions{Vector(0, y_offset + 1, 0),
                                          Vector(0, y_offset - 1, 0),
                                          Vector::UnitZ(),
                                          -Vector::UnitZ(),
                                          Vector::UnitX(),
                                          -Vector::UnitX()};
    const std::array<Vector, 3> normals{
        Vector::UnitZ(), Vector::UnitX(), Vector::UnitY()};
    for (int i = 0; i < 6; ++i) {
      source[5 - i].getVector3fMap() = positions[i];
      auto& point = target[(i + 2) % 6];
      point.getVector3fMap() = positions[i] + translation;
      point.getNormalVector3fMap() = normals[i / 2];
    }
  }

  void
  append(pcl::index_t query, pcl::index_t match)
  {
    queries.push_back(query);
    matches.push_back(match);
    ordered_target.push_back(target[match]);
    // A correspondence's distance must not weight the constraint.
    correspondences.emplace_back(query, match, static_cast<float>(match));
  }

  void
  appendConstraints()
  {
    for (int repeat = 0; repeat < 11; ++repeat)
      for (int i = 0; i < 6; ++i)
        append(5 - i, (i + 2) % 6);
  }

  void
  expectTransform(const Eigen::Matrix4f& expected) const
  {
    const Estimator estimator;
    Eigen::Matrix4f from_pairs, from_queries, from_indices;
    estimator.estimateRigidTransformation(source, target, correspondences, from_pairs);
    estimator.estimateRigidTransformation(
        source, queries, ordered_target, from_queries);
    estimator.estimateRigidTransformation(
        source, queries, target, matches, from_indices);
    for (const auto* result : {&from_pairs, &from_queries, &from_indices}) {
      ASSERT_TRUE(result->allFinite());
      EXPECT_LE((*result - expected).cwiseAbs().maxCoeff(), 1e-6f) << *result;
    }
  }
};

} // namespace

TEST(PCL, TransformationEstimationPointToPlaneLLSIndexed)
{
  IndexedPairs pairs(0.25f * Vector::UnitZ());
  pairs.appendConstraints();
  pairs.target[6] = pairs.target[2];
  pairs.target[6].normal_z = std::numeric_limits<float>::quiet_NaN();
  pairs.append(5, 6);
  pairs.target[7] = pairs.target[2];
  pairs.target[7].z += 0.1875f;
  pairs.append(5, 7);

  // The extra +Y constraint raises the mean of tz + rx by 0.1875/12.
  // The -Y constraints still give tz - rx = 0.25.
  Eigen::Matrix4f expected = Eigen::Matrix4f::Identity();
  expected.topLeftCorner<3, 3>() =
      Eigen::AngleAxisf(1.f / 128, Vector::UnitX()).toRotationMatrix();
  expected(2, 3) = 0.25f + 1.f / 128;
  pairs.expectTransform(expected);
}

TEST(PointToPlaneLLSIndexed, NearlyDependentConstraints)
{
  // Only the first and last pairs distinguish rotation about X from translation
  // along Z. Losing either end of the input makes the system singular.
  constexpr float center = 2048.f;
  constexpr float angle = 1.f / 8192;
  IndexedPairs pairs(Vector::Zero(), center);
  pairs.target[2].z = angle;
  pairs.target[3].z = -angle;
  pairs.append(5, 2);
  for (int repeat = 0; repeat < 16; ++repeat)
    for (int i = 2; i < 6; ++i)
      pairs.append(5 - i, (i + 2) % 6);
  pairs.target[6] = pairs.target[3];
  pairs.target[6].x = std::numeric_limits<float>::infinity();
  pairs.append(4, 6);
  pairs.append(4, 3);

  // (center +/- 1) * angle + tz = +/- angle.
  Eigen::Matrix4f expected = Eigen::Matrix4f::Identity();
  expected.topLeftCorner<3, 3>() =
      Eigen::AngleAxisf(angle, Vector::UnitX()).toRotationMatrix();
  expected(2, 3) = -center * angle;
  pairs.expectTransform(expected);
}

TEST(PointToPlaneLLSIndexed, TangentialDisplacement)
{
  IndexedPairs pairs(-Vector::UnitX());
  pairs.appendConstraints();
  // The translated +X point is at the origin. A displacement tangent to
  // the plane must preserve its projection even at large coordinates.
  pairs.target[6].getVector3fMap() = Vector(0x1p25f, -0x1p25f, 0);
  pairs.target[6].getNormalVector3fMap() = Vector(1, 1, 0).normalized();
  pairs.append(1, 6);
  pairs.append(1, 6);
  Eigen::Matrix4f expected = Eigen::Matrix4f::Identity();
  expected(0, 3) = -1.f;
  pairs.expectTransform(expected);
}

TEST(PointToPlaneLLSIndexed, SizeMismatch)
{
  IndexedPairs pairs(Vector::Zero());
  pairs.appendConstraints();
  pairs.queries.pop_back();
  const Estimator estimator;
  const Eigen::Matrix4f sentinel = Eigen::Matrix4f::Constant(-7);
  Eigen::Matrix4f result = sentinel;
  estimator.estimateRigidTransformation(
      pairs.source, pairs.queries, pairs.ordered_target, result);
  EXPECT_EQ(result, sentinel);
  result = sentinel;
  estimator.estimateRigidTransformation(
      pairs.source, pairs.queries, pairs.target, pairs.matches, result);
  EXPECT_EQ(result, sentinel);
}
