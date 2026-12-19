/*
 * SPDX-License-Identifier: BSD-3-Clause
 *
 *  Point Cloud Library (PCL) - www.pointclouds.org
 *  Copyright (c) 2026-, Open Perception Inc.
 *
 *  All rights reserved
 */

#include <pcl/features/fpfh.h>
#include <pcl/test/gtest.h>
#include <pcl/point_types.h>

#include <array>
#include <vector>

namespace {

using Estimator =
    pcl::FPFHEstimation<pcl::PointNormal, pcl::PointNormal, pcl::FPFHSignature33>;

void
fillHistogram(Eigen::MatrixXf& histogram, int seed)
{
  for (Eigen::Index row = 0; row < histogram.rows(); ++row) {
    for (Eigen::Index bin = 0; bin < histogram.cols(); ++bin) {
      histogram(row, bin) =
          0.125f * static_cast<float>(1 + ((row + seed) * (bin + seed + 1)) % 31);
    }
  }
}

Eigen::VectorXf
weightScalar(const std::array<Eigen::MatrixXf, 3>& histograms,
             const pcl::Indices& indices,
             const std::vector<float>& distances)
{
  const std::array<Eigen::Index, 3> offsets = {
      0, histograms[0].cols(), histograms[0].cols() + histograms[1].cols()};
  Eigen::VectorXf result(offsets[2] + histograms[2].cols());
  result.setZero();
  std::array<double, 3> sums{};

  for (std::size_t neighbor = 0; neighbor < indices.size(); ++neighbor) {
    if (distances[neighbor] == 0.0f)
      continue;

    const float weight = 1.0f / distances[neighbor];
    for (std::size_t segment = 0; segment < histograms.size(); ++segment) {
      for (Eigen::Index bin = 0; bin < histograms[segment].cols(); ++bin) {
        const float value = histograms[segment](indices[neighbor], bin) * weight;
        sums[segment] += value;
        result[offsets[segment] + bin] += value;
      }
    }
  }

  for (std::size_t segment = 0; segment < histograms.size(); ++segment) {
    const double scale = sums[segment] == 0.0 ? 0.0 : 100.0 / sums[segment];
    for (Eigen::Index bin = 0; bin < histograms[segment].cols(); ++bin)
      result[offsets[segment] + bin] =
          static_cast<float>(result[offsets[segment] + bin] * scale);
  }
  return result;
}

void
expectVectorNear(const Eigen::VectorXf& actual,
                 const Eigen::VectorXf& expected,
                 float tolerance)
{
  ASSERT_EQ(actual.size(), expected.size());
  for (Eigen::Index bin = 0; bin < actual.size(); ++bin) {
    EXPECT_NEAR(actual[bin], expected[bin], tolerance) << "bin=" << bin;
    if (expected[bin] == 0.0f)
      EXPECT_EQ(actual[bin], 0.0f) << "bin=" << bin;
  }
}

std::array<Eigen::MatrixXf, 3>
makeHistograms(const std::array<int, 3>& bins, int rows)
{
  std::array<Eigen::MatrixXf, 3> histograms;
  for (std::size_t segment = 0; segment < histograms.size(); ++segment) {
    histograms[segment].resize(rows, bins[segment]);
    fillHistogram(histograms[segment], static_cast<int>(segment) + 2);
  }
  return histograms;
}

void
expectWeighting(const std::array<Eigen::MatrixXf, 3>& histograms,
                const pcl::Indices& indices,
                const std::vector<float>& distances)
{
  const Eigen::VectorXf expected = weightScalar(histograms, indices, distances);
  Estimator estimator;
  Eigen::VectorXf actual = Eigen::VectorXf::Constant(2, -7.0f);
  estimator.weightPointSPFHSignature(
      histograms[0], histograms[1], histograms[2], indices, distances, actual);
  expectVectorNear(actual, expected, 1e-5f);

  // A nonzero output of the correct size must also be overwritten.
  actual.setConstant(expected.size(), -7.0f);
  estimator.weightPointSPFHSignature(
      histograms[0], histograms[1], histograms[2], indices, distances, actual);
  expectVectorNear(actual, expected, 1e-5f);
}

TEST(FPFHWeighting, HandlesRemappedRowsAndZeroDistance)
{
  std::array<Eigen::MatrixXf, 3> histograms = {
      Eigen::MatrixXf(17, 11), Eigen::MatrixXf(17, 11), Eigen::MatrixXf(17, 11)};
  fillHistogram(histograms[0], 1);
  fillHistogram(histograms[1], 3);
  fillHistogram(histograms[2], 7);

  const pcl::Indices indices = {0, 12, 4, 15, 2, 9, 6};
  const std::vector<float> distances = {0.0f, 0.39f, 0.48f, 0.57f, 0.66f, 0.75f, 0.84f};
  const Eigen::VectorXf expected = weightScalar(histograms, indices, distances);

  Eigen::VectorXf actual;
  Estimator estimator;
  estimator.weightPointSPFHSignature(
      histograms[0], histograms[1], histograms[2], indices, distances, actual);

  expectVectorNear(actual, expected, 2e-4f);
}

TEST(FPFHWeighting, SupportsNonDefaultBinCounts)
{
  std::array<Eigen::MatrixXf, 3> histograms = {
      Eigen::MatrixXf(8, 7), Eigen::MatrixXf(8, 5), Eigen::MatrixXf(8, 9)};
  fillHistogram(histograms[0], 2);
  fillHistogram(histograms[1], 5);
  fillHistogram(histograms[2], 8);

  const pcl::Indices indices = {7, 1, 5, 2};
  const std::vector<float> distances = {0.25f, 0.5f, 0.75f, 1.0f};
  const Eigen::VectorXf expected = weightScalar(histograms, indices, distances);

  Eigen::VectorXf actual;
  Estimator estimator;
  estimator.weightPointSPFHSignature(
      histograms[0], histograms[1], histograms[2], indices, distances, actual);

  expectVectorNear(actual, expected, 1e-5f);
}

TEST(FPFHWeighting, VariableBinsTotal33)
{
  // The total size is 33, but the second and third segments start at 10 and 21.
  const auto histograms = makeHistograms({10, 11, 12}, 13);
  expectWeighting(histograms, {9, 1, 9, 4, 12}, {0.39f, 0.0f, 0.75f, 0.48f, 0.57f});
}

TEST(FPFHWeighting, VariableBinsCrossVectorTail)
{
  auto histograms = makeHistograms({17, 33, 19}, 19);
  histograms[1].setZero();
  // The only nonzero row of the middle segment is skipped, so that segment is zero.
  histograms[1].row(2).setConstant(50.0f);
  expectWeighting(histograms, {17, 2, 4, 17, 15, 1},
                  {0.31f, -0.0f, 0.53f, 0.91f, 0.5f, 0.37f});
}

TEST(FPFHWeighting, VariableBinsSingleAndEmpty)
{
  const auto histograms = makeHistograms({1, 1, 1}, 5);
  expectWeighting(histograms, {3, 0, 3, 1}, {0.25f, 0.0f, 0.5f, 1.0f});
  expectWeighting(histograms, {}, {});
  expectWeighting(histograms, {4, 2}, {0.0f, -0.0f});

  const auto narrow = makeHistograms({1, 1, 2}, 5);
  expectWeighting(narrow, {3, 0, 3, 1}, {0.25f, 0.0f, 0.5f, 1.0f});

  const auto mixed = makeHistograms({1, 5, 9}, 6);
  expectWeighting(mixed, {5, 1, 4, 5}, {0.31f, 0.0f, 0.7f, 0.53f});
  expectWeighting(mixed, {}, {});
  expectWeighting(mixed, {5, 1}, {0.0f, -0.0f});
}

TEST(FPFHWeighting, VariableBinsContributionRounding)
{
  // Summing the rounded output bins instead of the contributions changes the scale.
  auto histograms = makeHistograms({1, 7, 19}, 9);
  histograms[1].setZero();
  histograms[1].col(6).setConstant(100.0f);
  histograms[2].col(18).setConstant(100.0f);

  pcl::Indices indices(1024);
  std::vector<float> distances(indices.size());
  for (std::size_t i = 0; i < indices.size(); ++i) {
    indices[i] = static_cast<pcl::index_t>((i * 7) % 9);
    distances[i] = i % 31 == 0 ? 0.0f : 0.031f + 0.027f * static_cast<float>(i % 17);
  }
  expectWeighting(histograms, indices, distances);
}

} // namespace

int
main(int argc, char** argv)
{
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
