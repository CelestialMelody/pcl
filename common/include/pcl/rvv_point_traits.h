/*
 * SPDX-License-Identifier: BSD-3-Clause
 *
 *  Point Cloud Library (PCL) - www.pointclouds.org
 *  Copyright (c) 2026-, Open Perception Inc.
 *
 *  All rights reserved
 */

#pragma once

#include <pcl/field_traits.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

#ifdef __RVV10__
#include <riscv_vector.h>
#endif

namespace pcl::rvv {
namespace detail {

template <std::size_t N>
constexpr bool
consecutive(const std::array<std::size_t, N>& offsets)
{
  for (std::size_t i = 1; i < N; ++i)
    if (offsets[i] < offsets[i - 1] || offsets[i] - offsets[i - 1] != sizeof(float))
      return false;
  return true;
}

// No offsets are exposed when a field is missing.
struct MissingFields {
  static constexpr bool allF32 = false;
  static constexpr bool alignedF32 = false;
  static constexpr bool consecutiveF32 = false;
};

template <typename PointT, bool FloatFields, std::size_t... Offsets>
struct Layout {
  static constexpr std::array<std::size_t, sizeof...(Offsets)> offsets{Offsets...};
  static constexpr bool allF32 = FloatFields;
  static constexpr bool alignedF32 =
      allF32 && alignof(PointT) >= alignof(float) && sizeof(PointT) % alignof(float) == 0 &&
      ((Offsets % alignof(float) == 0) && ...);
  static constexpr bool consecutiveF32 = allF32 && consecutive(offsets);
};

template <typename PointT, typename Tag>
using Components = typename traits::datatype<PointT, Tag>::decomposed;

template <typename PointT, typename... Tags>
using RegisteredLayout =
    Layout<PointT,
           ((std::is_same_v<typename Components<PointT, Tags>::type, float> &&
             Components<PointT, Tags>::value == 1) && ...),
           traits::offset<PointT, Tags>::value...>;

template <typename PointT, bool Present, typename... Tags>
struct Registered : MissingFields {
  static constexpr bool podAlignedF32 = false;
};

template <typename PointT, typename... Tags>
struct Registered<PointT, true, Tags...>
: RegisteredLayout<PointT, Tags...> {
  using Pod = typename traits::POD<PointT>::type;
  // Strided access can use the registered POD representation of a wrapper.
  static constexpr bool podAlignedF32 =
      RegisteredLayout<PointT, Tags...>::alignedF32 && std::is_standard_layout_v<Pod> &&
      sizeof(PointT) == sizeof(Pod);
  static constexpr bool alignedF32 = podAlignedF32 && std::is_standard_layout_v<PointT>;
};

} // namespace detail

/** \brief Registered fields in tag order, with byte offsets relative to each record.
 *
 * allF32 checks field types only. alignedF32 also checks the record, POD, stride
 * and offsets. consecutiveF32 checks spacing independently of alignment.
 * Use only with registered point types. A missing tag disables all three checks.
 */
template <typename PointT, typename... Tags>
struct Fields
: detail::Registered<PointT, (traits::has_field<PointT, Tags>::value && ...), Tags...> {
  static_assert(sizeof...(Tags) != 0, "At least one field is required.");
};

template <typename PointT>
using XYZFields = Fields<PointT, fields::x, fields::y, fields::z>;

template <typename PointT>
using NormalFields = Fields<PointT, fields::normal_x, fields::normal_y, fields::normal_z>;

/** \brief Direct x/y/z members. Never query the field registry on this path. */
template <typename PointT, typename = void>
struct XYZMembers : detail::MissingFields {};

template <typename PointT>
struct XYZMembers<PointT,
                  std::enable_if_t<std::is_standard_layout_v<PointT> &&
                                   std::is_member_object_pointer_v<decltype(&PointT::x)> &&
                                   std::is_member_object_pointer_v<decltype(&PointT::y)> &&
                                   std::is_member_object_pointer_v<decltype(&PointT::z)>>>
: detail::Layout<PointT,
                 std::is_same_v<std::remove_cv_t<decltype(PointT::x)>, float> &&
                     std::is_same_v<std::remove_cv_t<decltype(PointT::y)>, float> &&
                     std::is_same_v<std::remove_cv_t<decltype(PointT::z)>, float>,
                 offsetof(PointT, x),
                 offsetof(PointT, y),
                 offsetof(PointT, z)> {};

/** \brief Conservative byte range for valid indices into the original cloud.
 * The caller guarantees index validity. Do not pass the length of the index list.
 */
template <typename PointT>
constexpr bool
offsetsFitU32(std::size_t cloud_size)
{
  return cloud_size <= std::numeric_limits<std::uint32_t>::max() / sizeof(PointT);
}

#ifdef __RVV10__
/** \brief Convert valid point indices to record offsets after offsetsFitU32 succeeds. */
template <typename PointT>
inline vuint32m2_t
byte_offsets_u32m2(vuint32m2_t ids, std::size_t vl)
{
  static_assert(std::is_standard_layout_v<PointT>, "Expected standard-layout records.");
  return __riscv_vmul_vx_u32m2(ids, sizeof(PointT), vl);
}
#endif

} // namespace pcl::rvv
