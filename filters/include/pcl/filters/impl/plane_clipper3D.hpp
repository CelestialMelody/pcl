/*
 * Software License Agreement (BSD License)
 *
 *  Copyright (c) 2009, Willow Garage, Inc.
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
 */

#ifndef PCL_FILTERS_IMPL_PLANE_CLIPPER3D_HPP
#define PCL_FILTERS_IMPL_PLANE_CLIPPER3D_HPP

#include <pcl/filters/plane_clipper3D.h>

#include <cstddef>

#if defined(__RVV10__) && defined(__cpp_rtti)
#include <pcl/rvv_point_load.h>
#include <pcl/rvv_point_traits.h>

#include <cstdint>
#include <limits>
#include <type_traits>
#include <typeinfo>
#include <riscv_vector.h>

namespace pcl::detail
{
inline constexpr std::size_t kPlaneClipper3DMinPoints = 64;
inline constexpr std::size_t kPlaneClipper3DMinSubsetPoints = 64;

template<typename PointT> constexpr bool
planeClipper3DHasAlignedXYZ ()
{
  if constexpr (pcl::rvv::kRVVXYZPointCompatible<PointT>)
  {
    // Float loads require an aligned base address, point stride and field offsets.
    if constexpr (std::is_member_object_pointer_v<decltype (&PointT::x)> &&
                  std::is_member_object_pointer_v<decltype (&PointT::y)> &&
                  std::is_member_object_pointer_v<decltype (&PointT::z)>)
    {
      constexpr std::size_t alignment = alignof (float);
      return alignof (PointT) >= alignment && sizeof (PointT) % alignment == 0 &&
             offsetof (PointT, x) % alignment == 0 &&
             offsetof (PointT, y) % alignment == 0 &&
             offsetof (PointT, z) % alignment == 0;
    }
  }
  return false;
}

template<typename PointT, typename IndexT> bool
clipPointCloud3DRVV (const pcl::PointCloud<PointT>& cloud_in,
                     std::vector<IndexT>& clipped,
                     const Eigen::Vector4f& plane_params)
{
  const std::size_t n = cloud_in.size ();
  if (n < pcl::detail::kPlaneClipper3DMinPoints ||
      n > static_cast<std::size_t> (std::numeric_limits<int>::max ()))
    return false;

  const std::size_t old_size = clipped.size ();
  clipped.resize (old_size + n);

  const auto* base = reinterpret_cast<const std::uint8_t*> (cloud_in.data ());
  auto* out = clipped.data () + old_size;
  std::size_t kept = 0;
  std::size_t i = 0;

  const float a = plane_params[0];
  const float b = plane_params[1];
  const float c = plane_params[2];
  const float neg_d = -plane_params[3];

  while (i < n)
  {
    const std::size_t vl = __riscv_vsetvl_e32m2 (n - i);
    const auto* chunk = base + i * sizeof (PointT);
    vfloat32m2_t vx;
    vfloat32m2_t vy;
    vfloat32m2_t vz;
    pcl::rvv_load::strided_load3_f32m2<sizeof (PointT),
                                       offsetof (PointT, x),
                                       offsetof (PointT, y),
                                       offsetof (PointT, z)> (chunk, vl, vx, vy, vz);

    // Start with b*y and fuse a*x and c*z in the target Release scalar order.
    vfloat32m2_t distance = __riscv_vfmul_vf_f32m2 (vy, b, vl);
    distance = __riscv_vfmacc_vf_f32m2 (distance, a, vx, vl);
    distance = __riscv_vfmacc_vf_f32m2 (distance, c, vz, vl);
    const vbool16_t keep = __riscv_vmfge_vf_f32m2_b16 (distance, neg_d, vl);

    // Append the selected indices in input order across batches.
    const vuint32m2_t local = __riscv_vid_v_u32m2 (vl);
    const vuint32m2_t source = __riscv_vadd_vx_u32m2 (local, static_cast<std::uint32_t> (i), vl);
    const vint32m2_t source_i32 = __riscv_vreinterpret_v_u32m2_i32m2 (source);
    const vint32m2_t compact = __riscv_vcompress_vm_i32m2 (source_i32, keep, vl);
    const std::size_t count = __riscv_vcpop_m_b16 (keep, vl);
    __riscv_vse32_v_i32m2 (out + kept, compact, count);

    kept += count;
    i += vl;
  }

  clipped.resize (old_size + kept);
  return true;
}

template<typename PointT, typename IndexT> bool
clipPointCloud3DSubsetRVV (const pcl::PointCloud<PointT>& cloud_in,
                           std::vector<IndexT>& clipped,
                           const std::vector<IndexT>& indices,
                           const Eigen::Vector4f& plane_params)
{
  // Keep aliased input and output in the ordinary implementation.
  // Valid indices refer to existing points, as in the scalar loop, so bound
  // every record byte offset before forming it in a u32 vector.
  if (&clipped == &indices ||
      cloud_in.size () > pcl::rvv::rvvMaxU32ByteOffsetElements<PointT> ())
    return false;

  const std::size_t n = indices.size ();
  const std::size_t old_size = clipped.size ();
  if (n > clipped.max_size () - old_size)
    return false;
  clipped.resize (old_size + n);

  const auto* base = reinterpret_cast<const std::uint8_t*> (cloud_in.data ());
  const auto* source_indices = indices.data ();
  auto* out = clipped.data () + old_size;
  std::size_t kept = 0;
  std::size_t i = 0;

  const float a = plane_params[0];
  const float b = plane_params[1];
  const float c = plane_params[2];
  const float neg_d = -plane_params[3];

  while (i < n)
  {
    const std::size_t vl = __riscv_vsetvl_e32m2 (n - i);
    const vint32m2_t source = __riscv_vle32_v_i32m2 (source_indices + i, vl);
    const vuint32m2_t offsets = pcl::rvv_load::byte_offsets_u32m2<PointT> (
        __riscv_vreinterpret_v_i32m2_u32m2 (source), vl);
    vfloat32m2_t vx;
    vfloat32m2_t vy;
    vfloat32m2_t vz;
    pcl::rvv_load::indexed_load3_f32m2<PointT,
                                       offsetof (PointT, x),
                                       offsetof (PointT, y),
                                       offsetof (PointT, z)> (base, offsets, vl, vx, vy, vz);

    // Match the whole-cloud predicate and the target Release scalar order.
    vfloat32m2_t distance = __riscv_vfmul_vf_f32m2 (vy, b, vl);
    distance = __riscv_vfmacc_vf_f32m2 (distance, a, vx, vl);
    distance = __riscv_vfmacc_vf_f32m2 (distance, c, vz, vl);
    const vbool16_t keep = __riscv_vmfge_vf_f32m2_b16 (distance, neg_d, vl);

    // Compress the original point indices, preserving order and duplicates.
    const vint32m2_t compact = __riscv_vcompress_vm_i32m2 (source, keep, vl);
    const std::size_t count = __riscv_vcpop_m_b16 (keep, vl);
    __riscv_vse32_v_i32m2 (out + kept, compact, count);

    kept += count;
    i += vl;
  }

  clipped.resize (old_size + kept);
  return true;
}
} // namespace pcl::detail
#endif

template<typename PointT>
pcl::PlaneClipper3D<PointT>::PlaneClipper3D (const Eigen::Vector4f& plane_params)
: plane_params_ (plane_params)
{
}

template<typename PointT> void
pcl::PlaneClipper3D<PointT>::setPlaneParameters (const Eigen::Vector4f& plane_params)
{
  plane_params_ = plane_params;
}

template<typename PointT> const Eigen::Vector4f&
pcl::PlaneClipper3D<PointT>::getPlaneParameters () const
{
  return plane_params_;
}

template<typename PointT> pcl::Clipper3D<PointT>*
pcl::PlaneClipper3D<PointT>::clone () const
{
  return new PlaneClipper3D<PointT> (plane_params_);
}

template<typename PointT> float
pcl::PlaneClipper3D<PointT>::getDistance (const PointT& point) const
{
  return (plane_params_[0] * point.x + plane_params_[1] * point.y + plane_params_[2] * point.z + plane_params_[3]);
}

template<typename PointT> bool
pcl::PlaneClipper3D<PointT>::clipPoint3D (const PointT& point) const
{
  return ((plane_params_[0] * point.x + plane_params_[1] * point.y + plane_params_[2] * point.z ) >= -plane_params_[3]);
}

/**
 * @attention untested code
 */
template<typename PointT> bool
pcl::PlaneClipper3D<PointT>::clipLineSegment3D (PointT& point1, PointT& point2) const
{
  float dist1 = getDistance (point1);
  float dist2 = getDistance (point2);

  if (dist1 * dist2 > 0) // both on same side of the plane -> nothing to clip
    return (dist1 > 0); // true if both are on positive side, thus visible

  float lambda = dist2 / (dist2 - dist1);

  // get the plane intersecion
  PointT intersection;
  intersection.x = (point1.x - point2.x) * lambda + point2.x;
  intersection.y = (point1.y - point2.y) * lambda + point2.y;
  intersection.z = (point1.z - point2.z) * lambda + point2.z;

  // point1 is visible, point2 not => point2 needs to be replaced by intersection
  if (dist1 >= 0)
    point2 = intersection;
  else
    point1 = intersection;

  return false;
}

/**
 * @attention untested code
 */
template<typename PointT> void
pcl::PlaneClipper3D<PointT>::clipPlanarPolygon3D (const std::vector<PointT, Eigen::aligned_allocator<PointT> >& polygon, std::vector<PointT, Eigen::aligned_allocator<PointT> >& clipped_polygon) const
{
  clipped_polygon.clear ();
  clipped_polygon.reserve (polygon.size ());

  // test for degenerated polygons
  if (polygon.size () < 3)
  {
    if (polygon.size () == 1)
    {
      // point outside clipping area ?
      if (clipPoint3D (polygon [0]))
        clipped_polygon.push_back (polygon [0]);
    }
    else if (polygon.size () == 2)
    {
      clipped_polygon.push_back (polygon [0]);
      clipped_polygon.push_back (polygon [1]);
      if (!clipLineSegment3D (clipped_polygon [0], clipped_polygon [1]))
        clipped_polygon.clear ();
    }
    return;
  }

  float previous_distance = getDistance (polygon [0]);

  if (previous_distance > 0)
    clipped_polygon.push_back (polygon [0]);

  typename std::vector<PointT, Eigen::aligned_allocator<PointT> >::const_iterator prev_it = polygon.begin ();

  for (typename std::vector<PointT, Eigen::aligned_allocator<PointT> >::const_iterator pIt = prev_it + 1; pIt != polygon.end (); prev_it = pIt++)
  {
    // if we intersect plane
    float distance = getDistance (*pIt);
    if (distance * previous_distance < 0)
    {
      float lambda = distance / (distance - previous_distance);

      PointT intersection;
      intersection.x = (prev_it->x - pIt->x) * lambda + pIt->x;
      intersection.y = (prev_it->y - pIt->y) * lambda + pIt->y;
      intersection.z = (prev_it->z - pIt->z) * lambda + pIt->z;

      clipped_polygon.push_back (intersection);
    }
    if (distance > 0)
      clipped_polygon.push_back (*pIt);

    previous_distance = distance;
  }
}

/**
 * @attention untested code
 */
template<typename PointT> void
pcl::PlaneClipper3D<PointT>::clipPlanarPolygon3D (std::vector<PointT, Eigen::aligned_allocator<PointT> > &polygon) const
{
  std::vector<PointT, Eigen::aligned_allocator<PointT> > clipped;
  clipPlanarPolygon3D (polygon, clipped);
  polygon = clipped;
}

template<typename PointT> void
pcl::PlaneClipper3D<PointT>::clipPointCloud3D (const pcl::PointCloud<PointT>& cloud_in, Indices& clipped, const Indices& indices) const
{
#if defined(__RVV10__) && defined(__cpp_rtti)
  // The vector stores write signed 32-bit indices.
  if constexpr (pcl::detail::planeClipper3DHasAlignedXYZ<PointT> () &&
                std::is_same_v<pcl::index_t, std::int32_t>)
  {
    const bool whole_cloud = indices.empty ();
    // Derived clippers may override the point predicate.
    if ((whole_cloud || indices.size () >= pcl::detail::kPlaneClipper3DMinSubsetPoints) &&
        typeid (*this) == typeid (pcl::PlaneClipper3D<PointT>))
    {
      if (whole_cloud)
      {
        if (pcl::detail::clipPointCloud3DRVV (cloud_in, clipped, plane_params_))
          return;
      }
      else if (pcl::detail::clipPointCloud3DSubsetRVV (cloud_in, clipped, indices, plane_params_))
        return;
    }
  }
#endif
  clipPointCloud3DStandard (cloud_in, clipped, indices);
}

// /ToDo: write fast version using eigen map and single matrix vector multiplication, that uses advantages of eigens SSE operations.
template<typename PointT> void
pcl::PlaneClipper3D<PointT>::clipPointCloud3DStandard (const pcl::PointCloud<PointT>& cloud_in, Indices& clipped, const Indices& indices) const
{
  if (indices.empty ())
  {
    clipped.reserve (cloud_in.size ());

// #if 0
//     Eigen::MatrixXf points = cloud_in.getMatrixXfMap (4, sizeof (PointT) / sizeof (float), offsetof(PointT,x) / sizeof (float));
//     Eigen::VectorXf distances = plane_params_.transpose () * points;
//     for (unsigned rIdx = 0; rIdx < cloud_in.size (); ++ rIdx)
//     {
//       if (distances (rIdx, 0) >= -plane_params_[3])
//         clipped.push_back (rIdx);
//     }
// #else
//     Eigen::Matrix4Xf points (4, cloud_in.size ());
//     for (unsigned rIdx = 0; rIdx < cloud_in.size (); ++ rIdx)
//     {
//       points (0, rIdx) = cloud_in[rIdx].x;
//       points (1, rIdx) = cloud_in[rIdx].y;
//       points (2, rIdx) = cloud_in[rIdx].z;
//       points (3, rIdx) = 1;
//     }
//     Eigen::VectorXf distances = plane_params_.transpose () * points;
//     for (unsigned rIdx = 0; rIdx < cloud_in.size (); ++ rIdx)
//     {
//       if (distances (rIdx, 0) >= 0)
//         clipped.push_back (rIdx);
//     }
//
// #endif
//
//     //std::cout << "points   : " << points.rows () << " x " << points.cols () << " * " << plane_params_.transpose ().rows () << " x " << plane_params_.transpose ().cols () << std::endl;
//
//     //std::cout << "distances: " << distances.rows () << " x " << distances.cols () << std::endl;

    for (unsigned pIdx = 0; pIdx < cloud_in.size (); ++pIdx)
      if (clipPoint3D (cloud_in[pIdx]))
        clipped.push_back (pIdx);
  }
  else if (&clipped == &indices)
  {
    // Appending can reallocate an aliased vector. Visit just its original entries.
    for (std::size_t i = 0, n = indices.size (); i < n; ++i)
    {
      const auto index = indices[i];
      if (clipPoint3D (cloud_in[index]))
        clipped.push_back (index);
    }
  }
  else
  {
    for (const auto& index : indices)
      if (clipPoint3D (cloud_in[index]))
        clipped.push_back (index);
  }
}
#endif //PCL_FILTERS_IMPL_PLANE_CLIPPER3D_HPP
