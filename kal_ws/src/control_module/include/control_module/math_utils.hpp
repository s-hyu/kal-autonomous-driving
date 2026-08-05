#pragma once

#include <algorithm>
#include <cmath>

namespace control_module::math_utils {

inline double clamp(const double value, const double lower, const double upper)
{
  return std::max(lower, std::min(upper, value));
}

inline double normalizeAngle(const double angle)
{
  return std::atan2(std::sin(angle), std::cos(angle));
}

inline double distance2d(const double ax, const double ay, const double bx, const double by)
{
  return std::hypot(ax - bx, ay - by);
}

}  // namespace control_module::math_utils
