#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

#include "kal_trajectory_planner/planning_types.hpp"

namespace kal_trajectory_planner::frenet {

struct Projection {
    Position point = Position::Zero();
    double s = 0.0;
    double d = 0.0;
    double heading = 0.0;
    std::size_t segmentIndex = 0;
    bool valid = false;
};

inline double cross2d(const Position& first, const Position& second) {
    return first.x() * second.y() - first.y() * second.x();
}

inline double pathLength(const Path& path) {
    double length = 0.0;

    for (std::size_t i = 1; i < path.size(); ++i) {
        length += (path[i] - path[i - 1]).norm();
    }

    return length;
}

inline Projection projectPointToPath(const Position& point, const Path& path) {
    Projection bestProjection;

    if (path.size() < 2) {
        return bestProjection;
    }

    double accumulatedS = 0.0;
    double bestDistanceSquared = std::numeric_limits<double>::max();

    for (std::size_t i = 0; i + 1 < path.size(); ++i) {
        const Position segmentStart = path[i];
        const Position segmentEnd = path[i + 1];
        const Position segment = segmentEnd - segmentStart;
        const double segmentLength = segment.norm();

        if (segmentLength <= 1e-9) {
            continue;
        }

        const double t = std::clamp((point - segmentStart).dot(segment) / segment.squaredNorm(), 0.0, 1.0);
        const Position projectedPoint = segmentStart + t * segment;
        const Position offset = point - projectedPoint;
        const double distanceSquared = offset.squaredNorm();

        if (distanceSquared < bestDistanceSquared) {
            const Position unitSegment = segment / segmentLength;

            bestDistanceSquared = distanceSquared;
            bestProjection.point = projectedPoint;
            bestProjection.s = accumulatedS + t * segmentLength;
            bestProjection.d = cross2d(unitSegment, offset);
            bestProjection.heading = std::atan2(unitSegment.y(), unitSegment.x());
            bestProjection.segmentIndex = i;
            bestProjection.valid = true;
        }

        accumulatedS += segmentLength;
    }

    return bestProjection;
}

inline double distanceToPath(const Position& point, const Path& path) {
    const Projection projection = projectPointToPath(point, path);
    if (!projection.valid) {
        return std::numeric_limits<double>::infinity();
    }

    return std::abs(projection.d);
}

inline bool isAheadWithin(const Projection& reference,
                          const Projection& target,
                          double lookaheadDistance) {
    if (!reference.valid || !target.valid) {
        return false;
    }

    const double deltaS = target.s - reference.s;
    return deltaS > 0.0 && deltaS <= lookaheadDistance;
}

inline Position samplePathAtS(const Path& path, double targetS) {
    if (path.size() < 2) {
        throw std::invalid_argument("Path must contain at least two points for arc-length sampling.");
    }

    targetS = std::clamp(targetS, 0.0, pathLength(path));

    double accumulatedS = 0.0;

    for (std::size_t i = 0; i + 1 < path.size(); ++i) {
        const Position segmentStart = path[i];
        const Position segmentEnd = path[i + 1];
        const Position segment = segmentEnd - segmentStart;
        const double segmentLength = segment.norm();

        if (segmentLength <= 1e-9) {
            continue;
        }

        if (accumulatedS + segmentLength >= targetS) {
            const double t = (targetS - accumulatedS) / segmentLength;
            return segmentStart + t * segment;
        }

        accumulatedS += segmentLength;
    }

    return path.back();
}

inline Path samplePathByArcLength(const Path& path,
                                  double startS,
                                  double length,
                                  uint16_t numOfPoints) {
    if (numOfPoints < 2) {
        throw std::invalid_argument("Sampled path must contain at least two points.");
    }

    Path sampled;
    sampled.reserve(numOfPoints);

    const double step = length / static_cast<double>(numOfPoints - 1);

    for (uint16_t i = 0; i < numOfPoints; ++i) {
        sampled.push_back(samplePathAtS(path, startS + step * static_cast<double>(i)));
    }

    return sampled;
}

inline Position leftNormalAtIndex(const Path& path, std::size_t index) {
    if (path.size() < 2) {
        throw std::invalid_argument("Path must contain at least two points to compute normals.");
    }

    Position direction = Position::Zero();

    if (index == 0) {
        direction = path[1] - path[0];
    } else if (index + 1 >= path.size()) {
        direction = path[index] - path[index - 1];
    } else {
        direction = path[index + 1] - path[index - 1];
    }

    if (direction.norm() <= 1e-9) {
        return Position(0.0, 1.0);
    }

    direction.normalize();
    return Position(-direction.y(), direction.x());
}

inline Path offsetPath(const Path& path, double lateralOffset) {
    Path offset;
    offset.reserve(path.size());

    for (std::size_t i = 0; i < path.size(); ++i) {
        offset.push_back(path[i] + lateralOffset * leftNormalAtIndex(path, i));
    }

    return offset;
}

inline double smoothStep(double value) {
    value = std::clamp(value, 0.0, 1.0);
    return value * value * (3.0 - 2.0 * value);
}

// Quintic smootherstep: 6t^5 - 15t^4 + 10t^3.
// First and second derivatives vanish at t = 0 and t = 1, so a transition built
// on top of it is C2 continuous (no slope or curvature jump at the endpoints).
inline double smootherStep(double value) {
    value = std::clamp(value, 0.0, 1.0);
    return value * value * value * (value * (value * 6.0 - 15.0) + 10.0);
}

inline Path blendPaths(const Path& fromPath, const Path& toPath, double blendRatio) {
    if (fromPath.size() != toPath.size()) {
        throw std::invalid_argument("Paths must have the same number of points for blending.");
    }

    const double weight = smoothStep(blendRatio);
    Path blended;
    blended.reserve(fromPath.size());

    for (std::size_t i = 0; i < fromPath.size(); ++i) {
        blended.push_back((1.0 - weight) * fromPath[i] + weight * toPath[i]);
    }

    return blended;
}

inline Path blendPathsAlongIndex(const Path& fromPath, const Path& toPath) {
    if (fromPath.size() != toPath.size()) {
        throw std::invalid_argument("Paths must have the same number of points for blending.");
    }

    Path blended;
    blended.reserve(fromPath.size());

    const double denominator = static_cast<double>(std::max<std::size_t>(1, fromPath.size() - 1));

    for (std::size_t i = 0; i < fromPath.size(); ++i) {
        const double weight = smoothStep(static_cast<double>(i) / denominator);
        blended.push_back((1.0 - weight) * fromPath[i] + weight * toPath[i]);
    }

    return blended;
}

} // namespace kal_trajectory_planner::frenet
