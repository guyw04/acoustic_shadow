//
// Created by cyb3 on 28/04/23.
//

#include "helpers.h"

int helpers::sqrdDistance(const cv::Vec2i &p, const cv::Vec2i &q) {
    const int dx = p[0] - q[0];
    const int dy = p[1] - q[1];
    return dx * dx + dy * dy;
}

double helpers::distance(const cv::Vec2i &p, const cv::Vec2i &q) {
    const int dx = p[0] - q[0];
    const int dy = p[1] - q[1];
    return std::hypot(dx, dy);
}

cv::Vec3d helpers::line(const cv::Vec2d &p1, const cv::Vec2d &p2) {
    const double A = p1[1] - p2[1];
    const double B = p2[0] - p1[0];
    const double C = -1 * (p1[0] * p2[1] - p2[0] * p1[1]);
    return {A, B, C};
}

cv::Vec2d helpers::intersection(const cv::Vec3d &L1, const cv::Vec3d &L2) {
    double D = L1[0] * L2[1] - L1[1] * L2[0];
    double Dx = L1[2] * L2[1] - L1[1] * L2[2];
    double Dy = L1[0] * L2[2] - L1[2] * L2[0];

    if (D != 0) {
        double x = Dx / D;
        double y = Dy / D;
        return {x, y};
    } else {
        return {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::quiet_NaN()};
    }
}

std::vector<int> helpers::uniqueCoordinates(std::vector<cv::Vec2i> points, int dim) {
    // Extract the x-coordinates of each point
    std::vector<int> coordinates(points.size());
    transform(points.begin(), points.end(), coordinates.begin(),
              [dim](const cv::Vec2i &p) { return dim == 0 ? p[0] : p[1]; });

    // Sort the x-coordinates and remove duplicates
    sort(coordinates.begin(), coordinates.end());
    auto last = unique(coordinates.begin(), coordinates.end());
    coordinates.erase(last, coordinates.end());

    return coordinates;
}

std::vector<int> helpers::flatten(const std::vector<std::vector<int>> &vec2d) {
    std::vector<int> vec1d;
    vec1d.reserve(vec2d.size() * vec2d.front().size()); // optional optimization
    for (const auto &vec: vec2d) {
        std::copy(vec.begin(), vec.end(), std::back_inserter(vec1d));
    }
    return vec1d;
}
