//
// Created by cyb3 on 28/04/23.
//

#ifndef ARTEFACT_DETECTION_CPP_HELPERS_H
#define ARTEFACT_DETECTION_CPP_HELPERS_H

#include <opencv2/opencv.hpp>

namespace helpers {
    int sqrdDistance(const cv::Vec2i &p, const cv::Vec2i &y);

    double distance(const cv::Vec2i &p, const cv::Vec2i &q);

    cv::Vec3d line(const cv::Vec2d &p1, const cv::Vec2d &p2);

    cv::Vec2d intersection(const cv::Vec3d &L1, const cv::Vec3d &L2);

    std::vector<int> uniqueCoordinates(std::vector<cv::Vec2i> points, int dim);

    std::vector<int> flatten(const std::vector<std::vector<int>>& vec2d);
}

#endif //ARTEFACT_DETECTION_CPP_HELPERS_H
