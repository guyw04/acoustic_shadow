//
// Created by cyb3 on 23/04/23.
//

#ifndef ARTEFACT_DETECTION_CPP_TOOLS_H
#define ARTEFACT_DETECTION_CPP_TOOLS_H

#include <opencv2/opencv.hpp>

namespace simplexes {
    std::tuple<cv::Mat, std::vector<int>>
    imageTopology(const std::vector<cv::Vec2i> &pointCloud, int angleThresh, int radius);

    std::vector<cv::Vec3i> createTwoDimVRC(const std::vector<cv::Vec2i> &pointCloud, int radius);

    std::vector<cv::Vec2i> getPixelsInsideTriangle(cv::Vec2i a, cv::Vec2i b, cv::Vec2i c);

    bool isPointInsideTriangle(cv::Vec2i p, cv::Vec2i a, cv::Vec2i b, cv::Vec2i c);
}

namespace pointCloudSampling {
    std::vector<cv::Vec2i> uniformSparseSampling(const std::vector<cv::Vec2i> &points, int r);

    std::vector<cv::Vec2i> gaussSparseSampling(const std::vector<cv::Vec2i> &points, int r);
}

namespace imageProcessing {
    void linearisation(const cv::Mat &img, const cv::Mat &imgGTTransposed,
                       std::tuple<cv::Vec2i, cv::Vec2i, cv::Vec2i, cv::Vec2i> output,
                       cv::Mat &linearImg, cv::Mat &linearImgGT);

    cv::Mat perPixelStd(const std::vector<cv::Mat> &images);

    std::tuple<cv::Vec2i, cv::Vec2i, cv::Vec2i, cv::Vec2i> preprocessing(cv::Mat &img, cv::Mat &ground_truth);

    void shift(const cv::Mat &in, cv::Mat &out, bool forward);

    cv::Mat idealFilterLP(int d0, int numRows, int numCols);

    cv::Mat gridDensityGaussianFilter(double x0, double y0, double x1, double y1,
                                      int w, int h, const std::vector<cv::Vec2i> &data);
}

#endif //ARTEFACT_DETECTION_CPP_TOOLS_H
