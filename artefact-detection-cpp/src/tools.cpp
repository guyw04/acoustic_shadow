//
// Created by cyb3 on 23/04/23.
//

#include <boost/geometry.hpp>
#include <boost/geometry/index/rtree.hpp>
#include <aleph/containers/PointCloud.hh>
#include <aleph/geometry/FLANN.hh>
#include <aleph/geometry/VietorisRipsComplex.hh>
#include <aleph/geometry/distances/Euclidean.hh>
#include <aleph/geometry/BruteForce.hh>
#include "tools.h"
#include "helpers.h"

std::vector<cv::Vec2i> pointCloudSampling::uniformSparseSampling(const std::vector<cv::Vec2i> &points, int r) {
    namespace bg = boost::geometry;
    namespace bgi = boost::geometry::index;

    typedef bg::model::point<double, 2, bg::cs::cartesian> point;
    typedef bg::model::box<point> box;
    typedef std::pair<box, unsigned> value;
    bgi::rtree<value, bgi::quadratic<16> > rtree;

    const int rows = points.size();
    std::vector<cv::Vec2i> result;
    result.reserve(rows);

    value v(box(point(0, 0), point(0, 0)), 0);
    cv::Vec2i p, q;

    for (int i = 0; i < rows; ++i) {
        p = points.at(i);

        std::vector<value> nearby;
        rtree.query(bgi::intersects(box(point(p[0] - r, p[1] - r), point(p[0] + r, p[1] + r))),
                    back_inserter(nearby));

        bool all_far = true;
        for (const auto &j: nearby) {
            q = points.at(j.second);

            if (hypot(p[0] - q[0], p[1] - q[1]) < r) {
                all_far = false;
                break;
            }
        }

        if (all_far) {
            // Insert the point
            v.first.min_corner() = point(p[0], p[1]);
            v.first.max_corner() = point(p[0], p[1]);
            v.second = i;
            rtree.insert(v);
            result.emplace_back(p[0], p[1]);
        }
    }

    return result;
}

std::vector<cv::Vec2i> pointCloudSampling::gaussSparseSampling(const std::vector<cv::Vec2i> &points, int r) {
    const int view_xmin = 0, view_ymin = 0, view_xmax = 180, view_ymax = 600;
    cv::Mat zd = imageProcessing::gridDensityGaussianFilter(view_xmin, view_ymin, view_xmax, view_ymax,
                                                            181, 601, points);

    cv::pow(zd, 2, zd);
    double min, max;
    minMaxIdx(zd, &min, &max);
    zd *= 1. / max;

    namespace bg = boost::geometry;
    namespace bgi = boost::geometry::index;

    typedef bg::model::point<double, 2, bg::cs::cartesian> point;
    typedef bg::model::box<point> box;
    typedef std::pair<box, unsigned> value;
    bgi::rtree<value, bgi::quadratic<16> > rtree;

    const int rows = points.size();
    std::vector<cv::Vec2i> result;
    result.reserve(rows);

    value v(box(point(0, 0), point(0, 0)), 0);
    cv::Vec2i p, q;
    int windowy_p = 10, windowx_p = 10, windowy_n = 10, windowx_n = 10;

    for (int i = 0; i < rows; ++i) {
        p = points.at(i);

        if (p[0] - windowx_n <= 0)
            windowx_n = windowx_n - abs(windowx_n - p[0]);
        if (p[1] - windowy_n <= 0)
            windowy_n = windowy_n - abs(windowy_n - p[1]);

        if (p[0] + windowx_p >= 180)
            windowx_p = windowx_p - ((p[0] + windowx_p) - 180);
        if (p[1] + windowy_p >= 600)
            windowy_p = windowy_p - ((p[1] + windowy_p) - 600);

        double weight = 1. - cv::mean(
                zd(cv::Rect(p[1] - windowy_n, p[0] - windowx_n, windowy_n + windowy_p, windowx_n + windowx_p)))[0];
        int rr = r + std::max(static_cast<int>(round(20 * weight)), 1);

        std::vector<value> nearby;
        rtree.query(bgi::intersects(box(point(p[0] - rr, p[1] - rr), point(p[0] + rr, p[1] + rr))),
                    back_inserter(nearby));

        bool all_far = true;
        for (const auto &j: nearby) {
            q = points.at(j.second);

            if (hypot(p[0] - q[0], p[1] - q[1]) < rr) {
                all_far = false;
                break;
            }
        }

        if (all_far) {
            // Insert the point
            v.first.min_corner() = point(p[0], p[1]);
            v.first.max_corner() = point(p[0], p[1]);
            v.second = i;
            rtree.insert(v);
            result.emplace_back(p[0], p[1]);
        }
    }

    return result;
}

bool simplexes::isPointInsideTriangle(cv::Vec2i s, cv::Vec2i a, cv::Vec2i b, cv::Vec2i c) {
    int as_x = s[0] - a[0];
    int as_y = s[1] - a[1];

    bool s_ab = (b[0] - a[0]) * as_y - (b[1] - a[1]) * as_x > 0;

    if (((c[0] - a[0]) * as_y - (c[1] - a[1]) * as_x > 0) == s_ab)
        return false;
    if (((c[0] - b[0]) * (s[1] - b[1]) - (c[1] - b[1]) * (s[0] - b[0]) > 0) != s_ab)
        return false;
    return true;
}

std::vector<cv::Vec2i> simplexes::getPixelsInsideTriangle(cv::Vec2i a, cv::Vec2i b, cv::Vec2i c) {
    std::vector<int> xs{a[0], b[0], c[0]};
    std::vector<int> ys{a[1], b[1], c[1]};
    int x_max = *max_element(begin(xs), end(xs));
    int x_min = *min_element(begin(xs), end(xs));
    int y_max = *max_element(begin(ys), end(ys));
    int y_min = *min_element(begin(ys), end(ys));
    int x_size = std::ceil(x_max - x_min) + 1;
    int y_size = std::ceil(y_max - y_min) + 1;
    std::vector<cv::Vec2i> result;
    for (int i = 0; i < y_size; i++) {
        for (int j = 0; j < x_size; j++) {
            cv::Vec2i p(x_min + j, y_min + i);
            if (simplexes::isPointInsideTriangle(p, a, b, c))
                result.emplace_back(p[0], p[1]);
        }
    }

    return result;
}

std::tuple<cv::Mat, std::vector<int>>
simplexes::imageTopology(const std::vector<cv::Vec2i> &pointCloud, const int angleThresh,
                         const int radius) {
    std::vector<cv::Vec3i> twoSimplices = simplexes::createTwoDimVRC(pointCloud, radius);
    std::cout << twoSimplices.size() << std::endl;

    cv::Mat occurrenceMap = cv::Mat::zeros(180, 600, CV_8U);
    std::vector<std::vector<int>> scanline;

    for (const auto &twoSimplex: twoSimplices) {
        const cv::Vec2i &a = pointCloud.at(twoSimplex[0]);
        const cv::Vec2i &b = pointCloud.at(twoSimplex[1]);
        const cv::Vec2i &c = pointCloud.at(twoSimplex[2]);
        int sqrA = helpers::sqrdDistance(b, c);
        int sqrB = helpers::sqrdDistance(a, c);
        int sqrC = helpers::sqrdDistance(a, b);

        double lengthA = sqrt(sqrA);
        double lengthB = sqrt(sqrB);
        double lengthC = sqrt(sqrC);

        // From Cosine law
        double alpha = acos((sqrB + sqrC - sqrA) / (2 * lengthB * lengthC + 1e-9f)) * 180.f / M_PI;
        double beta = acos((sqrA + sqrC - sqrB) / (2 * lengthA * lengthC + 1e-9f)) * 180.f / M_PI;
        double gamma = acos((sqrA + sqrB - sqrC) / (2 * lengthA * lengthB + 1e-9f)) * 180.f / M_PI;

        std::vector<double> vec{alpha, beta, gamma};
        double min_angle = *min_element(vec.begin(), vec.end());
        if (min_angle >= angleThresh) continue;

        std::vector<cv::Vec2i> result{};
        result = simplexes::getPixelsInsideTriangle(a, b, c);

        for (auto &res: result) {
            occurrenceMap.at<uchar>(res[0], res[1]) += 1;
        }
        scanline.emplace_back(helpers::uniqueCoordinates(result, 1));
    }

    std::vector<int> scanlines = helpers::flatten(scanline);
    std::vector<int> detectedAS;

    for (int i = 0; i < occurrenceMap.cols; ++i) {
        detectedAS.emplace_back(count(scanlines.begin(), scanlines.end(), i));
    }

    if (cv::sum(occurrenceMap)[0] >= 800000)
        // Use transform to apply the comparison operation to each element in scanline_sum
        std::transform(detectedAS.begin(), detectedAS.end(), detectedAS.begin(),
                       [](int x) { return x <= 3; });
    else
        // Use transform to apply the comparison operation to each element in scanline_sum
        std::transform(detectedAS.begin(), detectedAS.end(), detectedAS.begin(),
                       [](int x) { return x <= 1; });

    return std::make_tuple(occurrenceMap, detectedAS);
}

std::vector<cv::Vec3i> simplexes::createTwoDimVRC(const std::vector<cv::Vec2i> &pointCloud, const int radius) {
    // We first have to specify the data type to use for the subsequent
    // expansion of the Vietoris--Rips complex. This also results in
    // a different choice of point clouds.
    //
    // Moreover, we specify a distance functor to use for the subsequent
    // expansion process.
    //
    // For educational purposes, we use the full namespace here.
    using DataType = int;
    using PointCloud = aleph::containers::PointCloud<DataType>;
    using Distance = aleph::geometry::distances::Euclidean<DataType>;

    PointCloud pc(pointCloud.size(), 2);

    for (unsigned int i = 0; i < pointCloud.size(); ++i) {
        std::vector<int> p{pointCloud.at(i)[0], pointCloud.at(i)[1]};
        pc.set(i, p.begin(), p.end());
    }

    // Aleph gives you some options for detecting optional features such
    // as the wrapper for neighbourhood calculations. I would recommend
    // using the FLANN wrapper. It uses kd-trees, is reasonably fast in
    // higher dimensions and well tested.
    //
    // If this wrapper is not available, we fall back to the brute force
    // wrapper, which---you guessed it---enumerates all neighbours by,
    // well, brute force.
    //
    // If you want to write a wrapper for another library, take a look at
    // the interface of the FLANN wrapper.
#ifdef ALEPH_WITH_FLANN
    aleph::geometry::FLANN<PointCloud, Distance> flannWrapper(pc);

    // That's really all there is to is: the convenience function below
    // uses a neighbourhood wrapper and additional parameters and
    // creates an appropriate Vietoris--Rips complex.
    //
    // Since we did not specify anything else, the complex will contain
    // the high-dimensional distances as weights. The vertices of K are
    // assigned a value of 0, while the edges are assigned a value
    // according to the distance between their corresponding vertices.
    //
    // The simplicial complex is ordered according to this weight, from
    // low values to high values, resulting in a filtration of the
    // sublevel sets of the distance function.
    //
    // Other filtrations are possible but need to be applied manually
    // afterwards.
    auto K = aleph::geometry::buildVietorisRipsComplex(flannWrapper, radius, 2);
#else
    aleph::geometry::BruteForce<PointCloud, Distance> bruteForceWrapper( pointCloud );

    auto K
            = aleph::geometry::buildVietorisRipsComplex( bruteForceWrapper,
                                                         epsilon,
                                                         unsigned( dimension ) );
#endif
    // Output follows increasing dimensionality of simplices. This does not
    // deviate from the filtration order in this example.
    std::vector<cv::Vec3i> twoSimplices;
    auto it = K.end_dimension();
    while (it != K.begin_dimension()) {
        --it;
        if (it->size() < 3) break;
        const auto &s = *it;
        twoSimplices.emplace_back(s[0], s[1], s[2]);
    }

    return twoSimplices;
}

void imageProcessing::linearisation(const cv::Mat &img, const cv::Mat &imgGTTransposed,
                                    std::tuple<cv::Vec2i, cv::Vec2i, cv::Vec2i, cv::Vec2i> output,
                                    cv::Mat &linearImg, cv::Mat &linearImgGT) {
    cv::Vec3d L1 = helpers::line(std::get<2>(output), std::get<1>(output));
    cv::Vec3d L2 = helpers::line(std::get<3>(output), std::get<0>(output));
    cv::Vec2d R = helpers::intersection(L1, L2);

    const int numRows = linearImg.rows;
    const int numCols = linearImg.cols;

    cv::Mat map_x(numRows, 1, CV_32F);
    cv::Mat map_y(numRows, 1, CV_32F);
    float y_step = 256.0f / 299.0f;
    for (int i = 0; i < numRows; ++i) {
        map_y.at<float>(i, 0) = i * y_step;
    }
    cv::Mat imgScanline(numRows, 1, CV_8U), imgGTScanline(numRows, 1, CV_32F);

    cv::Vec2i tmp(0, 256);

    for (int i = 0; i < numCols; ++i) {
        tmp[0] = i;
        cv::Vec3d scanline = helpers::line(R, tmp);
        int x0 = std::round(scanline[2] / scanline[0]);
        float x_step = static_cast<float>(i - x0) / 299.0f;
        for (int ii = 0; ii < numRows; ++ii) {
            map_x.at<float>(ii, 0) = static_cast<float>(x0) + ii * x_step;
        }
        cv::remap(img, imgScanline, map_x, map_y, cv::INTER_LINEAR, cv::BORDER_CONSTANT);
        cv::remap(imgGTTransposed, imgGTScanline, map_y, map_x, cv::INTER_CUBIC, cv::BORDER_CONSTANT);
        imgScanline.copyTo(linearImg(cv::Rect(i, 0, 1, numRows)));
        imgGTScanline.copyTo(linearImgGT(cv::Rect(i, 0, 1, numRows)));
    }
    linearImgGT = cv::abs(linearImgGT);
}

cv::Mat imageProcessing::perPixelStd(const std::vector<cv::Mat> &images) {
    if (images.empty()) return {};

    // Create a 0 initialized image to use as accumulator
    cv::Mat mean = cv::Mat::zeros(images[0].rows, images[0].cols, CV_32F);

    cv::Mat temp;
    // accumulate
    for (const auto &image: images) {
        image.convertTo(temp, mean.type());
        mean += temp;
    }

    // apply the division to get the mean
    mean /= (double) images.size();

    // std
    cv::Mat var = cv::Mat::zeros(mean.rows, mean.cols, mean.type());
    cv::Mat pow(var.rows, var.cols, var.type());
    cv::Mat std(var.rows, var.cols, var.type());

    for (const auto &image: images) {
        image.convertTo(temp, var.type());
        cv::pow(temp - mean, 2, pow);
        var += pow;
    }
    var /= (double) images.size();
    cv::sqrt(var, std);

    return std;
}

std::tuple<cv::Vec2i, cv::Vec2i, cv::Vec2i, cv::Vec2i>
imageProcessing::preprocessing(cv::Mat &img, cv::Mat &imgGT) {
    int x_lh = 120;
    int trapez_top_y = 37;
    img = img(cv::Rect(x_lh, trapez_top_y, img.cols - x_lh, img.rows - trapez_top_y));
    imgGT = imgGT(
            cv::Rect(x_lh, trapez_top_y, imgGT.cols - x_lh, imgGT.rows - trapez_top_y));
    cv::resize(img, img, cv::Size(601, 256));
    cv::resize(imgGT, imgGT, cv::Size(601, 256), 0, 0, cv::INTER_AREA);
    // these are after the cropped to acquire the straight lines
    cv::Vec2i lhs_top(240, 0);
    cv::Vec2i rhs_top(361, 0);
    // these are only if the trapezoid reaches the max image width
    cv::Vec2i rhs_bottom(601, 256);
    cv::Vec2i lhs_bottom(0, 256);
    return std::make_tuple(lhs_top, rhs_top, rhs_bottom, lhs_bottom);
}

void imageProcessing::shift(const cv::Mat &in, cv::Mat &out, bool forward) {
    // input sizes
    int sx = in.cols;
    int sy = in.rows;

    // size of top-left quadrant
    int cx = forward ? (sx + 1) / 2 : sx / 2;
    int cy = forward ? (sy + 1) / 2 : sy / 2;

    // split the quadrants
    cv::Mat top_left(in, cv::Rect(0, 0, cx, cy));
    cv::Mat top_right(in, cv::Rect(cx, 0, sx - cx, cy));
    cv::Mat bottom_left(in, cv::Rect(0, cy, cx, sy - cy));
    cv::Mat bottom_right(in, cv::Rect(cx, cy, sx - cx, sy - cy));

    // merge the quadrants in right order
    cv::Mat tmp1, tmp2;
    cv::hconcat(bottom_right, bottom_left, tmp1);
    cv::hconcat(top_right, top_left, tmp2);
    cv::vconcat(tmp1, tmp2, out);
}

cv::Mat imageProcessing::idealFilterLP(const int d0, const int numRows, const int numCols) {
    cv::Mat base = cv::Mat::zeros(numRows, numCols, CV_32F);
    cv::Vec2i center = cv::Vec2i(numRows / 2, numCols / 2);

    for (int x = 0; x < numCols; x++) {
        for (int y = 0; y < numRows; y++) {
            if (helpers::distance(cv::Vec2i(y, x), center) < d0) {
                base.at<float>(y, x) = 1;
            }
        }
    }

    return base;
}

cv::Mat imageProcessing::gridDensityGaussianFilter(double x0, double y0, double x1, double y1,
                                                   int w, int h, const std::vector<cv::Vec2i> &data) {
    double kx = (w - 1) / (x1 - x0);
    double ky = (h - 1) / (y1 - y0);
    int rh = 20;
    int rw = 20;
    int borderw = rw;
    int borderh = rh;
    int imgw = w + 2 * borderw;
    int imgh = h + 2 * borderh;

    // make cv::GaussianBLur equivalent to scipy.ndimage.gaussian_filter
    const int truncate = 4; // default for gaussian_filter
    int ksizeX = 2 * int(truncate * rw + 0.5) + 1, ksizeY = 2 * int(truncate * rh + 0.5) + 1;
    cv::Mat img = cv::Mat::zeros(imgw, imgh, CV_64F);

    for (const auto &p: data) {
        int ix = static_cast<int>((p[0] - x0) * kx) + borderw;
        int iy = static_cast<int>((p[1] - y0) * ky) + borderh;
        if (ix >= 0 && ix < imgw && iy >= 0 && iy < imgh) {
            img.at<double>(ix, iy) += 1;
        }
    }
    cv::GaussianBlur(img, img, cv::Size(ksizeX, ksizeY), rw, rh, cv::BORDER_REFLECT);
    return img;
}
