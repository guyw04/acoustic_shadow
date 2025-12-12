//
// Created by cyb3 on 21/02/23.
//
#include <string>
#include <chrono>
#include "tools.h"

using namespace std;

constexpr int NUM_COLS = 600;
constexpr int NUM_ROWS = 300;
constexpr int NUM_MEDIAN = 6;
constexpr int RADIUS_VRC = 60;
constexpr int RADIUS_UNIFORM_SAMPLING = 1;
constexpr int RADIUS_GAUSS_SAMPLING = 15;

tuple<cv::Mat, vector<int>> imageTopology(const vector<cv::Vec2i> &pointCloud) {
    tuple<cv::Mat, vector<int>> imageTopology;

    if (pointCloud.size() >= 2) {
        const int angleThresh = 120;
        return simplexes::imageTopology(pointCloud, angleThresh, RADIUS_VRC);
    }

    return make_tuple(cv::Mat::zeros(1, 1, CV_8U), vector<int>());
}

cv::Mat imageFiltering(const cv::Mat &linear_us) {
    vector<cv::Mat> med_set;
    // make cv::GaussianBLur equivalent to scipy.ndimage.gaussian_filter
    const int truncate = 4; // default for gaussian_filter
    double sigmaX = 0.2, sigmaY = 1.8;
    int ksizeX = 2 * int(truncate * sigmaX + 0.5) + 1, ksizeY = 2 * int(truncate * sigmaY + 0.5) + 1;
    for (int i = 0; i < NUM_MEDIAN; ++i) {
        med_set.push_back(linear_us.clone()); // Add a copy of linear_us to med_set
        cv::GaussianBlur(linear_us, linear_us, cv::Size(ksizeX, ksizeY),
                         sigmaX, sigmaY, cv::BORDER_REFLECT);
    }

    cv::Mat std = imageProcessing::perPixelStd(med_set);

    const double sigma = 1.0;
    int ksize = 2 * int(truncate * sigma + 0.5) + 1;
    cv::GaussianBlur(std, std, cv::Size(ksize, ksize), sigma);

    return std;
}

vector<cv::Vec2i> generatePointCloud(const cv::Mat &std) {
    cv::Mat img = std(cv::Rect(0, 100, std.cols, std.rows - 120));
    cv::Mat original(img.rows, img.cols, img.type()), center(img.rows, img.cols, img.type());
    cv::Mat lowPassCenter(img.rows, img.cols, img.type()), lowPass(img.rows, img.cols, img.type());
    cv::Mat inverseLowPass(img.rows, img.cols, img.type()), threshInverseLowPass(img.rows, img.cols, img.type());

    cv::dft(img, original);
    imageProcessing::shift(original, center, true); // true for fftshift
    lowPassCenter = center.mul(imageProcessing::idealFilterLP(140, img.rows, img.cols));
    imageProcessing::shift(lowPassCenter, lowPass, false); // false for ifftshift
    cv::dft(lowPass, inverseLowPass, cv::DFT_SCALE | cv::DFT_INVERSE);
    inverseLowPass = cv::abs(inverseLowPass);
    cv::threshold(inverseLowPass, threshInverseLowPass, 4.0, 1, cv::THRESH_BINARY);
    threshInverseLowPass.convertTo(threshInverseLowPass, CV_8U);
    threshInverseLowPass = threshInverseLowPass.t();
    vector<cv::Vec2i> indices;
    cv::findNonZero(threshInverseLowPass, indices);

    return indices;
}

tuple<cv::Mat, cv::Mat, cv::Mat, vector<int>> detectAS(const string &imgPath, const string &imgPathGT) {
    cv::Mat img = cv::imread(imgPath, cv::IMREAD_GRAYSCALE);
    cv::Mat originalImg = img.clone();
    cv::Mat imgGT = cv::imread(imgPathGT, cv::IMREAD_GRAYSCALE);
    cv::Mat originalImgGT = imgGT.clone();

    tuple<cv::Vec2i, cv::Vec2i, cv::Vec2i, cv::Vec2i> output = imageProcessing::preprocessing(
            img, imgGT);
    cv::threshold(imgGT, imgGT, 0., 1, cv::THRESH_BINARY);
    cv::Mat imgGTTransposed = imgGT.t();
    imgGTTransposed.convertTo(imgGTTransposed, CV_32F);

    /*
     * LINEARISATION
     */
    auto start = std::chrono::high_resolution_clock::now();
    // Allocate memory for the 2D arrays
    cv::Mat linearImg(NUM_ROWS, NUM_COLS, CV_8U),
            linearImgGT(NUM_ROWS, NUM_COLS, CV_32F);
    imageProcessing::linearisation(img, imgGTTransposed, output, linearImg, linearImgGT);
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::high_resolution_clock::now() - start);
    cout << "Duration linearisation: " << duration.count() << " microseconds." << endl;

    /*
     * MEDIAN
     */
    start = std::chrono::high_resolution_clock::now();
    cv::Mat std = imageFiltering(linearImg);
    duration = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::high_resolution_clock::now() - start);
    cout << "Duration median: " << duration.count() << " microseconds." << endl;

    /*
     * PC GENERATION
     */
    start = std::chrono::high_resolution_clock::now();
    vector<cv::Vec2i> pointCloudIndices = generatePointCloud(std);
    duration = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::high_resolution_clock::now() - start);
    cout << "Duration pc gen: " << duration.count() << " microseconds." << endl;

    vector<cv::Vec2i> pointCloud;

    /*
     * PC SPARSE SUBSAMPLING
     */
    start = std::chrono::high_resolution_clock::now();
    pointCloud = pointCloudSampling::uniformSparseSampling(pointCloudIndices, RADIUS_UNIFORM_SAMPLING);
    duration = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::high_resolution_clock::now() - start);
    cout << "Duration pc sparse: " << duration.count() << " microseconds." << endl;

    if (pointCloud.empty()) {
        vector<int> results(600, 1);
        return make_tuple(originalImg, originalImgGT, cv::Mat(), results);
    }

    /*
     * PC SPARSE 2
     */
    start = std::chrono::high_resolution_clock::now();
    pointCloud = pointCloudSampling::gaussSparseSampling(pointCloudIndices, RADIUS_GAUSS_SAMPLING);
    duration = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::high_resolution_clock::now() - start);
    cout << "Duration pc sparse 2: " << duration.count() << " microseconds." << endl;

    if (pointCloud.empty()) {
        vector<int> results(600, 1);
        return make_tuple(originalImg, originalImgGT, cv::Mat(), results);
    }

    /*
     * SIMPLEXES
     */
    start = std::chrono::high_resolution_clock::now();
    tuple<cv::Mat, vector<int>> res = imageTopology(pointCloud);
    duration = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::high_resolution_clock::now() - start);
    cout << "Duration complex: " << duration.count() << " microseconds." << endl;

    return make_tuple(originalImg, originalImgGT, get<0>(res), get<1>(res));
}


int main() {
    string imgPath = "artefact-detection-cpp/3_02_img.png";
    string imgPathGT = "artefact-detection-cpp/3_02_gt.png";
    tuple<cv::Mat, cv::Mat, cv::Mat, vector<int>> res = detectAS(imgPath, imgPathGT);

    cv::imshow("Image", get<0>(res));
    cv::imshow("Ground Truth", get<1>(res));
    cv::imshow("Occurrence Map", get<2>(res));
    cv::Mat artefact_detection = cv::Mat::zeros(get<2>(res).rows, get<2>(res).cols, CV_8U);
    for (int i = 0; i < artefact_detection.cols; ++i) {
        artefact_detection.row(20).col(i) = get<3>(res)[i] * 255;
    }
    cv::imshow("Acoustic Shadowing", artefact_detection);

    cv::waitKey(-1);

    return 0;
}

