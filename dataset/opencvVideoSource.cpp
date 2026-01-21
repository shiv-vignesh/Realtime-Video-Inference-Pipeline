//
// Created by shiv vignesh on 12/31/25.
//

#include "frameSource.h"
#include "frame/imageFrame.h"

#include <opencv2/opencv.hpp>

OpenCVVideoSource::OpenCVVideoSource(const std::string &path) : video_path(path), cap_(path) {
    if (!cap_.isOpened()) {
        throw std::runtime_error("Cannot open video file: " + path);
    }

    frameRate = cap_.get(cv::CAP_PROP_FPS);
    frameSize = cv::Size(cap_.get(cv::CAP_PROP_FRAME_WIDTH), cap_.get(cv::CAP_PROP_FRAME_HEIGHT));
    numFrames = cap_.get(cv::CAP_PROP_FRAME_COUNT);
};

bool OpenCVVideoSource::next(ImageFrame &frame) {
    cv::Mat mat;

    if (!cap_.read(mat) || mat.empty()) {
        return false;
    }

    frame.mat = mat;
    frame.width = frame.mat.cols;
    frame.height = frame.mat.rows;
    frame.channels = frame.mat.channels();
    frame.format = PixelFormat::BGR;

    frame.timestamp = static_cast<uint64_t>(cap_.get(cv::CAP_PROP_POS_MSEC) * 1e6);

    return true;
};