//
// Created by shiv vignesh on 12/31/25.
//

#ifndef REALTIME_VIDEO_INFERENCE_FRAMESOURCE_H
#define REALTIME_VIDEO_INFERENCE_FRAMESOURCE_H

#include "frame/imageFrame.h"

#include <opencv2/opencv.hpp>
#include <algorithm>
#include <filesystem>
#include <string>

template <typename T>
class FrameSource {
    public:
        virtual ~FrameSource() = default;
//        virtual bool next(ImageFrame& frame) = 0;
//        virtual bool next(MultiModalFrame& frame) = 0;

        virtual bool next(T& frame) = 0;

};

class OpenCVVideoSource : public FrameSource<ImageFrame> {
    public:
        OpenCVVideoSource(const std::string& path);
        bool next(ImageFrame &frame) override;

    private:
        std::string video_path;
        cv::VideoCapture cap_;

        int numFrames;
        double frameRate;
        cv::Size frameSize;
};


class GstVideoSource : public FrameSource<ImageFrame> {
public:
    GstVideoSource(const std::string &pipeline) : pipeline(pipeline) {};

    bool next(ImageFrame &frame) override;

    private:
        std::string pipeline;
};

class ImageSource : public FrameSource<ImageFrame> {
    public:
        ImageSource(const std::string& images_directory);

        bool next(ImageFrame &frame) override;
        static bool ends_with_icase(std::string_view filename, std::string_view suffix);
        static bool is_image_file(const std::string& filename);
        std::vector<std::string> get_image_files();
        size_t num_files();

    private:
        std::string _images_directory;
        std::vector<std::string> image_files;
        size_t current_idx;
};

class MultiModalSource : public FrameSource<MultiModalFrame> {
    //Supports KiTTi Format image and lidar PC association
    public:
        MultiModalSource(const std::string& images_directory, const std::string& point_cloud_directory);

        bool next(MultiModalFrame &frame) override;
        size_t num_files();

    private:
        std::string _images_directory;
        std::string _point_cloud_directory;
        std::vector<std::pair<std::string, std::string>> paired_files;
        size_t current_idx;
};

#endif //REALTIME_VIDEO_INFERENCE_FRAMESOURCE_H
