//
// Created by shiv vignesh on 12/31/25.
//

#include "frameSource.h"
#include "frame/imageFrame.h"

#include <opencv2/opencv.hpp>
#include <algorithm>
#include <filesystem>
#include <string>
#include <iostream>
#include <fstream>

ImageSource::ImageSource(const std::string &images_directory) : current_idx(0), _images_directory(images_directory) {

    if (!std::filesystem::exists(_images_directory)) {
        throw std::runtime_error("Images Directory does not exist: " + images_directory);
    }

    for (const auto& entry : std::filesystem::directory_iterator(_images_directory)) {
        if (entry.is_regular_file() && is_image_file(entry.path().string())) {
            image_files.push_back(entry.path().string());
        }
    }

    if (!image_files.empty()) {
        std::sort(image_files.begin(), image_files.end());
    } else {
        throw std::runtime_error("Images Directory does not have any valid image files!");
    }

};

bool ImageSource::ends_with_icase(std::string_view filename, std::string_view suffix) {
    return filename.size() >= suffix.size() &&
           filename.compare(filename.size() - suffix.size(), suffix.size(), suffix) == 0;
}

bool ImageSource::is_image_file(const std::string& filename) {
    return ends_with_icase(filename, ".jpg") ||
           ends_with_icase(filename, ".jpeg") ||
           ends_with_icase(filename, ".png");
}

std::vector<std::string> ImageSource::get_image_files() {
    return image_files;
}

size_t ImageSource::num_files() {
    return image_files.size();
}

bool ImageSource::next(ImageFrame &frame) {
    if (current_idx >= image_files.size()) return false;

    const auto &path = image_files[current_idx++];
    cv::Mat mat = cv::imread(path, cv::IMREAD_COLOR);

    if (mat.empty()) return false;

    frame.mat = mat;
    frame.width = frame.mat.cols;
    frame.height = frame.mat.rows;
    frame.channels = frame.mat.channels();
    frame.timestamp = current_idx;
    frame.format = PixelFormat::BGR;

    return true;
};


MultiModalSource::MultiModalSource(const std::string &images_directory, const std::string &point_cloud_directory) :
    _images_directory(images_directory), _point_cloud_directory(point_cloud_directory)
{
    if (!std::filesystem::exists(_images_directory)) {
        throw std::runtime_error("Images Directory does not exist: " + images_directory);
    }

    if (!std::filesystem::exists(_point_cloud_directory)) {
        throw std::runtime_error("Point Cloud Directory does not exist: " + images_directory);
    }

    std::unordered_map<std::string, std::string> image_map;
    std::unordered_map<std::string, std::string> lidar_map;

    for (const auto& entry : std::filesystem::directory_iterator(_images_directory)) {
        if (!entry.is_regular_file()) continue;
        if (!ImageSource::is_image_file(entry.path().string())) continue;

        image_map[entry.path().stem().string()] = entry.path().string();
    }

    for (const auto& entry : std::filesystem::directory_iterator(_point_cloud_directory)) {
        if (!entry.is_regular_file()) continue;
        if (!ImageSource::ends_with_icase(entry.path().string(), ".bin")) continue;

        lidar_map[entry.path().stem().string()] = entry.path().string();
    }

    for (auto& pair : image_map) {
        auto& key = pair.first;
        auto& image_path = pair.second;

        auto it = lidar_map.find(key);
        if (it != lidar_map.end()) {
            paired_files.emplace_back(image_path, it->second);
        }
    }

    std::sort(paired_files.begin(), paired_files.end(),
              [](const auto& a, const auto& b) {
                  return a.first < b.first;
              });
}

bool MultiModalSource::next(MultiModalFrame &frame) {

    if (current_idx >= paired_files.size()) return false;

    const auto &path = paired_files[current_idx++];

    cv::Mat mat = cv::imread(path.first, cv::IMREAD_COLOR);
    if (mat.empty()) return false;

    auto img = std::make_unique<ImageFrame>();

    img->width = mat.cols;
    img->height = mat.rows;
    img->channels = mat.channels();
    img->timestamp = current_idx;
    img->format = PixelFormat::BGR;
    img->mat = std::move(mat);

    auto lidar = std::make_unique<LidarPointCloud>();
    std::ifstream input(path.second, std::ios::binary);

    if (!input) {
        throw std::runtime_error("Cannot open file: " + path.second);
    }

    // Determine file size
    input.seekg(0, std::ios::end);
    size_t num_bytes = input.tellg();
    input.seekg(0, std::ios::beg);

    if (num_bytes % (4 * sizeof(float)) != 0) {
        throw std::runtime_error("File size not divisible by 4 floats!");
    }

    size_t num_points = num_bytes / (4 * sizeof(float));

    std::vector<PointXYZI> points(num_points);
    // Read raw floats into points
    input.read(reinterpret_cast<char*>(points.data()), num_bytes);
    input.close();

    lidar->points = std::move(points);

    frame.timestamp = img->timestamp;
    frame.imageFrame = std::move(img);
    frame.lidarPointCloud = std::move(lidar);


    return true;
}