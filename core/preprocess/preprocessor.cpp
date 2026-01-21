//
// Created by shiv vignesh on 1/1/26.
//

#include "preprocessor.h"
#include "logger.h"

#include <algorithm>
#include <unordered_map>
#include <opencv2/opencv.hpp>
#include <torch/torch.h>
#include <cmath>

ImageTensor YoloPreprocessor::process(const ImageFrame &frame) {

    cv::Mat src = frame.mat;
    torch::Tensor tensor = torch::empty(
//            {resize_h, resize_w, 3},
            {resize_h, resize_w, 3},
            torch::TensorOptions().dtype(torch::kFloat32) // Wrap tensor memory as OpenCV Mat (no copy)
            );

    cv::Mat dst(resize_h, resize_w, CV_32FC3, tensor.data_ptr<float>());
    // Resize directly into tensor memory
    cv::resize(src, dst, cv::Size(resize_w, resize_h));

    if (frame.format == PixelFormat::BGR) {
        cv::cvtColor(dst, dst, cv::COLOR_BGR2RGB);
    }

    tensor = tensor.permute({2, 0, 1}); // CHW
    tensor = tensor.unsqueeze(0);

    ImageTensor image_tensor;
    image_tensor.layout = ImageLayout::NCHW;
    image_tensor.shape = tensor.sizes().vec();
    image_tensor.data = std::move(tensor);

    image_tensor.timestamp = frame.timestamp;

    return image_tensor;
}

MultiModalTensor MultiModalPreprocessor::process(const MultiModalFrame &frame) {

    auto lidarMapFrame = std::make_unique<ImageFrame>();
    auto lidarMap = std::make_unique<ImageTensor>();
    auto image = std::make_unique<ImageTensor>();
    auto multiModalTensor = std::make_unique<MultiModalTensor>();

    resizeImage(*frame.imageFrame, *image);

    if (lidar_map_type == "depth_map") {
        createDepthMap(*frame.lidarPointCloud, *lidarMapFrame,
                       frame.imageFrame->width, frame.imageFrame->height);
        resizeImage(*lidarMapFrame, *lidarMap);
    } else if (lidar_map_type == "bev_map") {
        // BEV map outputs directly to tensor (no resize needed - already correct size)
        createBEVMap(*frame.lidarPointCloud, *lidarMap);
    }

    multiModalTensor->imageTensor = std::move(image);
    multiModalTensor->lidarMapTensor = std::move(lidarMap);
    multiModalTensor->timestamp = frame.timestamp;

    return std::move(*multiModalTensor);

}

void MultiModalPreprocessor::resizeImage(const ImageFrame& frame, ImageTensor &image) {
    cv::Mat src = frame.mat;

    // Step 1: Resize to target size (keeps uint8)
    cv::Mat resized;
    cv::resize(src, resized, cv::Size(resize_w, resize_h));

    // Step 2: Convert uint8 to float32
    cv::Mat floatMat;
    resized.convertTo(floatMat, CV_32FC3);

    // Step 3: Create tensor and copy data
    torch::Tensor tensor = torch::from_blob(
        floatMat.data,
        {resize_h, resize_w, 3},
        torch::kFloat32
    ).clone();  // Clone to own the memory

    // Keep BGR format - model was trained with BGR images (no conversion)

    tensor = tensor.permute({2, 0, 1}); // CHW
    tensor = tensor.unsqueeze(0);

    image.layout = ImageLayout::NCHW;
    image.shape = tensor.sizes().vec();
    image.data = std::move(tensor);
    image.timestamp = frame.timestamp;
}

void MultiModalPreprocessor::createDepthMap(const LidarPointCloud& pointCloud,
                                            ImageFrame& depthMapFrame,
                                            int original_w, int original_h) {

    std::vector<float> x_3d, y_3d, z_3d, depth_3d;
    for (const auto& p:pointCloud.points) {
        x_3d.push_back(p.x);
        y_3d.push_back(p.y);
        z_3d.push_back(p.z);
        depth_3d.push_back(std::sqrt(p.x*p.x + p.y*p.y + p.z*p.z));
    }

    std::vector<float> x_depth_map, y_depth_map;
    x_depth_map.reserve(pointCloud.points.size());
    y_depth_map.reserve(pointCloud.points.size());

    for (size_t i=0; i<pointCloud.points.size(); ++i) {
        float azimuth = std::atan2(y_3d[i], x_3d[i]);
        float elevation = std::acos(z_3d[i]/depth_3d[i]);
        x_depth_map.push_back(azimuth);
        y_depth_map.push_back(elevation);
    }

    auto x_min_max = std::minmax_element(x_depth_map.begin(), x_depth_map.end());
    auto y_min_max = std::minmax_element(y_depth_map.begin(), y_depth_map.end());

    float x_min = *x_min_max.first;
    float x_max = *x_min_max.second;
    float y_min = *y_min_max.first;
    float y_max = *y_min_max.second;

    std::vector<int> x_img, y_img;
    x_img.reserve(pointCloud.points.size());
    y_img.reserve(pointCloud.points.size());

    for (size_t i=0; i<pointCloud.points.size(); ++i) {
        int xi = static_cast<int>((x_depth_map[i] - x_min)/(x_max - x_min));
        int yi = static_cast<int>((y_depth_map[i] - y_min)/(y_max - y_min));

        xi = std::clamp(xi, 0, original_w - 1);
        yi = std::clamp(yi, 0, original_h - 1);

        x_img.push_back(xi);
        y_img.push_back(yi);
    }

    cv::Mat depthMapFloat(original_h, original_w, CV_32FC1); // compute depth
    cv::Mat depthMap8U(original_h, original_w, CV_8UC1);     // normalized & converted
    cv::Mat depthMapColor(original_h, original_w, CV_8UC3);  // colored RGB output

    depthMapFloat.setTo(0);
    for (size_t i = 0; i < pointCloud.points.size(); ++i){
        depthMapFloat.at<float>(y_img[i], x_img[i]) = depth_3d[i];
    }

    cv::normalize(depthMapFloat, depthMap8U, 0, 255, cv::NORM_MINMAX);
    depthMap8U.convertTo(depthMap8U, CV_8UC1);
    cv::applyColorMap(depthMap8U, depthMapColor, cv::COLORMAP_JET);
    cv::cvtColor(depthMapColor, depthMapColor, cv::COLOR_BGR2RGB);

    depthMapFrame.mat = depthMapColor;
    depthMapFrame.width = depthMapColor.rows;
    depthMapFrame.height = depthMapColor.cols;
    depthMapFrame.channels = depthMapColor.channels();
    depthMapFrame.format = PixelFormat::RGB;

}

void MultiModalPreprocessor::createBEVMap(const LidarPointCloud &pointCloud, ImageTensor &bevMapTensor) {

    // Create output tensor directly in CHW format [1, 3, H, W] matching Python
    torch::Tensor tensor = torch::zeros({1, 3, resize_h, resize_w}, torch::kFloat32);

    LidarPointCloud filtered;
    filtered.points.reserve(pointCloud.points.size());

    for (const auto& pt : pointCloud.points) {
        if (pt.x >= bevBoundary.minX && pt.x <= bevBoundary.maxX &&
            pt.y >= bevBoundary.minY && pt.y <= bevBoundary.maxY &&
            pt.z >= bevBoundary.minZ && pt.z <= bevBoundary.maxZ) {
            filtered.points.push_back(pt);
        }
    }

    if (filtered.points.empty()) {
        LOG_DEBUG("Empty Filtered Point Clouds");
        bevMapTensor.data = std::move(tensor);
        bevMapTensor.shape = {1, 3, resize_h, resize_w};
        bevMapTensor.layout = ImageLayout::NCHW;
        return;
    }

    for (auto& pt : filtered.points) {
        pt.z -= bevBoundary.minZ;
    }

    float discretization = (bevBoundary.maxX - bevBoundary.minX) / static_cast<float>(resize_h);

    int height = resize_h + 1;
    int width = resize_w + 1;

    struct DiscretePoint {
        int xi, yi;
        float z, intensity;
    };

    std::vector<DiscretePoint> discretized;
    discretized.reserve(filtered.points.size());

    for (const auto& pt : filtered.points) {
        DiscretePoint dp;
        dp.xi = static_cast<int>(std::floor(pt.x / discretization));
        dp.yi = static_cast<int>(std::floor(pt.y / discretization) + width / 2.0f);
        dp.z = pt.z;
        dp.intensity = pt.intensity;
        discretized.push_back(dp);
    }

    std::sort(discretized.begin(), discretized.end(),
        [](const DiscretePoint& a, const DiscretePoint& b) {
            if (a.xi != b.xi) return a.xi < b.xi;
            if (a.yi != b.yi) return a.yi < b.yi;
            return a.z > b.z; // descending z (highest first)
    });

    float maxHeight = std::abs(bevBoundary.maxZ - bevBoundary.minZ);

    // Track unique cells: key = xi * width + yi
    std::unordered_map<int64_t, std::tuple<float, float, int>> cellMap; // z(height), intensity, count(density)

    for (const auto& pt : discretized) {
        if (pt.xi < 0 || pt.xi >= height || pt.yi < 0 || pt.yi >= width) continue;

        int64_t key = static_cast<int64_t>(pt.xi) * width + pt.yi;

        auto it = cellMap.find(key);
        if (it == cellMap.end()) {
            // First point in this cell (highest z due to sorting)
            cellMap[key] = std::make_tuple(pt.z, pt.intensity, 1);
        } else {
            // Increment count for density
            std::get<2>(it->second)++;
        }
    }

    // Fill tensor directly in CHW format
    // Channel 0: intensity (B), Channel 1: height (G), Channel 2: density (R)
    // Matching Python: RGB_Map[0]=intensity, RGB_Map[1]=height, RGB_Map[2]=density
    auto accessor = tensor.accessor<float, 4>();

    for (const auto& [key, data] : cellMap) {
        int xi = static_cast<int>(key / width);
        int yi = static_cast<int>(key % width);

        // Bounds check for output tensor (resize_h x resize_w)
        if (xi >= resize_h || yi >= resize_w) continue;

        float z = std::get<0>(data);
        float intensity = std::get<1>(data);
        int count = std::get<2>(data);

        accessor[0][0][xi][yi] = intensity;                                              // Channel 0: intensity
        accessor[0][1][xi][yi] = z / maxHeight;                                          // Channel 1: height (normalized)
        accessor[0][2][xi][yi] = std::min(1.0f, static_cast<float>(std::log(count + 1) / std::log(64.0f)));  // Channel 2: density
    }

    bevMapTensor.data = std::move(tensor);
    bevMapTensor.shape = {1, 3, resize_h, resize_w};
    bevMapTensor.layout = ImageLayout::NCHW;
}
