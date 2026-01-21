

#ifndef PERCEPTION_CORE_FRAME_IMAGEFRAME_H
#define PERCEPTION_CORE_FRAME_IMAGEFRAME_H


#include <cstdint>
#include <memory>
#include <vector>
#include <opencv2/opencv.hpp>
#include <torch/torch.h>

enum class PixelFormat{
    RGB,
    BGR
};

enum class ImageLayout { //FIXME, error: reference to 'Layout' is ambiguous
    NCHW, NHWC
};

struct ImageFrame
{
    /* dataset */
    uint64_t timestamp;
    int width, height, channels;
    PixelFormat format;

    cv::Mat mat; //shared ownership
};

struct ImageTensor {
    std::vector<long long> shape;
    ImageLayout layout;
    torch::Tensor data; //TODO, change void pointer to torch tensor dataset pointer

    uint64_t timestamp;
};

struct PointXYZI {
    float x;
    float y;
    float z;
    float intensity;
};

struct LidarPointCloud {
    std::vector<PointXYZI> points;
};

struct MultiModalFrame {
    // Smart pointers to automatically manage memory
    std::unique_ptr<ImageFrame> imageFrame;
    std::unique_ptr<LidarPointCloud> lidarPointCloud;

    uint64_t timestamp;

};

struct MultiModalTensor {
    std::unique_ptr<ImageTensor> imageTensor;
    std::unique_ptr<ImageTensor> lidarMapTensor;
    uint64_t timestamp;
};

struct ModelOutput {

    std::unordered_map<std::string, torch::Tensor> outputs;
    uint64_t timestamp;

};

struct Detection {
    float x1, x2, y1, y2;
    float confidence;
    int classId;
    float classScore;
};

#endif