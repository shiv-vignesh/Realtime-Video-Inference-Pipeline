//
// Created by shiv vignesh on 1/18/26.
//

#ifndef PERCEPTION_POSTPROCESS_H
#define PERCEPTION_POSTPROCESS_H

#include "frame/imageFrame.h"

#include <vector>

class PostProcess {

private:
    int num_classes;
    float confidence_threshold;
    float nms_threshold;
    int inputSize;

    // scale : stride
    std::unordered_map<std::string, int> strides;
    // scale : anchors
    std::unordered_map<std::string, std::vector<std::vector<int>>> anchors;

    void rescale_boxes(std::vector<Detection>& detections,
                       int inputSize, int origWidth, int origHeight);

    std::vector<Detection> nms(std::vector<Detection>& detections,
                               const float iouThreshold=0.45f);

    float computeIOU(const Detection& box1, const Detection& box2);

    std::vector<Detection> decodeOutput(
            const torch::Tensor& output,
            const std::string scale);

public:
    explicit PostProcess(int nc, float conf_thresh, float nms_thresh,
                         std::unordered_map<std::string, int> _strides,
                         std::unordered_map<std::string, std::vector<std::vector<int>>> _anchors) :

            num_classes(nc), confidence_threshold(conf_thresh), nms_threshold(nms_thresh),
            strides(_strides), anchors(_anchors) {}

    std::vector<Detection> postProcess(ModelOutput &outputs, int inputSize);


};

#endif //PERCEPTION_POSTPROCESS_H
