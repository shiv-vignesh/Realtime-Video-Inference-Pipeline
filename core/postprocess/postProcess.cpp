//
// Created by shiv vignesh on 1/18/26.
//

#include "postProcess.h"
#include "logger.h"

inline float sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

std::vector<Detection>
PostProcess::decodeOutput(const torch::Tensor &output,
                          const std::string scale) {

    std::vector<Detection> detections;

    int gridH = output.size(2);
    int gridW = output.size(3);
    int numAnchors = output.size(1);
    int numClasses = output.size(4) - 5;
    int stride = strides[scale];
    auto anchorsScale = anchors[scale];

    //Creates a fast, typed accessor for a CPU, contiguous 5D float tensor.
    //Enables array-style indexing without bounds checks—dims and dtype must match exactly.
    auto outputAccessor = output.accessor<float, 5>();

    for (int bs=0; bs<output.size(0); ++bs) {
        int anchorIdx = 0;
        for (const auto& anchor : anchorsScale) {
            float anchorW = anchor[0];
            float anchorH = anchor[1];

            for (int gy=0; gy<gridH; ++gy) {
                for (int gx=0; gx<gridW; ++gx) {
                    float objConf = sigmoid(outputAccessor[bs][anchorIdx][gy][gx][4]);
                    if (objConf < confidence_threshold) continue;

                    int bestClass = 0;
                    float bestClassScore = 0.0;
                    for (int c=0; c<numClasses; ++c){
                        float score = sigmoid(outputAccessor[bs][anchorIdx][gy][gx][5+c]);
                        if (score > bestClassScore) {
                            bestClass = c;
                            bestClassScore = score;
                        }
                    }

                    float confidence = bestClassScore * objConf;
                    if (confidence < confidence_threshold) continue;

                    float tx = outputAccessor[bs][anchorIdx][gy][gx][0];
                    float ty = outputAccessor[bs][anchorIdx][gy][gx][1];
                    float tw = outputAccessor[bs][anchorIdx][gy][gx][2];
                    float th = outputAccessor[bs][anchorIdx][gy][gx][3];

                    float cx = (sigmoid(tx) + gx) * stride;
                    float cy = (sigmoid(ty) + gy) * stride;
                    float w = anchorW * std::exp(tw);
                    float h = anchorH * std::exp(th);

                    Detection detection;
                    detection.x1 = cx - w / 2;
                    detection.x2 = cx + w / 2;
                    detection.y1 = cy - h / 2;
                    detection.y2 = cy + h / 2;

                    detections.push_back(detection);
                }
            }
            ++anchorIdx;
        }
    }
    return detections;
}

float PostProcess::computeIOU(const Detection &box1, const Detection &box2) {
    float interX1 = std::max(box1.x1, box2.x1);
    float interX2 = std::max(box1.x2, box2.x2);
    float interY1 = std::max(box1.y1, box2.y1);
    float interY2 = std::max(box1.y2, box2.y2);

    float interArea = std::max(0.0f, interX2 - interX1) *
                        std::max(0.0f, interY2 - interY1);

    float areaA = (box1.x2 - box1.x1) * (box1.y2 - box1.y1);
    float areaB = (box2.x2 - box2.x1) * (box2.y2 - box2.y1);

    return interArea / (areaA + areaB - interArea + 1e-6);
}

std::vector<Detection> PostProcess::nms(std::vector<Detection> &detections, const float iouThreshold) {

    std::sort(detections.begin(), detections.end(),
              [](const Detection& a, Detection& b){
                  return a.confidence > b.confidence;});

    std::vector<Detection> result;
    std::vector<bool> suppressed(detections.size(), false);

    for (size_t i=0; i<detections.size(); ++i) {

        if (suppressed[i]) continue;
        result.push_back(detections[i]);

        for (size_t j=i+1; j<detections.size(); ++j) {
            if (suppressed[j]) continue;

            if (detections[i].classId == detections[j].classId) {
                if (computeIOU(detections[i], detections[j]) > iouThreshold) {
                    suppressed[j] = true;
                }
            }
        }
    }
    return result;
}

void PostProcess::rescale_boxes(std::vector<Detection> &detections,
                                int inputSize, // Model input (e.g., 640)
                                int origWidth, int origHeight) {

    float scale = std::min(
            static_cast<float>(inputSize) / origWidth,
            static_cast<float>(inputSize) / origHeight
            );

    int newW = static_cast<int>(origWidth * scale);
    int newH = static_cast<int>(origHeight * scale);

    float padX = (inputSize - newW) / 2.0f;
    float padY = (inputSize - newH) / 2.0f;

    for (auto& detection : detections) {
        detection.x1 = (detection.x1 - padX) / scale;
        detection.x2 = (detection.x2 - padX) / scale;
        detection.y1 = (detection.y1 - padX) / scale;
        detection.y2 = (detection.y2 - padX) / scale;

        // Clamp to image bounds
        detection.x1 = std::clamp(detection.x1, 0.0f, static_cast<float>(origWidth));
        detection.y1 = std::clamp(detection.y1, 0.0f, static_cast<float>(origHeight));
        detection.x2 = std::clamp(detection.x2, 0.0f, static_cast<float>(origWidth));
        detection.y2 = std::clamp(detection.y2, 0.0f, static_cast<float>(origHeight));
    }
}

std::vector<Detection> PostProcess::postProcess(ModelOutput &outputs, int inputSize) {

    std::vector<Detection> allDetections;

    for (auto output : outputs.outputs) {
        auto detections = decodeOutput(output.second, output.first);
        allDetections.insert(allDetections.end(), detections.begin(), detections.end());
    }

    auto filtered = nms(allDetections, nms_threshold);

    return filtered;
//    rescale_boxes(filtered, inputSize, or)

}