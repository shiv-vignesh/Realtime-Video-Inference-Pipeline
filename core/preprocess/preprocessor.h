//
// Created by shiv vignesh on 1/1/26.
//

#ifndef PERCEPTION_PREPROCESSOR_H
#define PERCEPTION_PREPROCESSOR_H

#include "../frame/imageFrame.h"

template <typename InputT, typename OutputT>
class Preprocessor {
    public:
        virtual ~Preprocessor() = default;
        virtual OutputT process(const InputT& frame) = 0;
};

class YoloPreprocessor : public Preprocessor<ImageFrame, ImageTensor> {
    public:
        YoloPreprocessor(int h, int w) : resize_h(h), resize_w(w) {};
        ImageTensor process(const ImageFrame& frame) override;

    private:
        int resize_h, resize_w;
};

class MultiModalPreprocessor : public Preprocessor<MultiModalFrame, MultiModalTensor> {

    struct BEVBoundary {
        float minX, maxX;
        float minY, maxY;
        float minZ, maxZ;
    };

    public:
        MultiModalPreprocessor(int h, int w, std::string _lidar_map_type) : resize_h(h), resize_w(w),
                                        lidar_map_type(_lidar_map_type) {
            bevBoundary.minX = 0.0f;
            bevBoundary.maxX = 50.0f;
            bevBoundary.minY = -25.0f;
            bevBoundary.maxY = 25.0f;
            bevBoundary.minZ = -2.73f;
            bevBoundary.maxZ = 1.27f;
        };

        MultiModalTensor process(const MultiModalFrame& frame) override;
    private:
        int resize_h, resize_w;
        std::string lidar_map_type;
        BEVBoundary bevBoundary;

        void resizeImage(const ImageFrame& frame, ImageTensor& image);
        void createDepthMap(const LidarPointCloud& pointCloud, ImageFrame& depthMapFrame,
                                    int original_w, int original_h);

        void createBEVMap(const LidarPointCloud& pointCloud, ImageTensor& bevMapTensor);
};


#endif //PERCEPTION_PREPROCESSOR_H
