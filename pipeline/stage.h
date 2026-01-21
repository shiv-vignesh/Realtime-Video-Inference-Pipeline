//
// Created by shiv vignesh on 1/3/26.
//

#ifndef PERCEPTION_STAGE_H
#define PERCEPTION_STAGE_H

#include <string>
#include <atomic>
#include <torch/torch.h>
#include <torch/script.h>

#include "runtimeContext.h"
#include "frameSource.h"
#include "spscQueue.h"
#include "preprocess/preprocessor.h"
#include "frame/imageFrame.h"
#include "postprocess/postProcess.h"
#include "logger.h"


class Stage {
    public:
        explicit Stage(std::string name);
        virtual ~Stage() = default;

        // Lifecycle - called by Scheduler
        virtual void init(RuntimeContext& ctx) = 0;
        virtual void run(RuntimeContext& ctx) = 0;
        virtual void shutdown() = 0;

        // Control

        void requestStop();
        bool shouldStop() const;

        // Identity
        const std::string& name() const;

    private:
        std::string name_;
        std::atomic<bool> stopRequested_{false};
};

template <typename T>
class ReaderStage : public Stage {
public:

    explicit ReaderStage(std::unique_ptr<FrameSource<T>> source);

    void init(RuntimeContext& ctx) override;
    void run(RuntimeContext& ctx) override;
    void shutdown() override;

    void setOutputQueue(const std::string& name);
    void setFrameRateLimit(double fps);

private:
    std::unique_ptr<FrameSource<T>> source_;
    SPSCQueue<T>* outputQueue_{nullptr}; // from runtimeContext

    std::string outputQueueName_{"reader_output"};
    bool looping_{false};
    double frameRateLimit_{0.0};

    // Internal state
    std::chrono::steady_clock::time_point lastFrameTime_;
    // Helpers
    void throttle();  // Enforce frame rate limit
    bool tryWrite(T&& frame);  // Write with backpressure handling

};

template <typename T>
ReaderStage<T>::ReaderStage(std::unique_ptr<FrameSource<T>> source) : Stage("reader"),
                                                                      source_(std::move(source)) {}

template <typename T>
void ReaderStage<T>::setOutputQueue(const std::string &name) {
    outputQueueName_= name;
}

template <typename T>
void ReaderStage<T>::setFrameRateLimit(double fps) {
    frameRateLimit_ = fps;
}

template <typename T>
void ReaderStage<T>::init(RuntimeContext &ctx) {

    if (!source_) {
        LOG_ERROR("ReaderStage: no frame source provided");
        throw std::runtime_error("ReaderStage: no frame source provided");
    }

    LOG_DEBUG("ReaderStage::init - OutputQueueName: " << outputQueueName_);
    outputQueue_ = ctx.getQueue<T>(outputQueueName_);

    if (!outputQueue_) {
        LOG_ERROR("ReaderStage: output queue not found: " + outputQueueName_);
        throw std::runtime_error("ReaderStage: output queue not found: " + outputQueueName_);
    }

    lastFrameTime_ = std::chrono::steady_clock::now();
    LOG_DEBUG("ReaderStage::init complete");
}

template <typename T>
bool ReaderStage<T>::tryWrite(T &&frame) {
    // Spin-wait if queue is full, but check for stop signal

    while (outputQueue_->full()) {
//        if (shouldStop()) {
//            return false;
//        }
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    return outputQueue_->writeToQueue(std::move(frame));
}

template <typename T>
void ReaderStage<T>::run(RuntimeContext &ctx) {
    LOG_DEBUG("ReaderStage::run started");
    lastFrameTime_ = std::chrono::steady_clock::now();

    uint64_t frameCount = 0;
    while (!shouldStop()) {
        T frame;
        bool gotFrame = source_->next(frame);

        if (!gotFrame) {
            LOG_DEBUG("ReaderStage: End of source reached after " << frameCount << " frames");
            break;
        }

        frameCount++;
        if (frameCount % 100 == 0) {
            LOG_DEBUG("ReaderStage: Read " << frameCount << " frames");
        }

        if (!tryWrite(std::move(frame))) {
            LOG_DEBUG("ReaderStage: tryWrite failed, stopping");
            break; // Stop requested during write
        }
        throttle();
    }
    LOG_DEBUG("ReaderStage::run finished - Total frames: " << frameCount);
}

template <typename T>
void ReaderStage<T>::shutdown() {
    LOG_DEBUG("ReaderStage::shutdown called");
    requestStop();
    source_.reset(); //delete frameSource object and make source pointer to nullptr
}

template <typename T>
void ReaderStage<T>::throttle() {
    //enforce frame rate limit
//    - If frameRateLimit_ is 0 or negative, no throttling
//    - Calculate how long each frame should take (e.g., 30 fps = 33.3ms per frame)
//    - If we're ahead of schedule, sleep until target time
//           - Update lastFrameTime_ for next iteration

    if (frameRateLimit_ <= 0.0) {
        return;  // No throttling
    }

    auto now = std::chrono::steady_clock::now();
    auto frameDuration = std::chrono::duration<double>(1.0/frameRateLimit_);
    auto targetTime = lastFrameTime_ + std::chrono::duration_cast<std::chrono::steady_clock::duration>(frameDuration);

    if (now < targetTime) {
        std::this_thread::sleep_until(targetTime);
    }

    lastFrameTime_ = std::chrono::steady_clock::now();

}

template <typename InputT, typename OutputT>
class PreprocessStage : public Stage {
public:
    explicit PreprocessStage(std::unique_ptr<Preprocessor<InputT, OutputT>> preprocessor);

    void init(RuntimeContext& ctx) override;
    void run(RuntimeContext& ctx) override;
    void shutdown() override;

    void setInputQueue(const std::string& name);
    void setOutputQueue(const std::string& name);

private:
    std::unique_ptr<Preprocessor<InputT, OutputT>> preprocessor_;

    SPSCQueue<InputT>* inputQueue_{nullptr};
    SPSCQueue<OutputT>* outputQueue_{nullptr};

    std::string inputQueueName_{"reader_output"};
    std::string outputQueueName_{"preprocess_output"};

    // Helpers
    bool tryRead(InputT& frame);
    bool tryWrite(OutputT&& tensor);

};

// --- PreprocessStage ---
template <typename InputT, typename OutputT>
PreprocessStage<InputT, OutputT>::PreprocessStage(std::unique_ptr<Preprocessor<InputT, OutputT>> preprocessor) : Stage("preprocessor"),
                                                                                                preprocessor_(std::move(preprocessor)) {}

template <typename InputT, typename OutputT>
void PreprocessStage<InputT, OutputT>::setInputQueue(const std::string &name) {
    inputQueueName_ = name;
}

template <typename InputT, typename OutputT>
void PreprocessStage<InputT, OutputT>::setOutputQueue(const std::string &name) {
    outputQueueName_ = name;
}

template <typename InputT, typename OutputT>
void PreprocessStage<InputT, OutputT>::init(RuntimeContext &ctx) {
    LOG_DEBUG("PreprocessStage::init called");

    if (!preprocessor_) {
        LOG_ERROR("Preprocessor Stage: no preprocessor type provided");
        throw std::runtime_error("Preprocessor Stage: no preprocessor type provided");
    }

    LOG_DEBUG("PreprocessStage: InputQueue=" << inputQueueName_);
    inputQueue_ = ctx.getQueue<InputT>(inputQueueName_);
    LOG_DEBUG("PreprocessStage: OutputQueue=" << outputQueueName_);
    outputQueue_ = ctx.getQueue<OutputT>(outputQueueName_);

    if (!outputQueue_) {
        LOG_ERROR("PreprocessStage: output queue not found: " + outputQueueName_);
        throw std::runtime_error("PreprocessStage: output queue not found: " + outputQueueName_);
    }

    if (!inputQueue_) {
        LOG_ERROR("PreprocessStage: input queue not found: " + inputQueueName_);
        throw std::runtime_error("PreprocessStage: input queue not found: " + inputQueueName_);
    }

    LOG_DEBUG("PreprocessStage::init complete");
}

template <typename InputT, typename OutputT>
bool PreprocessStage<InputT, OutputT>::tryRead(InputT &frame) {
//    while (!shouldStop()) {
    while (true) {
        auto result = inputQueue_->readFromQueue();
        if (result.has_value()) {
            frame = std::move(*result);
            return true;
        }
        // Only exit when stop requested AND queue is empty
        if (shouldStop()) {
            return false;
        }
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    return false;
}

template <typename InputT, typename OutputT>
bool PreprocessStage<InputT, OutputT>::tryWrite(OutputT &&tensor) {
    while (outputQueue_->full()) {
//        if (shouldStop()) {
//            return false;
//        }
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    return outputQueue_->writeToQueue(std::move(tensor));
}

template <typename InputT, typename OutputT>
void PreprocessStage<InputT, OutputT>::run(RuntimeContext &ctx) {
    LOG_DEBUG("PreprocessStage::run started");
    uint64_t frameCount = 0;

//    while (!shouldStop()) {
    while (true) {
        InputT frame;
        if (!tryRead(frame)) {
            LOG_DEBUG("PreprocessStage: tryRead failed or stopped after " << frameCount << " frames");
            break;
        }

        OutputT image_tensor = preprocessor_->process(frame);
        frameCount++;

        if (frameCount % 100 == 0) {
            LOG_DEBUG("PreprocessStage: Processed " << frameCount << " frames");
        }

        if (!tryWrite(std::move(image_tensor))) {
            LOG_DEBUG("PreprocessStage: tryWrite failed, stopping");
            break; // Stop requested during write
        }
    }
    LOG_DEBUG("PreprocessStage::run finished - Total frames processed: " << frameCount);
}

template <typename InputT, typename OutputT>
void PreprocessStage<InputT, OutputT>::shutdown() {
    LOG_DEBUG("PreprocessStage::shutdown called");
    requestStop();
    preprocessor_.reset();
}

template <typename InputT, typename OutputT>
class InferStage : public Stage {

    private:
        torch::jit::script::Module model;

        SPSCQueue<InputT>* inputQueue_{nullptr};
        SPSCQueue<OutputT>* outputQueue_{nullptr};

        std::string inputQueueName_{"preprocessor_output"};
        std::string outputQueueName_{"model_output"};

        bool tryRead(InputT& modelInput);
        bool tryWrite(OutputT&& modelOutput);

        std::vector<torch::jit::IValue> buildModelInputs(const InputT& input);
        OutputT postProcess(torch::jit::IValue& rawOutput, const InputT& input);

    public:
        explicit InferStage(std::string model_path);

        void setInputQueue(const std::string& name);
        void setOutputQueue(const std::string& name);

        void init(RuntimeContext &ctx) override;
        void run(RuntimeContext &ctx) override;
        void shutdown() override;
};

template <typename InputT, typename OutputT>
InferStage<InputT, OutputT>::InferStage(std::string model_path) : Stage("inferenceStage") {
    if (!model_path.empty() &&
        std::filesystem::exists(model_path) &&
        std::filesystem::is_regular_file(model_path)) {

        model = torch::jit::load(model_path);
        model.eval();
    } else {
        throw std::runtime_error("Invalid Model Path");
    }
}

template <typename InputT, typename OutputT>
void InferStage<InputT, OutputT>::setInputQueue(const std::string &name) {
    inputQueueName_ = name;
}

template <typename InputT, typename OutputT>
void InferStage<InputT, OutputT>::setOutputQueue(const std::string &name) {
    outputQueueName_ = name;
}

template <typename InputT, typename OutputT>
void InferStage<InputT, OutputT>::init(RuntimeContext &ctx) {
    LOG_DEBUG("InferStage::init called");

    LOG_DEBUG("InferStage: InputQueue=" << inputQueueName_);
    inputQueue_ = ctx.getQueue<InputT>(inputQueueName_);
    LOG_DEBUG("InferStage: OutputQueue="<<outputQueueName_);
    outputQueue_ = ctx.getQueue<OutputT>(outputQueueName_);

    if(!inputQueue_) {
        LOG_ERROR("InferStage: input queue not found: " + inputQueueName_);
        throw std::runtime_error("InferStage: input queue not found: " + inputQueueName_);
    }

    if(!outputQueue_) {
        LOG_ERROR("InferStage: input queue not found: " + outputQueueName_);
        throw std::runtime_error("InferStage: input queue not found: " + outputQueueName_);
    }

    LOG_DEBUG("InferStage:::init complete");
}

template <typename InputT, typename OutputT>
bool InferStage<InputT, OutputT>::tryRead(InputT &modelInput) {
//    while (!shouldStop()) {
    while (true) {
        auto result = inputQueue_->readFromQueue();
        if (result.has_value()) {
            modelInput = std::move(*result);
            return true;
        }
        // Only exit when stop requested AND queue is empty
        if (shouldStop()) {
            return false;
        }
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    return false;
}

template <typename InputT, typename OutputT>
bool InferStage<InputT, OutputT>::tryWrite(OutputT&& modelOutput) {
    while (outputQueue_->full()) {
//        if (shouldStop()) {
//            return false;
//        }
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    return outputQueue_->writeToQueue(std::move(modelOutput));
}

template <typename InputT, typename OutputT>
std::vector<torch::jit::IValue> InferStage<InputT, OutputT>::buildModelInputs(const InputT &input) {

    std::vector<torch::jit::IValue> model_inputs;

    if constexpr (std::is_same_v<InputT, ImageTensor>) {
        model_inputs.push_back(input.data);
        LOG_DEBUG("ImageTensor Shape: " << input.data.sizes());
    } else if constexpr (std::is_same_v<InputT, MultiModalTensor>) {

        auto& img = input.imageTensor->data;
        auto& lidar = input.lidarMapTensor->data;

        // Debug: print tensor stats
        LOG_DEBUG("Image tensor - shape: " << img.sizes()
                                           << " min: " << img.min().template item<float>()
                                           << " max: " << img.max().template item<float>()
                                           << " mean: " << img.mean().template item<float>());

        LOG_DEBUG("Lidar tensor - shape: " << lidar.sizes()
                                           << " min: " << lidar.min().template item<float>()
                                           << " max: " << lidar.max().template item<float>()
                                           << " mean: " << lidar.mean().template item<float>());

        model_inputs.push_back(img);
        model_inputs.push_back(lidar);

//        model_inputs.push_back(input.imageTensor->data);
//        model_inputs.push_back(input.lidarMapTensor->data);
        LOG_DEBUG("ImageTensor Shape: " << input.imageTensor->data.sizes() <<
                  "depthMapTensor Shape: " << input.lidarMapTensor->data.sizes());
    } else {
        static_assert(sizeof(InputT) == 0, "Unsupported InputT");
    }
    return model_inputs;
}

template <typename InputT, typename OutputT>
OutputT InferStage<InputT, OutputT>::postProcess(torch::jit::IValue& rawOutput,
                                                 const InputT& input) {

    auto tuple = rawOutput.toTuple();
    torch::Tensor scale1 = tuple->elements()[0].toTensor();
    torch::Tensor scale2 = tuple->elements()[1].toTensor();
    torch::Tensor scale3 = tuple->elements()[2].toTensor();

    LOG_DEBUG("Output 0 shape: " << scale1.sizes());  // e.g., [1, 3, 76, 76, 8]
    LOG_DEBUG("Output 1 shape: " << scale2.sizes());  // e.g., [1, 3, 38, 38, 8]
    LOG_DEBUG("Output 2 shape: " << scale3.sizes());  // e.g., [1, 3, 19, 19, 8]

    OutputT modelOutputs;
    if constexpr (std::is_same_v<OutputT, ModelOutput>) {
        // Keys must match config.yaml strides/anchors keys (scale_0, scale_1, scale_2)
        modelOutputs.outputs["scale_0"] = scale1;  // 19x19, stride 32
        modelOutputs.outputs["scale_1"] = scale2;  // 38x38, stride 16
        modelOutputs.outputs["scale_2"] = scale3;  // 76x76, stride 8
        modelOutputs.timestamp = input.timestamp;

    } else {
        static_assert(sizeof(OutputT) == 0, "Unsupported OutputT");
    }

    return modelOutputs;
}

template <typename InputT, typename OutputT>
void InferStage<InputT, OutputT>::run(RuntimeContext &ctx) {
    LOG_DEBUG("InferStage::run started");
    uint64_t frameCount = 0;

//    while (!shouldStop()) {
    while (true) {
//        auto result = inputQueue_->readFromQueue();
        InputT frame;
        if (!tryRead(frame)) {
            LOG_DEBUG("InferStage: tryRead failed or stopped after " << frameCount << " frames");
            break;
        }

        auto modelInputs = buildModelInputs(frame);
        auto rawOutputs = model.forward(modelInputs);
        auto modelOutputs = postProcess(rawOutputs, frame);
        frameCount++;

        if (frameCount % 100 == 0) {
            LOG_DEBUG("InferStage: Processed " << frameCount << " frames");
        }

        if (!tryWrite(std::move(modelOutputs))) {
            LOG_DEBUG("InferStage: tryWrite failed, stopping");
            break; // Stop requested during write
        }
    }
    LOG_DEBUG("InferStage::run finished - Total frames processed: " << frameCount);
}

template <typename InputT, typename OutputT>
void InferStage<InputT, OutputT>::shutdown() {
    LOG_DEBUG("InferStage::shutdown called");
    requestStop();
}

template <typename InputT, typename OutputT>
class PostProcessStage : public Stage {

    private:
        std::unique_ptr<PostProcess> postProcess;
        int inputSize;

        SPSCQueue<InputT>* inputQueue_{nullptr};
        SPSCQueue<OutputT>* outputQueue_{nullptr};

        std::string inputQueueName_{"model_output"};

        bool tryRead(InputT& modelOutput);
        bool tryWrite(OutputT&& result);

    public:
        explicit PostProcessStage(std::unique_ptr<PostProcess> _postProcess,
                                  int _inputSize) :
            Stage("PostProcessStage"),
            postProcess(std::move(_postProcess)),
            inputSize(_inputSize)  {};

        void setInputQueue(const std::string& name);
//        void setOutputQueue(const std::string& name);

        void init(RuntimeContext &ctx) override;
        void run(RuntimeContext &ctx) override;
        void shutdown() override;

    };

template <typename InputT, typename OutputT>
void PostProcessStage<InputT, OutputT>::setInputQueue(const std::string &name) {
    inputQueueName_ = name;
}

template <typename InputT, typename OutputT>
void PostProcessStage<InputT, OutputT>::init(RuntimeContext& ctx) {

    LOG_DEBUG("PostProcessStage::init called");

    LOG_DEBUG("PostProcessStage: InputQueue=" << inputQueueName_);
    inputQueue_ = ctx.getQueue<InputT>(inputQueueName_);

    if(!inputQueue_) {
        LOG_ERROR("PostProcessStage: input queue not found: " + inputQueueName_);
        throw std::runtime_error("PostProcessStage: input queue not found: " + inputQueueName_);
    }
    LOG_DEBUG("PostProcessStage:::init complete");
}

template <typename InputT, typename OutputT>
bool PostProcessStage<InputT, OutputT>::tryRead(InputT &modelOutput) {
//    while (!shouldStop()) {
    while (true) {
        auto result = inputQueue_->readFromQueue();
        if (result.has_value()) {
            modelOutput = std::move(*result);
            return true;
        }
        // Only exit when stop requested AND queue is empty
        if (shouldStop()) {
            return false;
        }
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    return false;
}

template <typename InputT, typename OutputT>
void PostProcessStage<InputT, OutputT>::run(RuntimeContext &ctx) {
    LOG_DEBUG("PostProcessStage::run started");
    uint64_t frameCount = 0;
    uint64_t totalDetections = 0;

    auto pipelineStart = std::chrono::high_resolution_clock::now();

//    while (!shouldStop()) {
    while(true) {
        InputT modelOutput;
        if (!tryRead(modelOutput)) {
            LOG_DEBUG("PostProcessStage: tryRead failed or stopped after " << frameCount << " frames");
            break;
        }
        if constexpr (std::is_same_v<InputT, ModelOutput>) {
            auto results = postProcess->postProcess(
                    modelOutput, inputSize
                    );

            LOG_DEBUG("PostProcessStage: FrameCount " << frameCount << " Results " << results.size());

            totalDetections += results.size();
            frameCount++;
            if (frameCount % 100 == 0) {
                LOG_DEBUG("PostProcessStage: Processed " << frameCount << " frames");
            }
        } else {
            //TODO,
            std::runtime_error("Unsupported type: ");
        }
    }
    auto pipelineEnd = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(pipelineEnd - pipelineStart);
    double fps = (frameCount > 0) ? (frameCount * 1000.0 / duration.count()) : 0.0;

    LOG_INFO("========== C++ PIPELINE BENCHMARK ==========");
    LOG_INFO("Total frames processed: " << frameCount);
    LOG_INFO("Total detections: " << totalDetections);
    LOG_INFO("Total time: " << duration.count() << " ms");
    LOG_INFO("Average FPS: " << fps);
    LOG_INFO("Avg time per frame: " << (frameCount > 0 ? duration.count() / frameCount : 0) << " ms");
    LOG_INFO("=============================================");

    LOG_DEBUG("PostProcessStage::run finished - Total frames processed: " << frameCount);
}

template <typename InputT, typename OutputT>
void PostProcessStage<InputT, OutputT>::shutdown() {
    LOG_DEBUG("PostProcessStage::shutdown called");
    requestStop();
}

#endif //PERCEPTION_STAGE_H
