//
// Created by shiv vignesh on 1/1/26.
//

#include "pipeline.h"

Pipeline::Pipeline(std::string &configPath) : ctx_(configPath) {};

void Pipeline::build() {

    buildQueues();
    buildStages();
}

void Pipeline::buildQueues() {
    LOG_DEBUG("Creating Queues");
    auto& config = ctx_.config();
    auto& cfg = config.getPipelineConfig();

    for (auto& queue : config.getQueues()) {
        auto& name = queue.first;
        auto& queueConfig = queue.second;

        LOG_DEBUG("Creating queue: " << name << " with capacity: " << queueConfig.capacity);

        if (name == "reader_output") {
            if (cfg.readerStageConfig.source_type == "images") {
                ctx_.createQueue<ImageFrame>(name, queueConfig.capacity);
            } else if (cfg.readerStageConfig.source_type == "video") {
                ctx_.createQueue<ImageFrame>(name, queueConfig.capacity);
            } else if (cfg.readerStageConfig.source_type == "multimodal") {
                ctx_.createQueue<MultiModalFrame>(name, queueConfig.capacity);
            } else {
                throw std::runtime_error("Not Implemented Source Type: " +
                    cfg.readerStageConfig.source_type);
            }
        } else if (name == "preprocess_output") {
            if (cfg.preprocessStageConfig.type == "yoloPreprocessor") {
                ctx_.createQueue<ImageTensor>(name, queueConfig.capacity);
            } else if (cfg.preprocessStageConfig.type == "multiModalPreprocessor") {
                ctx_.createQueue<MultiModalTensor>(name, queueConfig.capacity);
            } else {
                throw std::runtime_error("Not Implemented Preprocessor Type: " +
                                         cfg.preprocessStageConfig.type);
            }
        } else if (name == "inference_output") {
            ctx_.createQueue<ModelOutput>(name, queueConfig.capacity);
        } else if (name == "results_output") {
            //TODO
        }
    }
}

void Pipeline::buildStages() {
    auto& cfg = ctx_.config().getPipelineConfig();

    LOG_DEBUG("Building Stages");

    // Reader
    if (cfg.readerStageConfig.enabled) {

        LOG_DEBUG("Creating Reader Stage - Source Type: " << cfg.readerStageConfig.source_type
        << " Source Path: " << cfg.readerStageConfig.source_path);

        if (cfg.readerStageConfig.source_type == "video") {
            auto source = std::make_unique<OpenCVVideoSource>(cfg.readerStageConfig.source_path);
            auto reader = std::make_unique<ReaderStage<ImageFrame>>(std::move(source));

            reader->setOutputQueue(cfg.readerStageConfig.output_queue);
            reader->setFrameRateLimit(cfg.readerStageConfig.frame_rate_limit);
            readerStage = std::move(reader);

        } else if (cfg.readerStageConfig.source_type == "images") {
            auto source = std::make_unique<ImageSource>(cfg.readerStageConfig.source_path);
            auto reader = std::make_unique<ReaderStage<ImageFrame>>(std::move(source));

            reader->setOutputQueue(cfg.readerStageConfig.output_queue);
            reader->setFrameRateLimit(cfg.readerStageConfig.frame_rate_limit);
            readerStage = std::move(reader);

        } else if (cfg.readerStageConfig.source_type == "multimodal") {
            auto source = std::make_unique<MultiModalSource>(
                        cfg.readerStageConfig.source_path,
                        cfg.readerStageConfig.lidar_source_path
                    );
            auto reader = std::make_unique<ReaderStage<MultiModalFrame>>(std::move(source));

            reader->setOutputQueue(cfg.readerStageConfig.output_queue);
            reader->setFrameRateLimit(cfg.readerStageConfig.frame_rate_limit);
            readerStage = std::move(reader);
        }

        LOG_DEBUG("ReaderStage created successfully");
    }

    if (cfg.preprocessStageConfig.enabled) {
        LOG_DEBUG("Creating Preprocess Stage - Type: " << cfg.preprocessStageConfig.type
                          << " Target Image Size: " << cfg.preprocessStageConfig.target_width << "x" << cfg.preprocessStageConfig.target_height);

        if (cfg.preprocessStageConfig.type == "yoloPreprocessor") {
            auto yoloPreprocessor = std::make_unique<YoloPreprocessor>(
                    cfg.preprocessStageConfig.target_width,
                    cfg.preprocessStageConfig.target_height
                    );
            auto stage = std::make_unique<PreprocessStage<ImageFrame, ImageTensor>>(
                    std::move(yoloPreprocessor)
                    );

            stage->setInputQueue(cfg.preprocessStageConfig.input_queues);
            stage->setOutputQueue(cfg.preprocessStageConfig.output_queues);
            preprocessStage = std::move(stage);
        } else if (cfg.preprocessStageConfig.type == "multiModalPreprocessor") {
            auto multiModalPreprocessor = std::make_unique<MultiModalPreprocessor>(
                    cfg.preprocessStageConfig.target_width,
                    cfg.preprocessStageConfig.target_height,
                    cfg.preprocessStageConfig.lidar_map_type
                    );
            auto stage = std::make_unique<PreprocessStage<MultiModalFrame, MultiModalTensor>>(
                    std::move(multiModalPreprocessor)
                    );

            stage->setInputQueue(cfg.preprocessStageConfig.input_queues);
            stage->setOutputQueue(cfg.preprocessStageConfig.output_queues);
            preprocessStage = std::move(stage);
        }
        LOG_DEBUG("PreprocessStage created successfully");
    }

    if (cfg.inferStageConfig.enabled) {
        LOG_DEBUG("Creating InferenceStage - Type: " << cfg.inferStageConfig.model_type
                    << "precision: " << cfg.inferStageConfig.precision);

        if (cfg.readerStageConfig.source_type == "multimodal") {

            auto stage = std::make_unique<InferStage<MultiModalTensor, ModelOutput>>(
                        cfg.inferStageConfig.model_path);

            stage->setInputQueue(cfg.inferStageConfig.input_queues);
            stage->setOutputQueue(cfg.inferStageConfig.output_queues);
            inferStage = std::move(stage);

        } else if (cfg.readerStageConfig.source_type == "images" ||
                    cfg.readerStageConfig.source_type == "video") {

            auto stage = std::make_unique<InferStage<ImageTensor, ModelOutput>>(
                        cfg.inferStageConfig.model_path);

            stage->setInputQueue(cfg.inferStageConfig.input_queues);
            stage->setOutputQueue(cfg.inferStageConfig.output_queues);
            inferStage = std::move(stage);
        }
        LOG_DEBUG("InferenceStage created successfully");
    }

    if (cfg.postProcessConfig.enabled) {
        LOG_DEBUG("Creating PostProcessStage - NumClasses: " << cfg.postProcessConfig.num_classes
                                                     << "Conf Threshold: " << cfg.postProcessConfig.confidence_threshold
                                                     << "NMS Threshold: " << cfg.postProcessConfig.nms_threshold);

        auto postProcess = std::make_unique<PostProcess>(
                cfg.postProcessConfig.num_classes,
                cfg.postProcessConfig.confidence_threshold,
                cfg.postProcessConfig.nms_threshold,
                cfg.postProcessConfig.strides, cfg.postProcessConfig.anchors
                );

        auto stage = std::make_unique<PostProcessStage<ModelOutput, Detection>>(
                std::move(postProcess),
                cfg.preprocessStageConfig.target_height
                );

        stage->setInputQueue(cfg.postProcessConfig.input_queues);
        postProcessStage = std::move(stage);

        LOG_DEBUG("PostProcessStage created successfully");
    }
}

void Pipeline::start() {
    LOG_DEBUG("Initializing stages...");

    readerStage->init(ctx_);
    LOG_DEBUG("ReaderStage initialized");
    preprocessStage->init(ctx_);
    LOG_DEBUG("PreprocessStage initialized");
    inferStage->init(ctx_);
    LOG_DEBUG("InferenceStage initialized");
    postProcessStage->init(ctx_);
    LOG_DEBUG("PostProcessStage initialized");

    LOG_DEBUG("Spawning stage threads...");
    threads_.emplace_back([this]() {readerStage->run(ctx_);});
    threads_.emplace_back([this]() {preprocessStage->run(ctx_);});
    threads_.emplace_back([this]() {inferStage->run(ctx_);});
    threads_.emplace_back([this]() {postProcessStage->run(ctx_);});
    LOG_DEBUG("Pipeline started - " << threads_.size() << " threads running");
}

void Pipeline::stop() {
    LOG_DEBUG("Pipeline stop requested");
    ctx_.requestShutdown();

    // Phase 1: Stop reader and wait for it to finish
//    readerStage->requestStop();
    if (threads_[0].joinable()) threads_[0].join();

    // Phase 2: Stop preprocess (it will drain reader_output first)
    preprocessStage->requestStop();
    if (threads_[1].joinable()) threads_[1].join();

    // Phase 3: Stop inference (it will drain preprocess_output first)
    inferStage->requestStop();
    if (threads_[2].joinable()) threads_[2].join();

    // Phase 4: Stop postprocess (it will drain inference_output first)
    postProcessStage->requestStop();
    if (threads_[3].joinable()) threads_[3].join();

//    LOG_DEBUG("Stop signals sent to all stages");
//
//    LOG_DEBUG("Waiting for threads to join...");
//    for (auto& t : threads_) {
//        if (t.joinable()) t.join();
//    }
    LOG_DEBUG("All threads joined");

    readerStage->shutdown();
    LOG_DEBUG("ReaderStage shutdown complete");
    preprocessStage->shutdown();
    LOG_DEBUG("PreprocessStage shutdown complete");
    inferStage->shutdown();
    LOG_DEBUG("InferenceStage shutdown complete");
    postProcessStage->shutdown();
    LOG_DEBUG("PostProcessStage shutdown complete");

    LOG_DEBUG("Pipeline stopped gracefully");
}