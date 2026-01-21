//
// Created by shiv vignesh on 1/11/26.
//

#ifndef PERCEPTION_CONFIGLOADER_H
#define PERCEPTION_CONFIGLOADER_H


#include <filesystem>
#include <yaml-cpp/yaml.h>

struct ReaderStageConfig {
    bool enabled = true;
    std::string source_type;
    std::string source_path;
    std::string lidar_source_path;
    std::string output_queue;
    float frame_rate_limit = 0.0;
    bool loop = false;
};

struct PreprocessStageConfig {
    bool enabled = true;
    std::string type;
    std::string input_queues;
    std::string output_queues;
    int target_width;
    int target_height;
    std::string lidar_map_type;
};

struct InferStageConfig {
    bool enabled = true;
    std::string input_queues;
    std::string output_queues;
    std::string model_path;
    std::string precision;
    std::string model_type;
};

struct PostProcessConfig {
    bool enabled = true;
    std::string input_queues;
    std::string output_queues;

    int num_classes;
    float confidence_threshold;
    float nms_threshold;

    std::unordered_map<std::string, int> strides;
    std::unordered_map<std::string, std::vector<std::vector<int>>> anchors;

};

struct QueueConfig {
    size_t capacity;
};

struct PipelineConfig {
    std::string name;
    std::string log_level;

    std::unordered_map<std::string, QueueConfig> queues;

    ReaderStageConfig readerStageConfig;
    PreprocessStageConfig preprocessStageConfig;
    InferStageConfig inferStageConfig;
    PostProcessConfig postProcessConfig;
};

class YAMLConfigLoader {
public:
    explicit YAMLConfigLoader(const std::string _configPath) : configPath(_configPath) {
        root = YAML::LoadFile(_configPath);
        parse(root);
    };

    void parse(const YAML::Node& root) {

        // Pipeline Section
        if (root["pipeline"]) {
            config_.name = root["pipeline"]["name"].as<std::string>("default");
            config_.log_level = root["pipeline"]["log_level"].as<std::string>("info");

        }
        // Queues
        if (root["queues"]) {
            parseQueues(root["queues"]);
        }
        //Stages
        if (root["stages"]) {
            if (root["stages"]["reader"]) {
                parseReader(root["stages"]["reader"]);
            }
            if (root["stages"]["preprocess"]) {
                parsePreprocess(root["stages"]["preprocess"]);
            }
            if (root["stages"]["inference"]) {
                parseInference(root["stages"]["inference"]);
            }
            if (root["stages"]["postprocess"]) {
                parsePostProcess(root["stages"]["postprocess"]);
            }
        }
    }

    void parseQueues(const YAML::Node& node) {
        for (const auto& queue : node) {
            std::string name = queue.first.as<std::string>();
            QueueConfig queueConfig;
            queueConfig.capacity = queue.second["capacity"].as<size_t>();
            queues[name] = queueConfig;  // Use actual name from YAML
        }
    }

    void parseReader(const YAML::Node& node) {
        config_.readerStageConfig.enabled = node["enable"].as<bool>(true);
        config_.readerStageConfig.source_type = node["source_type"].as<std::string>();
        if (config_.readerStageConfig.source_type == "multimodal")
            config_.readerStageConfig.lidar_source_path = node["lidar_source_path"].as<std::string>();
        config_.readerStageConfig.source_path = node["source_path"].as<std::string>();
        config_.readerStageConfig.output_queue = node["output_queue"].as<std::string>("reader_output");
        config_.readerStageConfig.frame_rate_limit = node["frame_rate_limit"].as<float>(0.0);
        config_.readerStageConfig.loop = node["loop"].as<bool>(false);
    }

    void parsePreprocess(const YAML::Node& node) {
        config_.preprocessStageConfig.enabled = node["enable"].as<bool>(true);
        config_.preprocessStageConfig.type = node["type"].as<std::string>();
        config_.preprocessStageConfig.input_queues = node["input_queue"].as<std::string>("reader_output");
        config_.preprocessStageConfig.output_queues = node["output_queue"].as<std::string>("preprocess_output");
        config_.preprocessStageConfig.lidar_map_type = node["lidar_map_type"].as<std::string>();

        config_.preprocessStageConfig.target_height = node["target_width"].as<int>();
        config_.preprocessStageConfig.target_width = node["target_height"].as<int>();
    }

    void parseInference(const YAML::Node& node) {
        config_.inferStageConfig.enabled = node["enable"].as<bool>(true);
        config_.inferStageConfig.input_queues = node["input_queue"].as<std::string>("preprocess_output");
        config_.inferStageConfig.output_queues = node["output_queue"].as<std::string>("inference_output");

        config_.inferStageConfig.model_path = node["model"]["path"].as<std::string>();
        config_.inferStageConfig.precision = node["model"]["precision"].as<std::string>();
        config_.inferStageConfig.model_type = node["model_type"].as<std::string>();
    }

    void parsePostProcess(const YAML::Node& node) {
        config_.postProcessConfig.enabled = node["enable"].as<bool>(true);
        config_.postProcessConfig.input_queues = node["input_queue"].as<std::string>("inference_output");
        config_.postProcessConfig.output_queues = node["output_queue"].as<std::string>("results_output");

        config_.postProcessConfig.num_classes = node["num_classes"].as<int>();
        config_.postProcessConfig.confidence_threshold = node["confidence_threshold"].as<float>();
        config_.postProcessConfig.nms_threshold = node["nms_threshold"].as<float>();

//        config_.postProcessConfig.strides = node["strides"].as<std::vector<int>>();
        config_.postProcessConfig.strides["scale_0"] = node["strides"]["scale_0"].as<int>();
        config_.postProcessConfig.strides["scale_1"] = node["strides"]["scale_1"].as<int>();
        config_.postProcessConfig.strides["scale_2"] = node["strides"]["scale_2"].as<int>();

        config_.postProcessConfig.anchors["scale_0"] = node["anchors"]["scale_0"].
                as<std::vector<std::vector<int>>>();
        config_.postProcessConfig.anchors["scale_1"] = node["anchors"]["scale_1"].
                as<std::vector<std::vector<int>>>();
        config_.postProcessConfig.anchors["scale_2"] = node["anchors"]["scale_2"].
                as<std::vector<std::vector<int>>>();
    }

    const PipelineConfig getPipelineConfig() const {return config_;}
    const std::unordered_map<std::string, QueueConfig> getQueues() const {return queues;}

private:
    std::string configPath;
    YAML::Node root;
    std::unordered_map<std::string, QueueConfig> queues;
    PipelineConfig config_;
};

#endif //PERCEPTION_CONFIGLOADER_H
