//
// Created by shiv vignesh on 1/12/26.
//

#include "pipeline/pipeline.h"

int main() {
    std::string config_path = "/Users/shivvignesh/Documents/PersonalProjects/Programming-Concepts/realtime-video-inference-cpp/config/config.yaml";

    Pipeline pipeline(config_path);

    pipeline.build();
    pipeline.start();

    // Wait for pipeline to complete (adjust timeout as needed)
    std::this_thread::sleep_for(std::chrono::seconds(30));

    pipeline.stop();

    return 0;
}