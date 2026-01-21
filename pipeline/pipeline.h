//
// Created by shiv vignesh on 1/1/26.
//

#ifndef PERCEPTION_PIPELINE_H
#define PERCEPTION_PIPELINE_H

#include <string>

#include "runtimeContext.h"
#include "stage.h"
#include "logger.h"


class Pipeline {

    public:
       explicit Pipeline(std::string& configPath);

       void build();  // Create stages and queues from config
       void start();  // Spawn threads, call init() then run()
       void stop();   // Signal shutdown, join threads

    private:
        RuntimeContext ctx_;

        //Stage Storage
        std::unique_ptr<Stage> readerStage;
        std::unique_ptr<Stage> preprocessStage;
        std::unique_ptr<Stage> inferStage;
        std::unique_ptr<Stage> postProcessStage;
        // std::unique_ptr<InferStage> infer_;

        // Thread Management
        std::vector<std::thread> threads_;

        void buildQueues();
        void buildStages();

};


#endif //PERCEPTION_PIPELINE_H
