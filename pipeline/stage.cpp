//
// Created by shiv vignesh on 1/3/26.
//

#include <thread>

#include "stage.h"
#include "logger.h"

Stage::Stage(std::string name) : name_(std::move(name)) {}

void Stage::requestStop() {
    stopRequested_.store(true, std::memory_order::memory_order_release);
}

bool Stage::shouldStop() const {
    return stopRequested_.load(std::memory_order::memory_order_acquire);
}

const std::string &Stage::name() const {
    return name_;
}


