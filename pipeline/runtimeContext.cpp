//
// Created by shiv vignesh on 1/3/26.
//

#include "runtimeContext.h"

RuntimeContext::RuntimeContext(const std::string &configPath) : yamlConfigLoader(configPath) {}

RuntimeContext::RuntimeContext(const YAMLConfigLoader config) : yamlConfigLoader(config) {}

bool RuntimeContext::hasQueue(const std::string& name) const {
    return queues_.find(name) != queues_.end();
}

std::vector<std::string> RuntimeContext::queueNames() const {
    std::vector<std::string> names;
    for (const auto& [name, info] : queues_) {
        names.push_back(name);
    }
    return names;
}

size_t RuntimeContext::queueCapacity(const std::string& name) const {
    auto it = queues_.find(name);
    if (it == queues_.end())
        throw std::runtime_error("Queue does not exist: " + name);
    return it->second.capacity;
}
