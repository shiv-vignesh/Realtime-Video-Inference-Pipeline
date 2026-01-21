//
// Created by shiv vignesh on 1/3/26.
//

#ifndef PERCEPTION_RUNTIMECONTEXT_H
#define PERCEPTION_RUNTIMECONTEXT_H

#include <string>
#include <unordered_map>
#include <any>
#include <typeindex>
#include <atomic>
#include <stdexcept>
#include <memory>
#include <mutex>
#include <vector>

#include "configLoader.h"
#include "spscQueue.h"


struct QueueInfo {
    std::any queue;
    std::type_index elementType;
    size_t capacity;
    std::string name;

    template<typename T>
    QueueInfo(std::shared_ptr<SPSCQueue<T>> q, const std::string& _name, size_t cap) :
        queue(q),
        elementType(typeid(T)),
        capacity(cap),
        name(_name) {}
};

class RuntimeContext {
// RuntimeContext should be a service locator / shared state container - it provides:
//  - Queue access (you have this)
//  - Config access
//  - Optionally: shared resources (thread pool, metrics, shutdown signals)
    public:
        //Queue Related
        explicit RuntimeContext(const std::string& configPath);
        explicit RuntimeContext(const YAMLConfigLoader config);
        ~RuntimeContext() = default;

        template<typename T>
        SPSCQueue<T>* getQueue(const std::string& name) {
            auto it = queues_.find(name);
            if (it == queues_.end())
                throw std::runtime_error("Queue does not exist: " + name);

            QueueInfo& info = it->second;
            if (info.elementType != typeid(T))
                throw std::runtime_error("Queue type mismatch for: " + info.name);

            return std::any_cast<std::shared_ptr<SPSCQueue<T>>&>(info.queue).get();
        }

        template<typename T>
        SPSCQueue<T>* createQueue(const std::string& name, size_t capacity) {
            if (queues_.find(name) != queues_.end()) {
                throw std::runtime_error("Queue already exists: " + name);
            }

            auto queue = std::make_shared<SPSCQueue<T>>(capacity);
            SPSCQueue<T>* rawptr = queue.get();
            queues_.emplace(name, QueueInfo(queue, name, capacity));

            return rawptr;
        }

        bool hasQueue(const std::string& name) const;
        std::vector<std::string> queueNames() const;

        size_t queueCapacity(const std::string& name) const;

        const YAMLConfigLoader& config() const { return yamlConfigLoader; }

        // Global shutdown signal (all stages check this)
        void requestShutdown() {
            shutdownRequested_.store(true, std::memory_order_release);
        }

        bool shutdownRequested() const {
            return shutdownRequested_.load(std::memory_order_acquire);
        }

    private:
        std::unordered_map<std::string, QueueInfo> queues_;
        mutable std::mutex queueMutex_;
        YAMLConfigLoader yamlConfigLoader;
        std::atomic<bool> shutdownRequested_{false};


};


#endif //PERCEPTION_RUNTIMECONTEXT_H
