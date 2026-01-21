#ifndef SPSC_QUEUE_H
#define SPSC_QUEUE_H

#include "atomic"
#include "vector"
#include "optional"

template<typename T> class SPSCQueue {

    private:

        std::vector<T> _buffer;
        const size_t _capacity;

        std::atomic<size_t> head;
        std::atomic<size_t> tail;

    public:
        SPSCQueue() = default;
        SPSCQueue(size_t capacity) : _buffer(capacity), _capacity(capacity), 
                                    head(0), tail(0) {};

        bool writeToQueue(T&& message) {
            size_t _tail = tail.load(std::memory_order::memory_order_relaxed);
            size_t _next_tail = (_tail + 1) % _capacity;

            if (_next_tail == head.load(std::memory_order::memory_order_acquire)) {
                return false;
            }

            _buffer[_tail] = std::move(message);
            tail.store(_next_tail, std::memory_order::memory_order_release);

            return true;
        }

        std::optional<T> readFromQueue() {
            size_t _head = head.load(std::memory_order::memory_order_relaxed);

            if (_head == tail.load(std::memory_order::memory_order_acquire)) {
                return std::nullopt;
            }

            T message = std::move(_buffer[_head]);
            size_t next_head = (_head + 1) % _capacity;

            head.store(next_head, std::memory_order::memory_order_release);
            return message;
        }

        bool empty() const {
            return head.load(
                std::memory_order::memory_order_acquire
            ) == tail.load(
                std::memory_order::memory_order_acquire
            );
        }

        bool full() const {
            size_t next_tail = (tail.load(std::memory_order::memory_order_relaxed) + 1) % _capacity;
            return next_tail == head.load(std::memory_order::memory_order_acquire);
        }
};

#endif // SPSC_QUEUE_H