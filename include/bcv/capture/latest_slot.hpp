#pragma once

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <optional>
#include <utility>

namespace bcv {

// Single-slot handoff between two threads that always delivers the newest item: put() replaces
// an item the consumer has not taken yet (counted as dropped). Latency stays flat under load
// because frames are dropped instead of queued.
template <typename T>
class LatestSlot {
public:
    void put(T item) {
        {
            std::lock_guard lock(mu_);
            if (closed_) return;
            if (item_) ++dropped_;
            item_ = std::move(item);
        }
        cv_.notify_one();
    }

    // Waits up to `timeout` for an item. nullopt on timeout, or once closed and empty.
    std::optional<T> take(std::chrono::milliseconds timeout) {
        std::unique_lock lock(mu_);
        cv_.wait_for(lock, timeout, [&] { return item_.has_value() || closed_; });
        if (!item_) return std::nullopt;
        std::optional<T> out = std::move(item_);
        item_.reset();
        return out;
    }

    void close() {
        {
            std::lock_guard lock(mu_);
            closed_ = true;
        }
        cv_.notify_all();
    }

    bool closed() const {
        std::lock_guard lock(mu_);
        return closed_;
    }

    std::uint64_t dropped() const {
        std::lock_guard lock(mu_);
        return dropped_;
    }

private:
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::optional<T> item_;
    bool closed_ = false;
    std::uint64_t dropped_ = 0;
};

}  // namespace bcv
