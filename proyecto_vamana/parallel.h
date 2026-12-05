#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <thread>
#include <vector>

namespace par {

    struct Task {
        virtual ~Task() {}
        virtual void run(int thread_id) = 0;
    };

    inline void run_parallel(int threads, Task& task) {
        if (threads <= 1) {
            task.run(0);
            return;
        }
        std::vector<std::thread> pool;
        pool.reserve(static_cast<std::size_t>(threads - 1));
        for (int t = 1; t < threads; ++t) pool.push_back(std::thread(&Task::run, &task, t));
        task.run(0);
        for (std::thread& worker : pool) worker.join();
    }

    struct Chunks {
        Chunks(std::size_t total_items, std::size_t chunk_size) : next(0), total(total_items), chunk(chunk_size) {}

        bool take(std::size_t& begin, std::size_t& end) {
            const std::size_t b = next.fetch_add(chunk);
            if (b >= total) return false;
            begin = b;
            end = std::min(b + chunk, total);
            return true;
        }

    private:
        std::atomic<std::size_t> next;
        std::size_t total;
        std::size_t chunk;
    };

}