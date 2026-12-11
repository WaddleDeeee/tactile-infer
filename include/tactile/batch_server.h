#pragma once

#include "tactile/inference_engine.h"
#include "tactile/preprocessor.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <future>
#include <mutex>
#include <thread>
#include <vector>

namespace tactile {

enum class SubmitStatus {
    kOk = 0,
    kQueueFull,
    kShuttingDown,
    kInvalidInput,
};

struct InferResult {
    SubmitStatus status = SubmitStatus::kOk;
    Prediction prediction;
    double queue_wait_ms = 0.0;  // Time spent waiting in the batching queue
    double infer_ms = 0.0;       // Time spent in preprocessing + ONNX Runtime batch execution
};

struct BatchServerConfig {
    std::size_t max_batch_size = 8;    // Dispatch immediately when this many requests accumulate
    std::size_t max_wait_us = 1000;    // Max wait time from head request arrival (microseconds)
    std::size_t max_queue_size = 128;  // Bounded queue capacity for backpressure / OOM protection
    std::size_t num_workers = 1;       // Number of background inference worker threads
    std::size_t frames = 50;           // Expected temporal length T per request
};

struct BatchServerStats {
    std::uint64_t submitted = 0;
    std::uint64_t completed = 0;
    std::uint64_t rejected_full = 0;
    std::uint64_t rejected_invalid = 0;
    std::uint64_t batches_executed = 0;
    std::uint64_t total_batch_items = 0;

    double avg_batch_size() const noexcept {
        return batches_executed == 0
                   ? 0.0
                   : static_cast<double>(total_batch_items) /
                         static_cast<double>(batches_executed);
    }
};

// Multi-threaded asynchronous dynamic batching inference server.
// Thread-safe for concurrent submit() calls from multiple producer threads.
// Non-copyable; destructor triggers graceful shutdown (drains accepted requests).
class BatchInferenceServer {
public:
    BatchInferenceServer(const SignalPreprocessor& preprocessor,
                         const InferenceEngine& engine,
                         BatchServerConfig config);
    ~BatchInferenceServer();

    BatchInferenceServer(const BatchInferenceServer&) = delete;
    BatchInferenceServer& operator=(const BatchInferenceServer&) = delete;

    // Asynchronously submits one raw FBG tactile sample:
    //   raw_xs: size C * T
    //   raw_xv: size C * T * L
    // Never blocks on model execution; returns immediately with a future.
    std::future<InferResult> submit(std::vector<float> raw_xs, std::vector<float> raw_xv);

    // Gracefully drains all already-accepted requests and joins worker threads.
    // Safe to call multiple times.
    void shutdown();

    BatchServerStats stats() const noexcept;

private:
    using Clock = std::chrono::steady_clock;

    struct PendingRequest {
        std::vector<float> raw_xs;
        std::vector<float> raw_xv;
        Clock::time_point enqueue_time;
        std::promise<InferResult> promise;
    };

    void worker_loop();

    const SignalPreprocessor& preprocessor_;
    const InferenceEngine& engine_;
    BatchServerConfig config_;
    std::size_t expected_xs_size_ = 0;
    std::size_t expected_xv_size_ = 0;

    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::deque<PendingRequest> queue_;
    bool stopping_ = false;
    bool joined_ = false;

    std::vector<std::thread> workers_;

    std::atomic<std::uint64_t> submitted_{0};
    std::atomic<std::uint64_t> completed_{0};
    std::atomic<std::uint64_t> rejected_full_{0};
    std::atomic<std::uint64_t> rejected_invalid_{0};
    std::atomic<std::uint64_t> batches_executed_{0};
    std::atomic<std::uint64_t> total_batch_items_{0};
};

}  // namespace tactile
