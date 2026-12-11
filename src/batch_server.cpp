#include "tactile/batch_server.h"

#include <exception>
#include <stdexcept>
#include <utility>

namespace tactile {

namespace {

std::future<InferResult> make_ready_error(SubmitStatus status) {
    std::promise<InferResult> p;
    InferResult res;
    res.status = status;
    p.set_value(std::move(res));
    return p.get_future();
}

void validate_server_config(const BatchServerConfig& cfg, const EngineConfig& engine_cfg) {
    if (cfg.max_batch_size == 0 || cfg.max_batch_size > engine_cfg.max_batch_size) {
        throw std::invalid_argument("BatchServerConfig: invalid max_batch_size");
    }
    if (cfg.max_queue_size == 0) {
        throw std::invalid_argument("BatchServerConfig: max_queue_size must be > 0");
    }
    if (cfg.num_workers == 0) {
        throw std::invalid_argument("BatchServerConfig: num_workers must be > 0");
    }
    if (cfg.frames == 0 || cfg.frames > engine_cfg.max_frames) {
        throw std::invalid_argument("BatchServerConfig: invalid frames");
    }
}

}  // namespace

BatchInferenceServer::BatchInferenceServer(const SignalPreprocessor& preprocessor,
                                           const InferenceEngine& engine,
                                           BatchServerConfig config)
    : preprocessor_(preprocessor), engine_(engine), config_(config) {
    validate_server_config(config_, engine_.config());

    const auto& eng_cfg = engine_.config();
    if (preprocessor_.stats().num_channels != eng_cfg.num_channels) {
        throw std::invalid_argument("BatchInferenceServer: channel count mismatch");
    }

    expected_xs_size_ = static_cast<std::size_t>(eng_cfg.num_channels) * config_.frames;
    expected_xv_size_ = expected_xs_size_ * static_cast<std::size_t>(eng_cfg.vib_len);

    workers_.reserve(config_.num_workers);
    for (std::size_t i = 0; i < config_.num_workers; ++i) {
        workers_.emplace_back(&BatchInferenceServer::worker_loop, this);
    }
}

BatchInferenceServer::~BatchInferenceServer() {
    shutdown();
}

std::future<InferResult> BatchInferenceServer::submit(std::vector<float> raw_xs,
                                                      std::vector<float> raw_xv) {
    if (raw_xs.size() != expected_xs_size_ || raw_xv.size() != expected_xv_size_) {
        rejected_invalid_.fetch_add(1, std::memory_order_relaxed);
        return make_ready_error(SubmitStatus::kInvalidInput);
    }

    std::promise<InferResult> promise;
    std::future<InferResult> future = promise.get_future();

    bool should_notify = false;
    {
        std::lock_guard<std::mutex> lock(mu_);
        if (stopping_) {
            return make_ready_error(SubmitStatus::kShuttingDown);
        }
        // Bounded queue backpressure: reject immediately instead of growing unboundedly.
        if (queue_.size() >= config_.max_queue_size) {
            rejected_full_.fetch_add(1, std::memory_order_relaxed);
            return make_ready_error(SubmitStatus::kQueueFull);
        }

        queue_.push_back(PendingRequest{
            std::move(raw_xs),
            std::move(raw_xv),
            Clock::now(),
            std::move(promise),
        });
        submitted_.fetch_add(1, std::memory_order_relaxed);

        // Wake a worker on first arrival (starts wait timer) or when a full batch is ready.
        should_notify = (queue_.size() == 1 || queue_.size() >= config_.max_batch_size);
    }

    if (should_notify) {
        cv_.notify_one();
    }
    return future;
}

void BatchInferenceServer::shutdown() {
    {
        std::lock_guard<std::mutex> lock(mu_);
        if (joined_) {
            return;
        }
        stopping_ = true;
    }
    cv_.notify_all();

    for (auto& worker : workers_) {
        if (worker.joinable()) {
            worker.join();
        }
    }

    std::lock_guard<std::mutex> lock(mu_);
    joined_ = true;
}

BatchServerStats BatchInferenceServer::stats() const noexcept {
    BatchServerStats st;
    st.submitted = submitted_.load(std::memory_order_relaxed);
    st.completed = completed_.load(std::memory_order_relaxed);
    st.rejected_full = rejected_full_.load(std::memory_order_relaxed);
    st.rejected_invalid = rejected_invalid_.load(std::memory_order_relaxed);
    st.batches_executed = batches_executed_.load(std::memory_order_relaxed);
    st.total_batch_items = total_batch_items_.load(std::memory_order_relaxed);
    return st;
}

void BatchInferenceServer::worker_loop() {
    // Pre-allocate reusable contiguous batch buffers once per worker to avoid per-batch MB-scale allocations.
    std::vector<float> batch_xs(config_.max_batch_size * expected_xs_size_);
    std::vector<float> batch_xv(config_.max_batch_size * expected_xv_size_);
    std::vector<PendingRequest> batch;
    batch.reserve(config_.max_batch_size);

    const std::size_t vib_len = static_cast<std::size_t>(engine_.config().vib_len);

    while (true) {
        batch.clear();
        bool has_more = false;

        {
            std::unique_lock<std::mutex> lock(mu_);
            // 1. Sleep until at least one request arrives or shutdown begins.
            cv_.wait(lock, [this]() { return stopping_ || !queue_.empty(); });
            if (queue_.empty() && stopping_) {
                break;
            }

            // 2. Dynamic batching window: wait until max_batch_size or head request deadline.
            if (config_.max_wait_us > 0 && queue_.size() < config_.max_batch_size && !stopping_) {
                const auto deadline =
                    queue_.front().enqueue_time + std::chrono::microseconds(config_.max_wait_us);
                cv_.wait_until(lock, deadline, [this]() {
                    return stopping_ || queue_.size() >= config_.max_batch_size;
                });
            }

            // 3. Pop up to max_batch_size requests quickly under lock.
            while (!queue_.empty() && batch.size() < config_.max_batch_size) {
                batch.push_back(std::move(queue_.front()));
                queue_.pop_front();
            }
            has_more = !queue_.empty();
        }

        // Relay wakeup to another worker if backlog remains.
        if (has_more) {
            cv_.notify_one();
        }
        if (batch.empty()) {
            continue;
        }

        const auto infer_start = Clock::now();
        const std::size_t B = batch.size();

        try {
            // Fused preprocess + pack into worker-owned contiguous batch buffers.
            for (std::size_t i = 0; i < B; ++i) {
                preprocessor_.normalize_stress(batch[i].raw_xs.data(),
                                               batch_xs.data() + i * expected_xs_size_,
                                               /*batch_size=*/1,
                                               config_.frames);
                preprocessor_.normalize_vib(batch[i].raw_xv.data(),
                                            batch_xv.data() + i * expected_xv_size_,
                                            /*batch_size=*/1,
                                            config_.frames,
                                            vib_len);
            }

            auto preds =
                engine_.predict_batch(batch_xs.data(), batch_xv.data(), B, config_.frames);
            const auto infer_end = Clock::now();
            const double batch_infer_ms =
                std::chrono::duration<double, std::milli>(infer_end - infer_start).count();

            // Dispatch each prediction back to its matching caller promise.
            for (std::size_t i = 0; i < B; ++i) {
                InferResult res;
                res.status = SubmitStatus::kOk;
                res.prediction = std::move(preds[i]);
                res.queue_wait_ms =
                    std::chrono::duration<double, std::milli>(infer_start - batch[i].enqueue_time)
                        .count();
                res.infer_ms = batch_infer_ms;
                batch[i].promise.set_value(std::move(res));
            }

            batches_executed_.fetch_add(1, std::memory_order_relaxed);
            total_batch_items_.fetch_add(B, std::memory_order_relaxed);
            completed_.fetch_add(B, std::memory_order_relaxed);
        } catch (...) {
            const auto err = std::current_exception();
            for (auto& req : batch) {
                req.promise.set_exception(err);
            }
        }
    }
}

}  // namespace tactile
